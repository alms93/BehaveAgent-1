"""Tracking requests from video selection to saved results."""

import json
import os
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.prebuilt import ToolNode

import interactive_tools
from behaveagent_qt.utils.experiment import ExperimentManager
from behaveagent_qt.widgets.video_overlay import VideoOverlay
from core.cancellation import (
    ExecutionCancelled,
    TargetedVideoSkipEvent,
    VideoInferenceSkipped,
    clear_current_cancel_event,
    clear_current_skip_video_event,
    get_current_cancel_event,
    get_current_skip_video_event,
    raise_if_tracking_interrupted,
    set_current_cancel_event,
    set_current_skip_video_event,
)
from core.mask_store import save_sparse_mask_sidecar
from core.tracking_schema import (
    common_tracking_object_unordered_keypoint_groups,
    split_into_training_groups,
    tracking_object_unordered_keypoint_groups,
)
from tools.interactive import grounding_tool
from tools.interactive.behaveagent_pose.backend import BehaveAgentPoseTracker
from tools.interactive.grounding_tool import GroundingTracking
from tools.interactive.search_experiment import video_search


class TrackingBackendArchitectureTests(unittest.TestCase):
    def test_partial_saved_batch_checkpoints_success_and_retries_only_unfinished_videos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            videos = [root / name for name in ("01_fish.avi", "02_robot.mp4", "03_insect.avi")]
            for video in videos:
                video.touch()
            objects = [{"name": "subject", "phrase": "the subject", "keypoints": [{"name": "center"}]}]
            labels, *_ = interactive_tools._sparse_tracking_group_layout(objects)
            state = {
                "messages": [HumanMessage(content="Analyze automatically all videos and choose for me")],
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_metadata": {
                        "videos_folder": tmpdir,
                        "videos": {p.name: {"path": str(p), "filename": p.name} for p in videos},
                    },
                },
            }
            calls = []
            fail_once = True

            def inference(**kwargs):
                nonlocal fail_once
                video = Path(kwargs["video_path"])
                calls.append(video.name)
                if video == videos[1] and fail_once:
                    fail_once = False
                    return {"error": "CUDA out of memory"}
                coords = root / f"{video.stem}_raw.npy"
                np.save(coords, np.zeros((3, 2)))
                return {
                    "video_name": video.name,
                    "video_path": str(video),
                    "coordinate_paths": {"raw": str(coords)},
                    "labels": labels,
                    "model_library_card": {"id": "saved-model"},
                }

            args = {
                "tracking_objects": objects,
                "tracking_scope": "experiment_shared",
                "all_videos": True,
                "model_reuse_action": "use_existing",
                "model_id": "saved-model",
            }
            with (
                mock.patch.object(interactive_tools, "GroundingTracking"),
                mock.patch.object(
                    interactive_tools,
                    "_load_requested_tracking_model_card",
                    return_value=({"id": "saved-model"}, None),
                ),
                mock.patch.object(
                    interactive_tools,
                    "_run_tracking_from_model_card",
                    side_effect=inference,
                ),
                mock.patch.object(interactive_tools, "_accept_latest_tracking_result"),
            ):

                def invoke(call_id):
                    state["messages"].append(
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "tracking_and_pose_estimation",
                                    "args": args,
                                    "id": call_id,
                                }
                            ],
                        )
                    )
                    return ToolNode([interactive_tools.track_behavior_features]).invoke(state)["messages"][0]

                failed = invoke("first-batch")
                self.assertEqual(failed.status, "error")
                self.assertIn("CUDA out of memory", failed.content)
                ts = state["analysis_data"]["tracking_state"]
                # Video iteration follows the inventory order; the first result
                # must survive the second video's failure.
                self.assertEqual(ts["tracking_status"][videos[0].name], "completed")
                self.assertEqual(ts["tracking_status"][videos[1].name], "error")
                self.assertEqual(ts["tracking_status"][videos[2].name], "pending")
                self.assertNotIn(videos[2].name, ts["tracking_results"])
                repaired = invoke("retry-batch")
                self.assertEqual(repaired.status, "success")
                self.assertEqual(calls.count(videos[0].name), 1)
                self.assertEqual(calls.count(videos[1].name), 2)
                self.assertEqual(calls.count(videos[2].name), 1)
                self.assertTrue(all(value == "completed" for value in ts["tracking_status"].values()))

    def test_invalid_tracking_selection_returns_error_through_tool_adapter(self):
        objects = [{"name": "target", "phrase": "the target", "keypoints": [{"name": "center"}]}]
        state = {
            "analysis_data": {},
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "bad-target",
                            "name": "tracking_and_pose_estimation",
                            "args": {
                                "tracking_objects": objects,
                                "tracking_scope": "experiment_shared",
                                "target_video_paths": ["missing.mp4"],
                            },
                        }
                    ],
                )
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            state["analysis_data"]["experiment_root"] = tmpdir
            with mock.patch.object(interactive_tools, "GroundingTracking"):
                message = ToolNode([interactive_tools.track_behavior_features]).invoke(state)["messages"][0]
        self.assertEqual(message.status, "error")
        self.assertIn("not in the active experiment", message.content)

    def test_tool_node_executor_receives_cancellation_context(self):
        cancel_event = threading.Event()
        skip_event = TargetedVideoSkipEvent()

        def inspect_context():
            return {
                "cancel": get_current_cancel_event() is cancel_event,
                "skip": get_current_skip_video_event() is skip_event,
            }

        tool = StructuredTool.from_function(
            inspect_context,
            name="inspect_cancellation_context",
            description="Inspect propagated cancellation context.",
        )
        message = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": tool.name,
                    "args": {},
                    "id": "context-call",
                    "type": "tool_call",
                }
            ],
        )
        set_current_cancel_event(cancel_event)
        set_current_skip_video_event(skip_event)
        try:
            result = ToolNode([tool]).invoke({"messages": [message]})
        finally:
            clear_current_cancel_event()
            clear_current_skip_video_event()

        self.assertEqual(
            json.loads(result["messages"][0].content),
            {"cancel": True, "skip": True},
        )

    def test_video_skip_request_only_applies_to_its_target(self):
        skip_event = TargetedVideoSkipEvent()
        skip_event.request("mouse_a.mp4")
        set_current_skip_video_event(skip_event)
        try:
            raise_if_tracking_interrupted("mouse_b.mp4")
            self.assertFalse(skip_event.is_set())
            skip_event.request("mouse_a.mp4")
            with self.assertRaisesRegex(VideoInferenceSkipped, "skipped by user"):
                raise_if_tracking_interrupted("mouse_a.mp4")
            self.assertFalse(skip_event.is_set())
        finally:
            clear_current_skip_video_event()

    def test_paintpoint_direct_bbox_is_programmatic_default_and_opt_out(self):
        with mock.patch.dict(
            os.environ,
            {
                "PAINTPOINT_USE_DIRECT_BBOX_LOCALIZATION": "",
                "PAINTPOINT_DIRECT_BBOX_LOCALIZATION": "",
                "PAINTPOINT_USE_DIRECT_BBOX": "",
            },
        ):
            tracker = GroundingTracking(grounding_backend="paintpoint")
            silhouette_tracker = GroundingTracking(
                grounding_backend="paintpoint",
                paintpoint_use_direct_bbox_localization=False,
            )

        self.assertTrue(tracker.paintpoint_use_direct_bbox_localization)
        self.assertFalse(silhouette_tracker.paintpoint_use_direct_bbox_localization)

    def test_tracking_tool_schema_rejects_keypoint_dictionary_as_error(self):
        state = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "tracking_and_pose_estimation",
                            "args": {
                                "tracking_objects": [
                                    {
                                        "name": "mouse",
                                        "phrase": "the mouse",
                                        "keypoints": {"nose": {"description": "Point to the nose"}},
                                    }
                                ]
                            },
                            "id": "invalid-tracking-shape",
                        }
                    ],
                )
            ],
            "analysis_data": {},
        }

        result = ToolNode([interactive_tools.track_behavior_features]).invoke(state)
        message = result["messages"][0]

        self.assertEqual(message.status, "error")
        self.assertIn("Input should be a valid list", message.content)

    def test_tracking_backend_exception_is_not_returned_as_success(self):
        state = {"analysis_data": {}}
        tracking_objects = [
            {
                "name": "mouse",
                "phrase": "the mouse",
                "keypoints": [{"name": "body_center"}],
            }
        ]

        with mock.patch.object(
            interactive_tools,
            "_discover_videos",
            side_effect=RuntimeError("backend exploded"),
        ):
            with self.assertRaisesRegex(ToolException, "backend exploded"):
                interactive_tools.track_behavior_features.func(
                    state,
                    tracking_objects=tracking_objects,
                )

    def test_implicit_unordered_keypoint_expansion_is_removed(self):
        self.assertFalse(hasattr(interactive_tools, "_expand_unordered_repeated_keypoints"))

    def test_tracking_schema_normalizes_explicit_unordered_keypoint_group(self):
        tracking_objects = interactive_tools.validate_tracking_objects(
            [
                {
                    "name": "mouse",
                    "phrase": "the mouse",
                    "keypoints": [
                        {
                            "name": " ear_a ",
                            "description": "one visible ear center",
                            "unordered_group": " ears ",
                        },
                        {
                            "name": "ear_b",
                            "description": "another visible ear center",
                            "unordered_group": "ears",
                        },
                    ],
                }
            ]
        )

        self.assertEqual(tracking_objects[0]["keypoints"][0]["name"], "ear_a")
        self.assertEqual(
            tracking_object_unordered_keypoint_groups(tracking_objects[0]),
            [{"name": "ears", "indices": [0, 1], "labels": ["ear_a", "ear_b"]}],
        )

    @staticmethod
    def _animal_request(name, phrase="the fish", group="fins"):
        slots = [{"name": slot, "unordered_group": group} for slot in ("fin_a", "fin_b")]
        return {"name": name, "phrase": phrase, "keypoints": [{"name": "head"}, *slots]}

    def test_repeated_objects_align_full_keypoint_specs_before_grounding(self):
        one = self._animal_request("fish_a")
        two = self._animal_request("fish_b", group="second_fins")
        two["keypoints"][2]["description"] = "a visible fin tip"
        two["keypoints"].reverse()
        objects = interactive_tools.validate_tracking_objects([one, two])
        aligned = objects[1]["keypoints"]
        self.assertEqual([point["name"] for point in aligned], ["head", "fin_a", "fin_b"])
        self.assertEqual(aligned[2]["description"], "a visible fin tip")
        self.assertEqual(
            common_tracking_object_unordered_keypoint_groups(objects),
            tracking_object_unordered_keypoint_groups(one),
        )

    def test_shared_model_requires_matching_landmark_types_and_group_memberships(self):
        one = self._animal_request("fish_a")
        other_features = self._animal_request("fish_b")
        other_features["keypoints"][0]["name"] = "tail"
        for two in [other_features, self._animal_request("fish_b", group=None)]:
            with self.subTest(two=two), self.assertRaisesRegex(ValueError, "same landmarks"):
                interactive_tools.validate_tracking_objects([one, two])
            with mock.patch.dict(os.environ, ROI_POSE_SEPARATE_MODELS="1"):
                self.assertEqual(len(interactive_tools.validate_tracking_objects([one, two])), 2)

    def test_visually_distinct_objects_keep_their_local_landmark_groups(self):
        one = self._animal_request("fish_a", phrase="blue fish")
        two = self._animal_request("fish_b", phrase="red fish", group=None)
        groups = split_into_training_groups([one, two], dense_backend="behaveagent_pose")
        self.assertEqual([g["instances"] for g in groups], [[one], [two]])
        self.assertFalse(any(g["permutation_invariant"] for g in groups))

    def test_tracking_schema_rejects_singleton_unordered_keypoint_group(self):
        with self.assertRaisesRegex(ValueError, "must contain at least two"):
            interactive_tools.validate_tracking_objects(
                [
                    {
                        "name": "mouse",
                        "phrase": "the mouse",
                        "keypoints": [
                            {
                                "name": "ear_a",
                                "description": "one visible ear center",
                                "unordered_group": "ears",
                            }
                        ],
                    }
                ]
            )

    def test_invalid_metadata_does_not_destroy_previous_datasets(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "metadata.json"
            original = {"datasets": {"ear": {"labels": ["ear"]}}}
            target.write_text(json.dumps(original), encoding="utf-8")
            with self.assertRaises(TypeError):
                tracker.update_metadata(
                    str(target),
                    "video",
                    "nose",
                    ["nose"],
                    {"raw": "coords.npy"},
                    {},
                    30,
                    12,
                    dense_tracking_info={"invalid": object()},
                )
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), original)

    def test_grounding_metadata_writer_uses_canonical_tracking_keys(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            metadata_path = os.path.join(tmpdir, "metadata.json")
            raw_path = os.path.join(tmpdir, "video_body_center_raw.npy")
            speed_path = os.path.join(tmpdir, "video_body_center_speed_px_per_sec.npy")

            tracker.update_metadata(
                metadata_path,
                "video",
                "body_center",
                ["body_center"],
                {"raw": raw_path},
                {"speed_px_per_sec": speed_path},
                30.0,
                12,
                dense_tracking_info={"method": "test"},
                tracking_mode="standard_point_tracking",
            )

            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)

        dataset = next(iter(metadata["datasets"].values()))
        removed = {
            "dataset_id",
            "dataset_key",
            "coordinate_file",
            "coordinate_files",
            "metadata_file",
            "label_order",
            "features",
            "metrics_files",
            "filtered_coordinates",
        }
        self.assertTrue(removed.isdisjoint(dataset))
        self.assertEqual(dataset["labels"], ["body_center"])
        self.assertEqual(dataset["coordinate_paths"]["raw"], raw_path)
        self.assertEqual(dataset["metadata_path"], metadata_path)

    def test_video_overlay_loads_canonical_coordinate_paths(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            coords_path = os.path.join(tmpdir, "video_body_center_raw.npy")
            np.save(coords_path, np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
            overlay = VideoOverlay()

            overlay.load_from_tracking_results(
                {
                    "video_name": "video.mp4",
                    "labels": ["body_center"],
                    "coordinate_paths": {"raw": coords_path},
                }
            )

        self.assertEqual(overlay._tracking_coords.shape, (2, 1, 2))
        self.assertEqual(overlay._tracking_label_order, ["body_center"])

    def test_experiment_manager_creates_structure_and_lists_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ExperimentManager(tmpdir)

            exp_path = manager.create_experiment("mouse_study", "Mouse Study", "Pilot")
            experiments = manager.list_experiments()

            self.assertTrue(exp_path.exists())
            for subdir in ("videos", "data", "long_term_memory", "plots"):
                self.assertTrue((exp_path / subdir).is_dir())
            self.assertEqual(experiments[0]["id"], "mouse_study")
            self.assertEqual(experiments[0]["name"], "Mouse Study")
            self.assertEqual(experiments[0]["description"], "Pilot")

    def test_remember_video_path_does_not_set_tracking_queue_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "Mouse_1_condition_A.mp4")
            open(video_path, "wb").close()
            analysis_data = {}

            resolved = interactive_tools._remember_video_path(analysis_data, video_path)

        self.assertEqual(resolved, os.path.abspath(video_path))
        self.assertEqual(analysis_data["active_video_path"], os.path.abspath(video_path))
        self.assertEqual(analysis_data["video_path"], os.path.abspath(video_path))
        self.assertIn("Mouse_1_condition_A.mp4", analysis_data["video_metadata"]["videos"])
        self.assertNotIn("next_video", analysis_data["tracking_state"])
        self.assertNotIn("next_video_path", analysis_data["tracking_state"])

    def test_remember_video_path_tracking_target_sets_current_without_next_queue(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "Mouse_1_condition_A.mp4")
            open(video_path, "wb").close()
            analysis_data = {}

            interactive_tools._remember_video_path(analysis_data, video_path, tracking_target=True)

        self.assertEqual(analysis_data["tracking_state"]["current_video"], "Mouse_1_condition_A.mp4")
        self.assertNotIn("next_video_path", analysis_data["tracking_state"])

    def test_tracking_result_for_video_ignores_latest_result_from_other_video(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_a = os.path.join(tmpdir, "Mouse_1_condition_A.mp4")
            video_b = os.path.join(tmpdir, "Mouse_2_condition_B.mp4")
            open(video_a, "wb").close()
            open(video_b, "wb").close()
            coords_a = os.path.join(tmpdir, "Mouse_1_condition_A_raw.npy")
            coords_b = os.path.join(tmpdir, "Mouse_2_condition_B_raw.npy")
            np.save(coords_a, np.zeros((3, 2), dtype=np.float32))
            np.save(coords_b, np.ones((3, 2), dtype=np.float32))
            result_a = {
                "video_path": video_a,
                "video_name": os.path.basename(video_a),
                "labels": ["nose"],
                "coordinate_paths": {"raw": coords_a},
            }
            result_b = {
                "video_path": video_b,
                "video_name": os.path.basename(video_b),
                "labels": ["nose"],
                "coordinate_paths": {"raw": coords_b},
            }
            analysis_data = {
                "analysis_context": {"tracking_results": result_b},
                "tracking_state": {
                    "tracking_results": {
                        os.path.basename(video_a): result_a,
                        os.path.basename(video_b): result_b,
                    }
                },
            }

            match = interactive_tools._tracking_result_for_video(analysis_data, video_a)

        self.assertIs(match, result_a)

    def test_grounding_tracking_rejects_legacy_pseudo_label_kwargs(self):
        with mock.patch.dict(os.environ, {"TRACKING_DENSE_BACKEND": "legacy_roi_pose"}):
            with self.assertRaises(TypeError):
                GroundingTracking(roi_pose_backbone="none", roi_pose_pseudo_labeling=True)

            with self.assertRaises(TypeError):
                GroundingTracking(roi_pose_backbone="none", roi_pose_active_learning=True)

    def test_unknown_anchor_review_stage_returns_generic_error(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = os.path.join(tmpdir, "anchor_review.json")
            with open(bundle_path, "w", encoding="utf-8") as handle:
                json.dump({"review_stage": "stale_stage"}, handle)

            result = tracker.continue_tracking_from_review_bundle(bundle_path)

        self.assertIn("Unsupported anchor review stage 'stale_stage'", result["error"])

    def test_anchor_extraction_uses_seeked_sampling_when_sequential_read_stops_early(self):
        class SeekOnlyCapture:
            def __init__(self, _path):
                self.pos = 0
                self.seeked = False

            def get(self, prop):
                if prop == grounding_tool.cv2.CAP_PROP_FRAME_COUNT:
                    return 1000
                if prop == grounding_tool.cv2.CAP_PROP_FPS:
                    return 25.0
                return 0

            def set(self, prop, value):
                if prop == grounding_tool.cv2.CAP_PROP_POS_FRAMES:
                    self.pos = int(value)
                    self.seeked = True
                    return True
                return False

            def read(self):
                if self.seeked:
                    self.seeked = False
                    frame = np.full((4, 6, 3), self.pos % 255, dtype=np.uint8)
                    self.pos += 1
                    return True, frame
                if self.pos >= 105:
                    return False, None
                frame = np.full((4, 6, 3), self.pos % 255, dtype=np.uint8)
                self.pos += 1
                return True, frame

            def release(self):
                pass

        tracker = GroundingTracking.__new__(GroundingTracking)
        with mock.patch.object(grounding_tool.cv2, "VideoCapture", SeekOnlyCapture):
            frames, idxs, fps, total_frames = tracker.extract_frames(
                "gopro_with_data_streams.mp4", every_n=100
            )

        self.assertEqual(total_frames, 1000)
        self.assertEqual(len(set(idxs)), 10)
        self.assertEqual(idxs[0], 0)
        self.assertEqual(idxs[-1], 999)
        self.assertEqual(len(frames), 10)
        self.assertEqual(fps, 25.0)

    def test_diverse_anchor_budget_extracts_exact_requested_count(self):
        class SeekOnlyCapture:
            def __init__(self, _path):
                self.pos = 0

            def get(self, prop):
                if prop == grounding_tool.cv2.CAP_PROP_FRAME_COUNT:
                    return 5596
                if prop == grounding_tool.cv2.CAP_PROP_FPS:
                    return 29.97
                return 0

            def set(self, prop, value):
                if prop == grounding_tool.cv2.CAP_PROP_POS_FRAMES:
                    self.pos = int(value)
                    return True
                return False

            def read(self):
                return True, np.full((4, 6, 3), self.pos % 255, dtype=np.uint8)

            def release(self):
                pass

        tracker = GroundingTracking.__new__(GroundingTracking)
        with mock.patch.object(grounding_tool.cv2, "VideoCapture", SeekOnlyCapture):
            frames, idxs, fps, total_frames = tracker.extract_frames("video.mp4", target_count=60)

        self.assertEqual(len(frames), 60)
        self.assertEqual(len(idxs), 60)
        self.assertEqual(len(set(idxs)), 60)
        self.assertEqual(idxs[0], 0)
        self.assertEqual(idxs[-1], 5595)
        self.assertEqual(fps, 29.97)
        self.assertEqual(total_frames, 5596)

    def test_anchor_review_bundle_preserves_grouping_metadata(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            anchor_phase = {
                "video_path": "/tmp/video.mp4",
                "feature_tuples": [("mouse_1_center", "mouse_1_center")],
                "prompt": "",
                "every_n": 100,
                "fps": 30.0,
                "total_frames": 5,
                "sampled_frame_indices": [0],
                "tracking_mode": "sparse_segmented_grounding",
                "grounding_backend": "seedvl",
                "label_order": ["mouse_1_center", "mouse_2_center"],
                "all_labels": ["mouse_1_center", "mouse_2_center"],
                "color_map": {},
                "anchor_coords_path": os.path.join(tmpdir, "anchors.npy"),
                "video_dir": tmpdir,
                "artifact_prefix": "video_mouse_centers",
                "base": "video",
                "short_features": "mouse_centers",
                "tracking_backend": "behaveagent_pose",
                "permutation_invariant": True,
                "n_instances": 2,
                "instance_size": 1,
                "iterative_refinement_state": {
                    "enabled": True,
                    "max_rounds": 2,
                    "frames_per_round": 20,
                    "review": True,
                    "completed_rounds": 0,
                },
                "training_groups": [
                    {
                        "labels": ["mouse_1_center", "mouse_2_center"],
                        "col_start": 0,
                        "col_end": 4,
                        "permutation_invariant": True,
                        "n_instances": 2,
                        "instance_size": 1,
                    }
                ],
            }
            np.save(anchor_phase["anchor_coords_path"], np.zeros((5, 4), dtype=np.float32))
            bundle_path = tracker._write_anchor_review_bundle(anchor_phase)
            loaded = tracker._load_anchor_review_bundle(bundle_path)

        self.assertEqual(loaded["tracking_backend"], "behaveagent_pose")
        self.assertTrue(loaded["permutation_invariant"])
        self.assertEqual(loaded["n_instances"], 2)
        self.assertEqual(loaded["instance_size"], 1)
        self.assertTrue(loaded["iterative_refinement_state"]["enabled"])
        self.assertEqual(loaded["iterative_refinement_state"]["max_rounds"], 2)
        self.assertEqual(len(loaded["training_groups"]), 1)

    def test_iterative_refinement_frame_selector_prioritizes_close_unanchored_frames(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        raw = np.full((8, 4), np.nan, dtype=np.float32)
        for frame_idx in range(8):
            raw[frame_idx] = [10.0, 10.0, 200.0, 10.0]
        raw[5] = [80.0, 80.0, 92.0, 82.0]
        anchors = np.full_like(raw, np.nan)
        anchors[0] = raw[0]
        prepared = {
            "raw_coords": raw,
            "anchor_coords": anchors,
            "label_order": ["obj_1_center", "obj_2_center"],
            "n_instances": 2,
            "instance_size": 1,
            "iterative_refinement_state": {"selected_frame_history": []},
        }

        selected = tracker._select_iterative_refinement_frames(prepared, 1)

        self.assertEqual(selected, [5])

    def test_iterative_refinement_config_preserves_inference_stride(self):
        config = interactive_tools._iterative_refinement_config(
            {
                "iterative_refinement_enabled": True,
                "iterative_refinement_rounds": 1,
                "iterative_refinement_frames": 20,
                "iterative_refinement_review": True,
                "iterative_refinement_inference_stride": 7,
            }
        )

        self.assertIsNotNone(config)
        self.assertEqual(config["inference_stride"], 7)

    def test_paintpoint_iterative_refinement_uses_isolated_stage_directory(self):
        class FakePaintPointGrounder:
            def __init__(self, output_dir):
                self.stage_output_dir = output_dir
                self.save_stage_outputs = True

            def set_stage_output_dir(self, output_dir):
                self.stage_output_dir = output_dir
                self.save_stage_outputs = True

        with tempfile.TemporaryDirectory() as tmpdir:
            initial_stage_dir = os.path.join(tmpdir, "initial_grounding")
            grounder = FakePaintPointGrounder(initial_stage_dir)
            tracker = GroundingTracking.__new__(GroundingTracking)
            tracker.grounding_backend = "paintpoint"
            tracker.paintpoint_grounder = grounder
            tracker._decode_specific_video_frames = lambda _path, indices: [
                np.zeros((32, 32, 3), dtype=np.uint8) for _ in indices
            ]
            observed_stage_dirs = []

            def fake_ground(frames, feature_tuples, prompt=None, unordered_groups=None):
                del unordered_groups
                observed_stage_dirs.append(os.fspath(grounder.stage_output_dir))
                return [[("mouse_nose", [10.0, 12.0])] for _ in frames]

            tracker._ground_standard_frames = fake_ground
            prepared = {
                "video_path": os.path.join(tmpdir, "video.mp4"),
                "video_dir": tmpdir,
                "artifact_prefix": "video_mouse_nose",
                "total_frames": 8,
                "label_order": ["mouse_nose"],
                "feature_tuples": [("mouse_nose", "mouse nose")],
                "iterative_refinement_state": {
                    "enabled": True,
                    "max_rounds": 1,
                    "selection_stage": "keypoint",
                    "completed_detector_rounds": 1,
                    "completed_keypoint_rounds": 0,
                },
            }

            output_path = tracker._ground_iterative_refinement_anchors(
                prepared,
                [3],
                round_index=1,
            )

            self.assertEqual(
                observed_stage_dirs,
                [
                    os.path.join(
                        initial_stage_dir,
                        "iterative_refinement",
                        "keypoint",
                        "round_01",
                    )
                ],
            )
            self.assertEqual(grounder.stage_output_dir, initial_stage_dir)
            self.assertTrue(grounder.save_stage_outputs)
            refined = np.load(output_path)
            np.testing.assert_allclose(refined[3], [10.0, 12.0])

    def test_iterative_refinement_selector_scores_only_inferred_frames(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        raw = np.full((8, 4), np.nan, dtype=np.float32)
        for frame_idx in range(8):
            raw[frame_idx] = [10.0, 10.0, 200.0, 10.0]
        raw[5] = [80.0, 80.0, 92.0, 82.0]
        raw[6] = [80.0, 80.0, 92.0, 82.0]
        anchors = np.full_like(raw, np.nan)
        anchors[0] = raw[0]
        prepared = {
            "raw_coords": raw,
            "anchor_coords": anchors,
            "label_order": ["obj_1_center", "obj_2_center"],
            "n_instances": 2,
            "instance_size": 1,
            "iterative_refinement_state": {"selected_frame_history": []},
            "dense_tracking": {
                "stream_inference_stride": 2,
                "stream_inference_frame_indices": [0, 2, 4, 6],
            },
        }

        selected = tracker._select_iterative_refinement_frames(prepared, 1)

        self.assertEqual(selected, [6])
        self.assertEqual(tracker._last_iterative_refinement_score_scope["candidate_frames"], 4)
        self.assertEqual(tracker._last_iterative_refinement_score_scope["source"], "inference_frame_indices")
        self.assertEqual(tracker._last_iterative_refinement_score_scope["stride"], 2)

    def test_group_merge_aligns_confidence_and_retains_unknown_group_scores(self):
        from core.analysis_sdk import AnalysisSDK

        for availability in ((True, True), (True, False), (False, True), (False, False)):
            with self.subTest(availability=availability), tempfile.TemporaryDirectory() as tmpdir:
                tracker = GroundingTracking.__new__(GroundingTracking)
                tracker.get_label_color_map = lambda labels: {label: "#ffffff" for label in labels}
                tracker._resolve_video_output_context = lambda *args: {
                    "video_dir": tmpdir,
                    "artifact_prefix": "merged",
                }
                groups = []
                for index, has_confidence in enumerate(availability):
                    n_frames = 4 + index
                    dense = {}
                    if has_confidence:
                        path = os.path.join(tmpdir, f"confidence_{index}.npy")
                        np.save(path, np.full((n_frames, 1), 0.2 + index * 0.6))
                        dense = {"confidence_path": path, "output_label_order": [f"subject_{index}"]}
                    groups.append(
                        {
                            "label_order": [f"subject_{index}"],
                            "dense_tracking": dense,
                            "raw_coords": np.full((n_frames, 2), index, dtype=np.float32),
                            "anchor_coords": np.full((n_frames, 2), index, dtype=np.float32),
                        }
                    )
                groups[0]["reviewed_anchor_path"] = os.path.join(tmpdir, "first_review.npy")
                np.save(groups[0]["reviewed_anchor_path"], groups[0]["anchor_coords"])
                merged = tracker._merge_prepared_tracking_groups("video.mp4", groups)
                np.testing.assert_equal(np.load(merged["reviewed_anchor_path"]), merged["anchor_coords"])
                dataset = AnalysisSDK(
                    {
                        "tracking_state": {
                            "tracking_results": {
                                "video.mp4": {
                                    "video_name": "video.mp4",
                                    "labels": merged["label_order"],
                                    "coordinate_paths": {"raw": merged["raw_coords_path"]},
                                    "dense_tracking": merged["dense_tracking"],
                                }
                            }
                        }
                    }
                ).load_tracking_dataset()
                self.assertEqual(dataset["coords_3d"].shape, (4, 2, 2))
                if not any(availability):
                    self.assertIsNone(dataset["confidence"])
                    continue
                self.assertEqual(dataset["confidence"].shape, (4, 2))
                for index, has_confidence in enumerate(availability):
                    if has_confidence:
                        np.testing.assert_allclose(dataset["confidence"][:, index], 0.2 + index * 0.6)
                    else:
                        self.assertTrue(np.isnan(dataset["confidence"][:, index]).all())
                self.assertNotEqual(
                    dataset["confidence_path"], groups[0]["dense_tracking"].get("confidence_path")
                )

    def test_grouped_masks_follow_coordinates_and_never_reuse_a_partial_pointer(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.get_label_color_map = lambda labels: {}
        with tempfile.TemporaryDirectory() as folder:
            tracker._resolve_video_output_context = lambda *args: {
                "video_dir": folder,
                "artifact_prefix": "grouped",
            }
            first = os.path.join(folder, "mask.npy")
            np.save(first, np.array([[False], [True], [True]]))
            groups = [
                {
                    "label_order": [name],
                    "dense_tracking": {},
                    "raw_coords": np.zeros((frames, 2)),
                    "anchor_coords": np.zeros((frames, 2)),
                }
                for name, frames in [("head", 3), ("tail", 2)]
            ]
            groups[0]["dense_tracking"]["interpolated_mask_path"] = first
            partial = tracker._merge_prepared_tracking_groups("video.mp4", groups)
            self.assertIsNone(partial["interpolated_mask"])
            self.assertNotIn("interpolated_mask_path", partial["dense_tracking"])
            groups[1]["interpolated_mask"] = np.array([[True], [False]])
            result = tracker._merge_prepared_tracking_groups("video.mp4", groups)
            stored = np.load(result["dense_tracking"]["interpolated_mask_path"], allow_pickle=False)
            np.testing.assert_array_equal(stored, [[False, True], [True, False]])
            np.testing.assert_array_equal(stored, result["interpolated_mask"])
            groups[1]["interpolated_mask"] = np.ones((2, 2), dtype=bool)
            with self.assertRaisesRegex(ValueError, "interpolation mask"):
                tracker._merge_prepared_tracking_groups("video.mp4", groups)

    def test_iterative_refinement_rejects_broken_declared_confidence(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "confidence.npy")
            np.save(path, np.ones((2, 1)))
            with self.assertRaisesRegex(ValueError, "confidence.*shape"):
                tracker._load_prepared_confidence(
                    {
                        "label_order": ["body"],
                        "dense_tracking": {"confidence_path": path},
                    },
                    3,
                    1,
                )

    def test_iterative_refinement_keypoint_stage_prioritizes_low_confidence_frame(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        raw = np.full((8, 4), np.nan, dtype=np.float32)
        for frame_idx in range(8):
            raw[frame_idx] = [10.0 + frame_idx, 10.0, 200.0 + frame_idx, 10.0]
        anchors = np.full_like(raw, np.nan)
        anchors[0] = raw[0]
        confidence = np.full((8, 2), 0.95, dtype=np.float32)
        confidence[6] = [0.05, 0.04]

        with tempfile.TemporaryDirectory() as tmpdir:
            confidence_path = os.path.join(tmpdir, "confidence.npy")
            np.save(confidence_path, confidence)
            prepared = {
                "raw_coords": raw,
                "anchor_coords": anchors,
                "label_order": ["obj_1_center", "obj_2_center"],
                "n_instances": 2,
                "instance_size": 1,
                "iterative_refinement_state": {
                    "selection_stage": "keypoint",
                    "selected_frame_history": [],
                },
                "dense_tracking": {
                    "detector_only": False,
                    "confidence_path": confidence_path,
                },
            }

            selected = tracker._select_iterative_refinement_frames(prepared, 1)

        self.assertEqual(selected, [6])
        record = tracker._last_iterative_refinement_score_records[0]
        self.assertEqual(record["selection_stage"], "keypoint")
        self.assertGreater(record["keypoint_confidence_score"], 0.0)

    def test_iterative_refinement_finishes_detector_rounds_before_keypoint_rounds(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        state = {
            "enabled": True,
            "max_rounds": 2,
            "completed_detector_rounds": 0,
            "completed_keypoint_rounds": 0,
            "selection_stage": "detector",
        }

        self.assertEqual(tracker._active_iterative_refinement_stage(state), "detector")
        state = tracker._advance_iterative_refinement_state(state, "detector", 1)
        self.assertEqual(tracker._active_iterative_refinement_stage(state), "detector")
        state = tracker._advance_iterative_refinement_state(state, "detector", 2)
        self.assertEqual(tracker._active_iterative_refinement_stage(state), "keypoint")
        state = tracker._advance_iterative_refinement_state(state, "keypoint", 1)
        self.assertEqual(tracker._active_iterative_refinement_stage(state), "keypoint")
        state = tracker._advance_iterative_refinement_state(state, "keypoint", 2)
        self.assertEqual(tracker._active_iterative_refinement_stage(state), "complete")
        self.assertFalse(state["enabled"])

    def test_experiment_shared_refinement_uses_same_sequential_stage_order(self):
        state = {
            "enabled": True,
            "max_rounds": 2,
            "completed_detector_rounds": 0,
            "completed_keypoint_rounds": 0,
            "selection_stage": "detector",
        }

        state = interactive_tools._advance_iterative_refinement_state(state, "detector", 1)
        self.assertEqual(interactive_tools._active_iterative_refinement_stage(state), "detector")
        state = interactive_tools._advance_iterative_refinement_state(state, "detector", 2)
        self.assertEqual(interactive_tools._active_iterative_refinement_stage(state), "keypoint")
        state = interactive_tools._advance_iterative_refinement_state(state, "keypoint", 1)
        self.assertEqual(interactive_tools._active_iterative_refinement_stage(state), "keypoint")
        state = interactive_tools._advance_iterative_refinement_state(state, "keypoint", 2)
        self.assertEqual(interactive_tools._active_iterative_refinement_stage(state), "complete")

    def test_refinement_grounding_reuses_initial_keypoint_descriptions(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.grounding_backend = "paintpoint"
        prepared = {
            "label_order": [
                "mouse_nose",
                "mouse_a",
                "mouse_b",
                "mouse_body_center",
                "mouse_tail_base",
            ],
            "tracking_objects": [
                {
                    "name": "mouse",
                    "phrase": "the mouse",
                    "keypoints": [
                        {"name": "nose", "description": "Point to the mouse nose tip."},
                        {
                            "name": "ear1",
                            "description": "Point to one visible mouse ear base; ear identity is unordered.",
                        },
                        {
                            "name": "ear2",
                            "description": "Point to the other visible mouse ear base; ear identity is unordered.",
                        },
                        {
                            "name": "body_center",
                            "description": "Point to the center of the mouse body/torso.",
                        },
                        {
                            "name": "tail_base",
                            "description": "Point to the base of the tail where it meets the body.",
                        },
                    ],
                }
            ],
        }

        feature_tuples = tracker._iterative_refinement_feature_tuples(prepared)
        prompt = tracker._build_iterative_refinement_prompt(feature_tuples)

        self.assertEqual(feature_tuples[1][0], "mouse_a")
        self.assertEqual(
            feature_tuples[1][1],
            "Point to one visible mouse ear base; ear identity is unordered.",
        )
        self.assertEqual(
            feature_tuples[2][1],
            "Point to the other visible mouse ear base; ear identity is unordered.",
        )
        self.assertIn("same keypoint meanings as in the initial grounding anchors", prompt)
        self.assertIn("Point to the mouse nose tip.", prompt)

    def test_final_tracking_requires_a_complete_coordinate_pair(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.calculate_extensive_metrics = mock.Mock()
        tracker.update_metadata = mock.Mock()
        tracker.write_overlay_video = mock.Mock()
        for coords in (
            np.full((3, 2), np.nan),
            np.array([[1, np.nan], [np.inf, 2]]),
            np.empty((0, 2)),
            np.ones((2, 3)),
        ):
            with self.subTest(coords=coords):
                result = tracker.finalize_prepared_tracking(
                    {
                        "label_order": ["center"],
                        "raw_coords": coords,
                        "raw_coords_path": "raw.npy",
                        "dense_tracking": {"summary_path": "diagnostics.json"},
                    },
                    output_path="overlay.mp4",
                )
                self.assertTrue(result["error"])
                self.assertFalse(result["tracking_complete"])
                self.assertEqual(result["raw_coords_path"], "raw.npy")
                self.assertEqual(result["dense_tracking"]["summary_path"], "diagnostics.json")
        tracker.write_overlay_video.assert_not_called()
        tracker.calculate_extensive_metrics.assert_not_called()
        tracker.update_metadata.assert_not_called()

    def test_final_tracking_preserves_partially_observed_keypoints(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.calculate_extensive_metrics = mock.Mock(return_value={})
        tracker.update_metadata = mock.Mock()
        coords = np.array([[np.nan, 1, 3, 4], [np.nan, np.nan, np.nan, np.nan]])
        result = tracker.finalize_prepared_tracking(
            {
                "raw_coords": coords,
                "raw_coords_path": "raw.npy",
                "anchor_coords_path": "anchors.npy",
                "dense_tracking": {},
                "label_order": ["ear", "center"],
                "base": "video",
                "short_features": "ear_center",
                "video_dir": "output",
                "video_path": "video.mp4",
                "fps": 30.0,
                "total_frames": 2,
            }
        )
        self.assertNotIn("error", result)
        tracker.update_metadata.assert_called_once()
        np.testing.assert_equal(tracker.calculate_extensive_metrics.call_args.args[0], coords)

    def test_dense_output_aliases_do_not_replace_initial_keypoint_labels(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.dense_tracking_backend = "behaveagent_pose"
        tracker.get_label_color_map = lambda labels: {label: "#ffffff" for label in labels}
        tracker.dense_tracker = mock.Mock()
        coords = np.asarray(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
            ],
            dtype=np.float32,
        )
        tracker.dense_tracker.track.return_value = mock.Mock(
            success=True,
            coordinates=coords,
            diagnostics={
                "output_label_order": ["mouse_ear_a", "mouse_ear_b"],
            },
            interpolated_mask=None,
        )

        class FakeCapture:
            def get(self, _prop):
                return 2

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as tmpdir:
            anchor_path = os.path.join(tmpdir, "anchors.npy")
            np.save(anchor_path, coords)
            phase = {
                "video_path": "/tmp/video.mp4",
                "video_dir": tmpdir,
                "artifact_prefix": "video_mouse_ears",
                "fps": 30.0,
                "total_frames": 2,
                "every_n": 2,
                "label_order": ["mouse_ear1", "mouse_ear2"],
                "all_labels": ["mouse_ear1", "mouse_ear2"],
                "sampled_frame_indices": [0],
                "anchor_coords_path": anchor_path,
                "n_instances": 1,
                "instance_size": 2,
                "iterative_refinement_state": {
                    "enabled": True,
                    "max_rounds": 2,
                    "completed_detector_rounds": 2,
                    "completed_keypoint_rounds": 0,
                    "selection_stage": "keypoint",
                    "inference_stride": 10,
                },
            }
            with mock.patch.object(grounding_tool.cv2, "VideoCapture", return_value=FakeCapture()):
                pair = [{"name": "ears", "indices": [0, 1]}]
                for stored, expected in [(None, None), ([], None), (pair, pair)]:
                    with self.subTest(unordered=stored):
                        prepared = tracker._continue_prepared_tracking(
                            {**phase, "unordered_keypoint_groups": stored}
                        )
                        self.assertEqual(
                            tracker.dense_tracker.track.call_args.kwargs["unordered_keypoint_groups"],
                            expected,
                        )

        self.assertEqual(prepared["label_order"], ["mouse_ear1", "mouse_ear2"])
        self.assertEqual(
            prepared["dense_tracking"]["export_label_order"],
            ["mouse_ear_a", "mouse_ear_b"],
        )
        self.assertEqual(tracker.dense_tracker.track.call_args.kwargs["inference_stride"], 10)

    def test_reviewed_coordinates_remain_the_base_for_another_round(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.dense_tracking_backend = "behaveagent_pose"
        tracker.get_label_color_map = lambda labels: {label: "#ffffff" for label in labels}
        tracker.dense_tracker = mock.Mock()
        tracker._write_anchor_review_bundle = mock.Mock(return_value="bundle.json")
        with tempfile.TemporaryDirectory() as tmpdir:
            source = os.path.join(tmpdir, "original.npy")
            review = os.path.join(tmpdir, "reviewed.npy")
            delta = os.path.join(tmpdir, "extra.npy")
            original = np.array([[1, 1], [np.nan, np.nan]], np.float32)
            reviewed = np.array([[7, 5], [np.nan, np.nan]], np.float32)
            np.save(source, original)
            np.save(review, reviewed)
            np.save(delta, np.array([[np.nan, np.nan], [3, 4]], np.float32))
            phase = {
                "video_path": "movie.mp4",
                "video_dir": tmpdir,
                "artifact_prefix": "movie",
                "fps": 30.0,
                "total_frames": 2,
                "every_n": 1,
                "label_order": ["mouse_nose"],
                "all_labels": ["mouse_nose"],
                "sampled_frame_indices": [0],
                "anchor_coords_path": source,
                "n_instances": 1,
                "instance_size": 1,
            }
            tracker.dense_tracker.track.return_value = mock.Mock(
                success=True, coordinates=reviewed, diagnostics={}, interpolated_mask=None
            )
            with mock.patch.object(grounding_tool.cv2, "VideoCapture") as capture:
                capture.return_value.get.return_value = 2
                prepared = tracker._continue_prepared_tracking(phase, reviewed_anchor_path=review)
            np.testing.assert_equal(np.load(prepared["anchor_coords_path"]), reviewed)
            np.testing.assert_equal(prepared["anchor_coords"], reviewed)
            tracker._iterative_refinement_request(prepared, delta, [1], {"pending_round": 1})
            bundle = tracker._write_anchor_review_bundle.call_args.args[0]
            self.assertEqual(bundle["base_anchor_coords_path"], review)
            combined, _ = tracker._merge_iterative_refinement_anchors(bundle, delta)
            np.testing.assert_equal(np.load(combined["anchor_coords_path"]), [[7, 5], [3, 4]])
            self.assertNotIn("reviewed_anchor_path", combined)
            np.testing.assert_equal(np.load(source), original)

    def test_iterative_refinement_merge_adds_reviewed_points_to_base_anchors(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "base.npy")
            refine_path = os.path.join(tmpdir, "refine.npy")
            base = np.full((6, 4), np.nan, dtype=np.float32)
            base[0] = [1.0, 2.0, 3.0, 4.0]
            refine = np.full_like(base, np.nan)
            refine[3] = [10.0, 20.0, 30.0, 40.0]
            np.save(base_path, base)
            np.save(refine_path, refine)
            bundle = {
                "video_path": "/tmp/video.mp4",
                "video_dir": tmpdir,
                "artifact_prefix": "video_test",
                "label_order": ["a_center", "b_center"],
                "base_anchor_coords_path": base_path,
                "anchor_coords_path": refine_path,
                "base_sampled_frame_indices": [0],
                "sampled_frame_indices": [3],
                "iterative_refinement_state": {
                    "pending_round": 1,
                    "completed_rounds": 0,
                    "selected_frame_history": [3],
                },
            }

            phase, completed = tracker._merge_iterative_refinement_anchors(bundle, refine_path)

        self.assertEqual(completed, 1)
        self.assertEqual(phase["sampled_frame_indices"], [0, 3])
        np.testing.assert_allclose(phase["anchor_coords"][0], [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(phase["anchor_coords"][3], [10.0, 20.0, 30.0, 40.0])

    def test_iterative_refinement_final_pass_disables_sampling(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker._continue_prepared_tracking = mock.Mock(return_value={"prepared": True})
        tracker.finalize_prepared_tracking = mock.Mock(return_value={"complete": True})

        result = tracker._finalize_after_iterative_refinement(
            {
                "behaveagent_detector_only": True,
                "iterative_refinement_state": {
                    "enabled": True,
                    "inference_stride": 10,
                },
            }
        )

        final_phase = tracker._continue_prepared_tracking.call_args.args[0]
        self.assertFalse(final_phase["behaveagent_detector_only"])
        self.assertFalse(final_phase["iterative_refinement_state"]["enabled"])
        self.assertEqual(final_phase["iterative_refinement_state"]["inference_stride"], 10)
        self.assertEqual(result, {"complete": True})

    def test_iterative_refinement_merge_advances_detector_then_keypoint_stage(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = os.path.join(tmpdir, "base.npy")
            detector_refine_path = os.path.join(tmpdir, "detector_refine.npy")
            keypoint_refine_path = os.path.join(tmpdir, "keypoint_refine.npy")
            base = np.full((6, 4), np.nan, dtype=np.float32)
            base[0] = [1.0, 2.0, 3.0, 4.0]
            detector_refine = np.full_like(base, np.nan)
            detector_refine[2] = [10.0, 20.0, 30.0, 40.0]
            keypoint_refine = detector_refine.copy()
            keypoint_refine[4] = [50.0, 60.0, 70.0, 80.0]
            np.save(base_path, base)
            np.save(detector_refine_path, detector_refine)
            np.save(keypoint_refine_path, keypoint_refine)

            detector_bundle = {
                "video_path": "/tmp/video.mp4",
                "video_dir": tmpdir,
                "artifact_prefix": "video_test",
                "label_order": ["a_center", "b_center"],
                "base_anchor_coords_path": base_path,
                "anchor_coords_path": detector_refine_path,
                "base_sampled_frame_indices": [0],
                "sampled_frame_indices": [2],
                "iterative_refinement_state": {
                    "enabled": True,
                    "max_rounds": 1,
                    "pending_round": 1,
                    "pending_stage": "detector",
                    "selection_stage": "detector",
                    "completed_detector_rounds": 0,
                    "completed_keypoint_rounds": 0,
                    "selected_frame_history": [2],
                },
            }

            detector_phase, _ = tracker._merge_iterative_refinement_anchors(
                detector_bundle,
                detector_refine_path,
            )
            detector_state = detector_phase["iterative_refinement_state"]

            keypoint_bundle = {
                **detector_bundle,
                "base_anchor_coords_path": detector_phase["anchor_coords_path"],
                "anchor_coords_path": keypoint_refine_path,
                "sampled_frame_indices": [4],
                "iterative_refinement_state": {
                    **detector_state,
                    "pending_round": 1,
                    "pending_stage": "keypoint",
                    "selection_stage": "keypoint",
                    "selected_frame_history": [2, 4],
                },
            }
            keypoint_phase, _ = tracker._merge_iterative_refinement_anchors(
                keypoint_bundle,
                keypoint_refine_path,
            )
            keypoint_state = keypoint_phase["iterative_refinement_state"]

        self.assertTrue(detector_state["enabled"])
        self.assertEqual(detector_state["selection_stage"], "keypoint")
        self.assertEqual(detector_state["completed_detector_rounds"], 1)
        self.assertEqual(detector_state["completed_keypoint_rounds"], 0)
        self.assertFalse(keypoint_state["enabled"])
        self.assertEqual(keypoint_state["selection_stage"], "complete")
        self.assertEqual(keypoint_state["completed_detector_rounds"], 1)
        self.assertEqual(keypoint_state["completed_keypoint_rounds"], 1)
        np.testing.assert_allclose(keypoint_phase["anchor_coords"][4], [50.0, 60.0, 70.0, 80.0])

    def test_saved_anchor_json_is_matched_by_video_and_label_order(self):
        tracking_objects = [
            {
                "name": "mouse_1",
                "phrase": "a mouse",
                "keypoints": [{"name": "body_center"}],
            },
            {
                "name": "mouse_2",
                "phrase": "a mouse",
                "keypoints": [{"name": "body_center"}],
            },
        ]
        labels, per_object, groups, _ = interactive_tools._sparse_tracking_group_layout(tracking_objects)
        self.assertEqual(labels, ["mouse_1_body_center", "mouse_2_body_center"])
        self.assertEqual(groups[0]["n_instances"], 2)
        self.assertIn("mouse_1", per_object)

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "open_field.mp4")
            with open(video_path, "wb") as handle:
                handle.write(b"video")
            payload = {
                "version": 1,
                "video_path": video_path,
                "label_order": labels,
                "anchors": {
                    "0": [[1.0, 2.0], [3.0, 4.0]],
                    "5": [[10.0, 20.0], None],
                },
            }
            json_path = os.path.join(tmpdir, "open_field_anchors.json")
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)

            found = interactive_tools._find_saved_anchor_json(
                {"experiment_root": tmpdir},
                video_path,
                labels,
            )
            anchors, sampled = interactive_tools._anchor_array_from_saved_json(payload, 8, labels)

        self.assertIsNotNone(found)
        self.assertEqual(os.path.basename(found[0]), "open_field_anchors.json")
        self.assertEqual(sampled, [0, 5])
        np.testing.assert_allclose(anchors[0], [1.0, 2.0, 3.0, 4.0])
        np.testing.assert_allclose(anchors[5, :2], [10.0, 20.0])
        self.assertTrue(np.isnan(anchors[5, 2:]).all())

    def test_sparse_group_layout_preserves_unordered_metadata_for_review_resume(self):
        tracking_objects = [
            {
                "name": "mouse",
                "phrase": "the mouse",
                "keypoints": [
                    {"name": "ear_a", "unordered_group": "ears"},
                    {"name": "ear_b", "unordered_group": "ears"},
                    {"name": "nose"},
                ],
            }
        ]

        _labels, _per_object, groups, _training = interactive_tools._sparse_tracking_group_layout(
            tracking_objects
        )

        self.assertEqual(
            groups[0]["unordered_keypoint_groups"],
            [{"name": "ears", "indices": [0, 1], "labels": ["ear_a", "ear_b"]}],
        )

    def test_saved_anchors_prepare_only_does_not_start_training(self):
        tracking_objects = [
            {
                "name": "mouse_1",
                "phrase": "a mouse",
                "keypoints": [{"name": "body_center"}],
            },
            {
                "name": "mouse_2",
                "phrase": "a mouse",
                "keypoints": [{"name": "body_center"}],
            },
        ]
        labels, _, _, _ = interactive_tools._sparse_tracking_group_layout(tracking_objects)

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "open_field.mp4")
            with open(video_path, "wb") as handle:
                handle.write(b"video")
            payload = {
                "version": 1,
                "video_path": video_path,
                "label_order": labels,
                "anchors": {
                    "0": [[1.0, 2.0], [3.0, 4.0]],
                    "5": [[10.0, 20.0], [30.0, 40.0]],
                },
            }
            json_path = os.path.join(tmpdir, "open_field_anchors.json")
            with open(json_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)

            tracker = GroundingTracking.__new__(GroundingTracking)
            tracker.grounding_superresolution_scale = 4
            tracker._resolve_video_output_context = lambda _video_path, _features: {
                "video_dir": tmpdir,
                "artifact_prefix": "open_field_mouse_centers",
                "base": "open_field",
                "short_features": "mouse_centers",
            }
            tracker.get_label_color_map = lambda label_order: {label: "#ffffff" for label in label_order}
            tracker._continue_prepared_tracking = mock.Mock(
                side_effect=AssertionError("training should not start")
            )

            with mock.patch.object(
                interactive_tools,
                "_video_props_for_saved_anchors",
                return_value=(10, 640, 480, 30.0),
            ):
                result = interactive_tools._run_sparse_tracking_from_saved_anchors(
                    tracker=tracker,
                    analysis_data={"experiment_root": tmpdir},
                    video_path=video_path,
                    tracking_objects=tracking_objects,
                    every_n=100,
                    iterative_refinement=None,
                    prepare_only=True,
                )

        self.assertTrue(result["prepared_anchor_only"])
        self.assertEqual(result["video_path"], video_path)
        self.assertEqual(len(result["group_jobs"]), 1)
        self.assertEqual(result["group_jobs"][0]["phase"]["label_order"], labels)
        tracker._continue_prepared_tracking.assert_not_called()

    def test_saved_anchor_h5d_mask_sidecar_can_supply_object_boxes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            masks = np.zeros((2, 2, 8, 10), dtype=np.uint8)
            masks[0, 0, 1:4, 2:6] = 1
            masks[1, 1, 3:7, 4:9] = 1
            mask_path = save_sparse_mask_sidecar(
                os.path.join(tmpdir, "anchors_object_masks.h5d"),
                frame_indices=np.asarray([0, 5], dtype=np.int64),
                masks=masks,
                valid=np.asarray([[1, 0], [0, 1]], dtype=np.uint8),
                total_frames=10,
                height=8,
                width=10,
            )

            boxes = interactive_tools._object_boxes_from_saved_masks(
                mask_path,
                total_frames=10,
                n_instances=2,
            )

        self.assertIsNotNone(boxes)
        np.testing.assert_allclose(boxes[0, 0], [2.0, 1.0, 6.0, 4.0])
        np.testing.assert_allclose(boxes[5, 1], [4.0, 3.0, 9.0, 7.0])
        self.assertTrue(np.isnan(boxes[0, 1]).all())

    def test_sparse_object_mask_sidecar_writes_and_slices_h5d(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first = {0: np.pad(np.ones((3, 4), dtype=np.uint8), ((1, 4), (2, 4)))}
            second = {5: np.pad(np.ones((4, 5), dtype=np.uint8), ((3, 1), (4, 1)))}
            source = interactive_tools._save_sparse_object_masks_sidecar(
                os.path.join(tmpdir, "anchors_object_masks.h5d"),
                [first, second],
                total_frames=10,
                frame_shape=(8, 10),
            )
            sliced = interactive_tools._slice_sparse_object_masks_file(
                source,
                os.path.join(tmpdir, "sliced_object_masks.h5d"),
                1,
                2,
            )

            self.assertTrue(str(source).endswith(".h5d"))
            self.assertTrue(str(sliced).endswith(".h5d"))
            boxes = interactive_tools._object_boxes_from_saved_masks(
                sliced,
                total_frames=10,
                n_instances=1,
            )

        self.assertIsNotNone(boxes)
        np.testing.assert_allclose(boxes[5, 0], [4.0, 3.0, 9.0, 7.0])
        self.assertTrue(np.isnan(boxes[0, 0]).all())

    def test_experiment_anchor_budget_is_global_across_videos(self):
        paths = [f"/tmp/video_{idx}.mp4" for idx in range(10)]

        counts = interactive_tools._allocate_experiment_anchor_counts(paths, 50)

        self.assertEqual(sum(counts.values()), 50)
        self.assertEqual(set(counts.values()), {5})

    def test_experiment_refinement_budget_is_global_across_videos(self):
        paths = [f"/tmp/video_{idx}.mp4" for idx in range(4)]

        counts = interactive_tools._allocate_experiment_refinement_counts(paths, 20)
        uneven_counts = interactive_tools._allocate_experiment_refinement_counts(paths, 10)

        self.assertEqual(sum(counts.values()), 20)
        self.assertEqual(set(counts.values()), {5})
        self.assertEqual(sum(uneven_counts.values()), 10)
        self.assertEqual(list(uneven_counts.values()), [3, 3, 2, 2])

    def test_experiment_refinement_request_splits_budget_per_video(self):
        class FakeTracker:
            def __init__(self, tmpdir):
                self.tmpdir = tmpdir
                self.requested_counts = {}

            def _select_iterative_refinement_frames(self, prepared, count):
                self.requested_counts[os.path.basename(prepared["video_path"])] = int(count)
                return list(range(int(count)))

            def _write_iterative_refinement_debug_report(self, prepared, frame_indices, round_index):
                return {}

            def _ground_iterative_refinement_anchors(self, prepared, frame_indices, round_index):
                path = os.path.join(
                    self.tmpdir, f"{os.path.basename(prepared['video_path'])}_round{round_index}.npy"
                )
                np.save(
                    path,
                    np.zeros((prepared["total_frames"], len(prepared["label_order"]) * 2), dtype=np.float32),
                )
                return path

            def _iterative_refinement_request(self, prepared, refine_anchor_path, frame_indices, state):
                return {
                    "entries": [
                        {
                            "display_name": os.path.basename(prepared["video_path"]),
                            "review_bundle_path": refine_anchor_path + ".json",
                            "video_path": prepared["video_path"],
                            "label_order": list(prepared["label_order"]),
                            "sampled_frame_indices": [int(v) for v in frame_indices],
                            "anchor_coords_path": refine_anchor_path,
                        }
                    ]
                }

            def _write_anchor_review_bundle(self, phase):
                path = os.path.join(self.tmpdir, f"{os.path.basename(phase['video_path'])}_base.json")
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump({"video_path": phase["video_path"]}, handle)
                return path

        with tempfile.TemporaryDirectory() as tmpdir:
            paths = [os.path.join(tmpdir, f"video_{idx}.mp4") for idx in range(4)]
            prepared = [
                {"video_path": path, "anchor_phase": {"video_path": path, "tracking_objects": []}}
                for path in paths
            ]
            merged = [
                {
                    "video_path": path,
                    "video_dir": tmpdir,
                    "artifact_prefix": f"video_{idx}",
                    "label_order": ["object_center"],
                    "total_frames": 100,
                    "sampled_frame_indices": [],
                    "iterative_refinement_state": {
                        "enabled": True,
                        "max_rounds": 1,
                        "frames_per_round": 20,
                        "review": True,
                        "completed_rounds": 0,
                        "selected_frame_history": [],
                    },
                }
                for idx, path in enumerate(paths)
            ]
            tracker = FakeTracker(tmpdir)

            request = interactive_tools._request_or_apply_experiment_shared_refinement(
                tracker=tracker,
                analysis_data={},
                prepared_by_video=prepared,
                merged_prepared_by_video=merged,
                target_anchor_count=30,
                anchor_summary={},
                refinement_state={
                    "enabled": True,
                    "max_rounds": 1,
                    "frames_per_round": 20,
                    "review": True,
                    "completed_rounds": 0,
                    "selected_frame_history": [],
                },
            )

        self.assertEqual(request["mode"], "experiment_shared_refinement")
        self.assertEqual(len(request["entries"]), 4)
        self.assertEqual(set(tracker.requested_counts.values()), {5})
        self.assertEqual(set(request["refinement_frame_allocation"].values()), {5})

    def test_tracking_tool_asks_scope_when_experiment_has_multiple_videos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_a = os.path.join(tmpdir, "a.mp4")
            video_b = os.path.join(tmpdir, "b.mp4")
            open(video_a, "wb").close()
            open(video_b, "wb").close()
            state = {
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_metadata": {"videos_folder": tmpdir, "videos": {}},
                    "target_anchor_count": 30,
                }
            }

            message, artifact = interactive_tools.track_behavior_features.func(
                state,
                tracking_objects=[
                    {
                        "name": "object_1",
                        "phrase": "an object",
                        "keypoints": [{"name": "center"}],
                    }
                ],
            )

        self.assertIn("multiple videos", message)
        self.assertIn("single video", message)
        self.assertIn("experiment shared model", message)
        self.assertEqual(artifact, [])

    def test_video_search_uses_experiment_videos_folder_by_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "groupA_subject1.mp4")
            open(video_path, "wb").close()
            state = {
                "analysis_data": {
                    "video_metadata": {"videos_folder": tmpdir},
                    "tracking_state": {"processed_videos": [], "tracking_status": {}, "tracking_results": {}},
                }
            }

            command = video_search.func(state, "call-1")

        message = command.update["messages"][0]
        analysis_data = command.update["analysis_data"]
        self.assertIn("Found 1 videos", message.content)
        self.assertIn(tmpdir, message.content)
        self.assertEqual(analysis_data["video_metadata"]["videos_folder"], os.path.abspath(tmpdir))
        self.assertIn("groupA_subject1.mp4", analysis_data["video_metadata"]["videos"])
        self.assertNotIn("next_video", analysis_data["tracking_state"])
        self.assertNotIn("next_video_path", analysis_data["tracking_state"])
        self.assertIn("tracking queue was not changed", message.content)
        self.assertIn("video_inventory", analysis_data)
        self.assertNotIn("experiment_data", analysis_data)

    def test_video_search_preserves_existing_tracking_queue(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            first_path = os.path.join(tmpdir, "Mouse_1_condition_A.mp4")
            second_path = os.path.join(tmpdir, "Mouse_2_condition_A.mp4")
            open(first_path, "wb").close()
            open(second_path, "wb").close()
            state = {
                "analysis_data": {
                    "video_metadata": {"videos_folder": tmpdir},
                    "tracking_state": {
                        "processed_videos": ["Mouse_1_condition_A.mp4"],
                        "current_video": "Mouse_1_condition_A.mp4",
                        "next_video": "Mouse_2_condition_A.mp4",
                        "next_video_path": second_path,
                        "tracking_status": {
                            "Mouse_1_condition_A.mp4": "completed",
                            "Mouse_2_condition_A.mp4": "pending",
                        },
                        "tracking_results": {},
                    },
                }
            }

            command = video_search.func(state, "call-1")

        analysis_data = command.update["analysis_data"]
        tracking_state = analysis_data["tracking_state"]
        self.assertEqual(tracking_state["next_video"], "Mouse_2_condition_A.mp4")
        self.assertEqual(tracking_state["next_video_path"], second_path)
        self.assertTrue(analysis_data["video_metadata"]["videos"]["Mouse_1_condition_A.mp4"]["processed"])
        self.assertFalse(analysis_data["video_metadata"]["videos"]["Mouse_2_condition_A.mp4"]["processed"])

    def test_video_search_rejects_folder_outside_active_experiment(self):
        with tempfile.TemporaryDirectory() as active_dir, tempfile.TemporaryDirectory() as other_dir:
            active_video = os.path.join(active_dir, "Mouse_1_condition_A.mp4")
            other_video = os.path.join(other_dir, "Mouse_2_condition_B.mp4")
            open(active_video, "wb").close()
            open(other_video, "wb").close()
            state = {
                "analysis_data": {
                    "video_metadata": {"videos_folder": active_dir, "videos": {}},
                    "tracking_state": {"processed_videos": [], "tracking_status": {}, "tracking_results": {}},
                }
            }

            command = video_search.func(state, "call-1", videos_folder=other_dir)

        message = command.update["messages"][0]
        self.assertEqual(getattr(message, "status", None), "error")
        self.assertIn("only refreshes the active experiment videos folder", message.content)
        self.assertNotIn("analysis_data", command.update)

    def test_tracking_completed_progress_payload_contains_compact_overlay_result(self):
        import interactive_tools

        result = {
            "video_name": "video_a.mp4",
            "video_path": "/tmp/video_a.mp4",
            "labels": ["nose"],
            "coordinate_paths": {"raw": "/tmp/video_a_raw.npy"},
            "metric_paths": {f"metric_{idx}": f"/tmp/{idx}.csv" for idx in range(30)},
            "fps": 25.0,
        }

        payload = interactive_tools._tracking_completed_video_payload(result)

        self.assertEqual(payload["video"], "video_a.mp4")
        self.assertEqual(payload["tracking_result"]["coordinate_paths"]["raw"], "/tmp/video_a_raw.npy")
        self.assertEqual(payload["tracking_result"]["labels"], ["nose"])
        self.assertTrue(payload["tracking_result"]["metric_paths_compacted"])

    def test_matching_completed_tracking_is_reused_without_inference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "mouse.mp4")
            raw_path = os.path.join(tmpdir, "mouse_raw.npy")
            open(video_path, "wb").close()
            np.save(raw_path, np.zeros((4, 2), dtype=np.float32))
            result = {
                "video_name": "mouse.mp4",
                "video_path": video_path,
                "labels": ["mouse_body_center"],
                "coordinate_paths": {"raw": raw_path},
                "fps": 25.0,
                "total_frames": 4,
                "tracking_complete": True,
            }
            state = {
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_path": video_path,
                    "video_metadata": {
                        "videos_folder": tmpdir,
                        "videos": {
                            "mouse.mp4": {
                                "filename": "mouse.mp4",
                                "path": video_path,
                                "processed": True,
                                "tracking_status": "completed",
                            }
                        },
                    },
                    "tracking_state": {
                        "processed_videos": ["mouse.mp4"],
                        "tracking_status": {"mouse.mp4": "completed"},
                        "tracking_results": {"mouse.mp4": result},
                    },
                    "analysis_context": {},
                }
            }

            with (
                mock.patch.object(interactive_tools, "GroundingTracking"),
                mock.patch.object(
                    interactive_tools,
                    "_run_structured_tracking",
                    side_effect=AssertionError("tracking inference must not run"),
                ),
            ):
                message, artifacts = interactive_tools.track_behavior_features.func(
                    state,
                    tracking_objects=[
                        {
                            "name": "mouse",
                            "phrase": "the mouse",
                            "keypoints": [{"name": "body_center"}],
                        }
                    ],
                    video_path=video_path,
                    tracking_scope="single_video",
                )

        self.assertIn("Reused completed tracking", message)
        self.assertEqual(artifacts, [])
        accepted = state["analysis_data"]["analysis_context"]["accepted_tracking_datasets"]
        self.assertIn("mouse_raw", accepted)

    def test_shared_saved_model_inference_runs_only_explicit_video_selection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_paths = [
                os.path.join(tmpdir, "mouse_a_OFT.mp4"),
                os.path.join(tmpdir, "mouse_b_OFT.mp4"),
                os.path.join(tmpdir, "mouse_c_NOT.mp4"),
            ]
            results_by_video = {}
            videos = {}
            for index, video_path in enumerate(video_paths):
                open(video_path, "wb").close()
                raw_path = os.path.join(tmpdir, f"mouse_{index}_raw.npy")
                np.save(raw_path, np.full((4, 2), index, dtype=np.float32))
                video_name = os.path.basename(video_path)
                videos[video_name] = {
                    "filename": video_name,
                    "path": video_path,
                    "processed": False,
                    "tracking_status": "pending",
                }
                if "_OFT" in video_name:
                    results_by_video[video_name] = {
                        "video_name": video_name,
                        "video_path": video_path,
                        "labels": ["mouse_body_center"],
                        "coordinate_paths": {"raw": raw_path},
                        "fps": 25.0,
                        "total_frames": 4,
                        "tracking_complete": True,
                        "model_library_card": {"id": "model-1"},
                    }
            state = {
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_metadata": {"videos_folder": tmpdir, "videos": videos},
                    "tracking_state": {
                        "processed_videos": [],
                        "tracking_status": {},
                        "tracking_results": {},
                    },
                    "analysis_context": {},
                }
            }
            batch_result = {
                "experiment_shared": True,
                "tracking_mode": "model_library_experiment_shared",
                "results_by_video": results_by_video,
                "output_videos": [],
            }

            with (
                mock.patch.object(interactive_tools, "GroundingTracking"),
                mock.patch.object(interactive_tools, "_pending_model_action_authorized", return_value=True),
                mock.patch.object(
                    interactive_tools,
                    "_load_requested_tracking_model_card",
                    return_value=({"id": "model-1"}, None),
                ),
                mock.patch.object(
                    interactive_tools,
                    "_run_model_card_over_videos",
                    return_value=batch_result,
                ) as run_model,
            ):
                message, artifacts = interactive_tools.track_behavior_features.func(
                    state,
                    tracking_objects=[
                        {
                            "name": "mouse",
                            "phrase": "the mouse",
                            "keypoints": [{"name": "body_center"}],
                        }
                    ],
                    tracking_scope="experiment_shared",
                    target_video_paths=[
                        "mouse_a_OFT.mp4",
                        "mouse_b_OFT.mp4",
                    ],
                    per_video_object_counts={
                        "mouse_a_OFT.mp4": 1,
                        "mouse_b_OFT.mp4": 1,
                    },
                    model_reuse_action="use_existing",
                    model_id="model-1",
                )

        run_model.assert_called_once()
        self.assertEqual(
            run_model.call_args.kwargs["video_paths"],
            video_paths[:2],
        )
        self.assertIn("Saved-model tracking complete for 2 video(s)", message)
        self.assertEqual(artifacts, [])
        accepted = state["analysis_data"]["analysis_context"]["accepted_tracking_datasets"]
        self.assertEqual(set(accepted), {"mouse_a_oft_raw", "mouse_b_oft_raw"})
        self.assertNotIn("mouse_c_NOT.mp4", state["analysis_data"]["tracking_state"]["processed_videos"])

    def test_shared_tracking_fails_closed_without_explicit_video_selection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            videos = {}
            for name in ("mouse_OFT.mp4", "mouse_NOT.mp4"):
                path = os.path.join(tmpdir, name)
                open(path, "wb").close()
                videos[name] = {"filename": name, "path": path, "tracking_status": "pending"}
            state = {
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_metadata": {"videos_folder": tmpdir, "videos": videos},
                    "analysis_context": {},
                }
            }

            with (
                mock.patch.object(interactive_tools, "GroundingTracking"),
                self.assertRaisesRegex(
                    ToolException,
                    "requires an explicit video selection",
                ),
            ):
                interactive_tools.track_behavior_features.func(
                    state,
                    tracking_objects=[
                        {
                            "name": "mouse",
                            "phrase": "the mouse",
                            "keypoints": [{"name": "body_center"}],
                        }
                    ],
                    tracking_scope="experiment_shared",
                )

    def test_explicit_all_videos_selection_remains_available(self):
        available = ["/experiment/mouse_OFT.mp4", "/experiment/mouse_NOT.mp4"]
        selected, error = interactive_tools._resolve_experiment_video_selection(
            available,
            None,
            all_videos=True,
        )

        self.assertIsNone(error)
        self.assertEqual(selected, available)

    def test_explicit_assay_selection_is_symmetric_for_oft_and_not(self):
        available = [
            "/experiment/mouse_a_OFT.mp4",
            "/experiment/mouse_b_OFT.mp4",
            "/experiment/mouse_a_NOT.mp4",
            "/experiment/mouse_b_NOT.mp4",
        ]
        oft, oft_error = interactive_tools._resolve_experiment_video_selection(
            available,
            ["mouse_a_OFT.mp4", "mouse_b_OFT.mp4"],
            all_videos=False,
        )
        not_videos, not_error = interactive_tools._resolve_experiment_video_selection(
            available,
            ["mouse_a_NOT.mp4", "mouse_b_NOT.mp4"],
            all_videos=False,
        )

        self.assertIsNone(oft_error)
        self.assertIsNone(not_error)
        self.assertEqual(oft, available[:2])
        self.assertEqual(not_videos, available[2:])

    def test_per_video_object_counts_cannot_expand_selected_video_set(self):
        selected = ["/experiment/mouse_a_OFT.mp4", "/experiment/mouse_b_OFT.mp4"]
        counts, error = interactive_tools._normalize_experiment_object_counts(
            selected,
            {
                "mouse_a_OFT.mp4": 1,
                "mouse_b_OFT.mp4": 1,
                "mouse_c_NOT.mp4": 1,
            },
            max_count=1,
        )

        self.assertIsNone(counts)
        self.assertIn("outside the selected set", error)
        self.assertIn("mouse_c_NOT.mp4", error)

    def test_model_preview_fingerprint_is_bound_to_full_video_selection(self):
        tracking_objects = [
            {
                "name": "mouse",
                "phrase": "the mouse",
                "keypoints": [{"name": "body_center"}],
            }
        ]
        oft = interactive_tools._tracking_request_fingerprint(
            video_path="/experiment/mouse_a_OFT.mp4",
            tracking_objects=tracking_objects,
            scope="experiment_shared",
            tracking_request={
                "selected_video_paths": [
                    "/experiment/mouse_a_OFT.mp4",
                    "/experiment/mouse_b_OFT.mp4",
                ]
            },
        )
        mixed = interactive_tools._tracking_request_fingerprint(
            video_path="/experiment/mouse_a_OFT.mp4",
            tracking_objects=tracking_objects,
            scope="experiment_shared",
            tracking_request={
                "selected_video_paths": [
                    "/experiment/mouse_a_OFT.mp4",
                    "/experiment/mouse_c_NOT.mp4",
                ]
            },
        )

        self.assertNotEqual(oft, mixed)

    def test_saved_model_approval_restores_exact_previewed_video_request(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = {}
            videos = {}
            for name in ("mouse_a_OFT.mp4", "mouse_b_OFT.mp4", "mouse_c_NOT.mp4"):
                path = os.path.join(tmpdir, name)
                open(path, "wb").close()
                paths[name] = path
                videos[name] = {"filename": name, "path": path, "tracking_status": "pending"}
            previewed_objects = [
                {
                    "name": "mouse",
                    "phrase": "the mouse",
                    "keypoints": [{"name": "nose"}],
                }
            ]
            selected = [paths["mouse_a_OFT.mp4"], paths["mouse_b_OFT.mp4"]]
            tracking_request = {
                "tracking_objects": previewed_objects,
                "tracking_scope": "experiment_shared",
                "target_video_paths": selected,
                "selected_video_paths": selected,
                "all_videos": False,
                "per_video_object_counts": {path: 1 for path in selected},
            }
            state = {
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_metadata": {"videos_folder": tmpdir, "videos": videos},
                    "tracking_state": {
                        "processed_videos": [],
                        "tracking_status": {},
                        "tracking_results": {},
                    },
                    "analysis_context": {},
                    "pending_actions": {
                        "tracking_model_preview": {
                            "candidates": [{"id": "model-1"}],
                            "tracking_request": tracking_request,
                        }
                    },
                }
            }

            with (
                mock.patch.object(interactive_tools, "GroundingTracking"),
                mock.patch.object(interactive_tools, "_pending_model_action_authorized", return_value=True),
                mock.patch.object(
                    interactive_tools,
                    "_load_requested_tracking_model_card",
                    return_value=({"id": "model-1"}, None),
                ),
                mock.patch.object(
                    interactive_tools,
                    "_run_model_card_over_videos",
                    return_value={"results_by_video": {}, "output_videos": []},
                ) as run_model,
            ):
                interactive_tools.track_behavior_features.func(
                    state,
                    tracking_objects=[
                        {
                            "name": "mouse",
                            "phrase": "the mouse",
                            "keypoints": [{"name": "body_center"}],
                        }
                    ],
                    model_reuse_action="use_existing",
                    model_id="model-1",
                )

        self.assertEqual(run_model.call_args.kwargs["video_paths"], selected)
        self.assertEqual(run_model.call_args.kwargs["tracking_objects"], previewed_objects)

    def test_saved_model_approval_survives_cuda_failure_for_same_request_retry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "mouse.mp4")
            open(video_path, "wb").close()
            tracking_objects = interactive_tools.validate_tracking_objects(
                [
                    {
                        "name": "mouse",
                        "phrase": "the mouse",
                        "keypoints": [{"name": "body_center"}],
                    }
                ]
            )
            tracking_request = {
                "tracking_objects": tracking_objects,
                "video_path": video_path,
                "tracking_scope": "single_video",
                "target_video_paths": [],
                "selected_video_paths": [video_path],
                "all_videos": False,
                "per_video_object_counts": None,
            }
            label_order, _ranges, _groups, _unordered = interactive_tools._sparse_tracking_group_layout(
                tracking_objects
            )
            state = {
                "messages": [
                    HumanMessage(content="track the mouse"),
                    HumanMessage(content="use model-alpha"),
                ],
                "analysis_data": {
                    "experiment_root": tmpdir,
                    "video_path": video_path,
                    "video_metadata": {
                        "videos_folder": tmpdir,
                        "videos": {
                            "mouse.mp4": {
                                "filename": "mouse.mp4",
                                "path": video_path,
                                "tracking_status": "pending",
                            }
                        },
                    },
                    "tracking_state": {
                        "processed_videos": [],
                        "tracking_status": {},
                        "tracking_results": {},
                    },
                    "analysis_context": {},
                    "pending_actions": {
                        "tracking_model_preview": {
                            "scope": "single_video",
                            "video_path": video_path,
                            "label_order": label_order,
                            "tracking_request": tracking_request,
                            "request_fingerprint": interactive_tools._tracking_request_fingerprint(
                                video_path=video_path,
                                tracking_objects=tracking_objects,
                                scope="single_video",
                                tracking_request=tracking_request,
                            ),
                            "candidates": [{"id": "model-alpha"}],
                            "requires_user_confirmation": True,
                            "user_message_count_at_creation": 1,
                        }
                    },
                },
            }

            with (
                mock.patch.object(interactive_tools, "GroundingTracking"),
                mock.patch.object(
                    interactive_tools,
                    "_load_requested_tracking_model_card",
                    return_value=({"id": "model-alpha"}, None),
                ),
                mock.patch.object(
                    interactive_tools,
                    "_run_tracking_from_model_card",
                    return_value={"error": "CUDA out of memory"},
                ) as run_model,
            ):
                with self.assertRaisesRegex(ToolException, "CUDA out of memory"):
                    interactive_tools.track_behavior_features.func(
                        state,
                        model_reuse_action="use_existing",
                        model_id="model-alpha",
                    )
                state["messages"].append(HumanMessage(content="I fixed CUDA, continue please"))
                with self.assertRaisesRegex(ToolException, "CUDA out of memory"):
                    interactive_tools.track_behavior_features.func(
                        state,
                        model_reuse_action="use_existing",
                        model_id="model-alpha",
                    )

        self.assertEqual(run_model.call_count, 2)
        pending = state["analysis_data"]["pending_actions"]["tracking_model_preview"]
        self.assertFalse(pending["requires_user_confirmation"])
        self.assertEqual(
            pending["approved_selection"]["model_id"],
            "model-alpha",
        )

    def test_train_fresh_approval_restores_exact_pending_video_request(self):
        tracking_request = {
            "tracking_objects": [
                {
                    "name": "mouse",
                    "phrase": "the mouse",
                    "keypoints": [{"name": "body_center"}],
                }
            ],
            "tracking_scope": "experiment_shared",
            "target_video_paths": ["mouse_a_OFT.mp4", "mouse_b_OFT.mp4"],
            "selected_video_paths": ["mouse_a_OFT.mp4", "mouse_b_OFT.mp4"],
            "all_videos": False,
            "per_video_object_counts": {
                "mouse_a_OFT.mp4": 1,
                "mouse_b_OFT.mp4": 1,
            },
        }
        analysis_data = {
            "pending_actions": {
                "tracking_training_required": {
                    "tracking_request": tracking_request,
                }
            }
        }

        restored = interactive_tools._pending_tracking_model_request(
            analysis_data,
            reuse_action="train_fresh",
            model_id=None,
        )

        self.assertEqual(restored, tracking_request)

    def test_shared_saved_model_cancellation_stops_before_next_video(self):
        cancel_event = threading.Event()
        calls = []

        def run_one(**kwargs):
            calls.append(kwargs["video_path"])
            cancel_event.set()
            return {"video_path": kwargs["video_path"], "labels": ["mouse_body_center"]}

        set_current_cancel_event(cancel_event)
        try:
            with mock.patch.object(
                interactive_tools,
                "_run_tracking_from_model_card",
                side_effect=run_one,
            ):
                with self.assertRaises(ExecutionCancelled):
                    interactive_tools._run_model_card_over_videos(
                        tracker=mock.Mock(),
                        analysis_data={},
                        video_paths=["mouse_a.mp4", "mouse_b.mp4"],
                        tracking_objects=[
                            {
                                "name": "mouse",
                                "phrase": "the mouse",
                                "keypoints": [{"name": "body_center"}],
                            }
                        ],
                        model_card={"id": "model-1"},
                    )
        finally:
            clear_current_cancel_event()

        self.assertEqual(calls, ["mouse_a.mp4"])

    def test_general_stop_interrupts_current_dense_inference_batch(self):
        class FakeCapture:
            released = False

            def isOpened(self):
                return True

            def release(self):
                self.released = True

        tracker = object.__new__(BehaveAgentPoseTracker)
        tracker.offline_fast_frame_batch_size = 4
        tracker.offline_fast_detector_batch_size = 4
        tracker._pose_model = None
        capture = FakeCapture()
        cancel_event = threading.Event()
        cancel_event.set()
        set_current_cancel_event(cancel_event)
        try:
            with mock.patch(
                "tools.interactive.behaveagent_pose.detector.cv2.VideoCapture",
                return_value=capture,
            ):
                with self.assertRaises(ExecutionCancelled):
                    tracker._stream_detections_offline_fast(
                        "mouse.mp4",
                        total_frames=4,
                        max_objects=1,
                    )
        finally:
            clear_current_cancel_event()

        self.assertTrue(capture.released)

    def test_saved_model_backend_does_not_convert_cancellation_to_failure(self):
        tracker = BehaveAgentPoseTracker()
        capture = mock.Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FRAME_COUNT: 4,
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
        }.get(prop, 0)
        runtime_layout = [
            {
                "group_index": 0,
                "group_card": {"id": "model-1"},
                "group_labels": ["mouse_body_center"],
                "groups": [[0]],
                "keypoints_per_object": 1,
                "saved_group_labels": ["mouse_body_center"],
                "saved_tracks": 1,
            }
        ]

        with (
            tempfile.TemporaryDirectory() as output_dir,
            mock.patch(
                "tools.interactive.behaveagent_pose.backend.cv2.VideoCapture",
                return_value=capture,
            ),
            mock.patch.object(
                tracker,
                "_model_card_runtime_layout",
                return_value=(runtime_layout, None),
            ),
            mock.patch.object(
                tracker,
                "_load_model_library_group",
                return_value=(True, {}),
            ),
            mock.patch.object(
                tracker,
                "_stream_detections",
                side_effect=ExecutionCancelled("stopped"),
            ),
        ):
            with self.assertRaisesRegex(ExecutionCancelled, "stopped"):
                tracker.track_from_model_card(
                    video_path="mouse.mp4",
                    model_card={"id": "model-1"},
                    label_order=["mouse_body_center"],
                    output_dir=output_dir,
                    artifact_prefix="mouse",
                )

    def test_video_search_merges_inventory_without_dropping_known_videos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            active_video = os.path.join(tmpdir, "Mouse_1_condition_A.mp4")
            open(active_video, "wb").close()
            state = {
                "analysis_data": {
                    "experiment_data": {"stale": True},
                    "video_metadata": {
                        "videos_folder": tmpdir,
                        "videos": {
                            "generated_overlay.mp4": {
                                "filename": "generated_overlay.mp4",
                                "path": "/tmp/generated_overlay.mp4",
                                "processed": True,
                                "tracking_status": "completed",
                            }
                        },
                    },
                    "tracking_state": {"processed_videos": [], "tracking_status": {}, "tracking_results": {}},
                }
            }

            command = video_search.func(state, "call-1")

        analysis_data = command.update["analysis_data"]
        videos = analysis_data["video_metadata"]["videos"]
        self.assertIn("Mouse_1_condition_A.mp4", videos)
        self.assertIn("generated_overlay.mp4", videos)
        self.assertEqual(analysis_data["video_metadata"]["inventory_video_count"], 1)
        self.assertEqual(analysis_data["video_metadata"]["total_videos"], 2)
        self.assertIn("video_inventory", analysis_data)
        self.assertNotIn("experiment_data", analysis_data)

    def test_video_search_does_not_fallback_to_repo_videos_folder(self):
        command = video_search.func({"analysis_data": {}}, "call-1")

        message = command.update["messages"][0]
        self.assertEqual(getattr(message, "status", None), "error")
        self.assertIn("No active experiment videos folder", message.content)

    def test_segmentation_outputs_are_recorded_as_derived_without_changing_active_video(self):
        analysis_data = {
            "active_video_path": "/tmp/source_mouse.mp4",
            "video_path": "/tmp/source_mouse.mp4",
            "video_metadata": {
                "path": "/tmp/source_mouse.mp4",
                "name": "source_mouse",
                "videos": {
                    "source_mouse.mp4": {
                        "filename": "source_mouse.mp4",
                        "path": "/tmp/source_mouse.mp4",
                    }
                },
            },
            "analysis_context": {},
        }
        seg_output = {
            "success": True,
            "segmented_video": "/tmp/source_mouse_segmented.mp4",
            "mask_video": "/tmp/source_mouse_mask.mp4",
            "roi_data": {
                "videos": {
                    "mouse": "/tmp/source_mouse_mouse_roi.mp4",
                },
                "transforms": "/tmp/source_mouse_roi_transforms.json",
            },
        }

        interactive_tools._record_segmentation_derived_artifacts(
            analysis_data,
            source_video_path="/tmp/source_mouse.mp4",
            seg_output=seg_output,
        )

        self.assertEqual(analysis_data["active_video_path"], "/tmp/source_mouse.mp4")
        self.assertEqual(analysis_data["video_path"], "/tmp/source_mouse.mp4")
        self.assertEqual(analysis_data["video_metadata"]["path"], "/tmp/source_mouse.mp4")
        self.assertNotIn("source_mouse_segmented.mp4", analysis_data["video_metadata"]["videos"])
        derived = analysis_data["analysis_context"]["derived_videos"]
        self.assertEqual(derived["source_mouse.mp4"][0]["kind"], "segmentation_overlay")
        self.assertEqual(derived["source_mouse.mp4"][1]["kind"], "mask_video")
        self.assertEqual(derived["source_mouse.mp4"][2]["kind"], "roi_video")

    def test_tracking_tool_pauses_instead_of_clearing_pending_anchor_review(self):
        from core.state_utils import get_pending_action, set_pending_action

        pending = {
            "anchor_review_required": True,
            "mode": "behaveagent_iterative_refinement",
            "message": "Iterative refinement round is ready for review.",
            "entries": [],
        }
        state = {"analysis_data": {}}
        set_pending_action(state["analysis_data"], "anchor_review", pending)
        message, artifact = interactive_tools.track_behavior_features.func(
            state,
            tracking_objects=[
                {
                    "name": "object_1",
                    "phrase": "an object",
                    "keypoints": [{"name": "center"}],
                }
            ],
            video_path="/tmp/nonexistent.mp4",
        )

        self.assertTrue(message.startswith(pending["message"]))
        self.assertIn("No new grounding or training ran.", message)
        self.assertEqual(artifact, [])
        self.assertEqual(
            get_pending_action(state["analysis_data"], "anchor_review")["message"],
            pending["message"],
        )

    def test_explicit_redo_replaces_review_only_after_success_and_disables_anchor_reuse(self):
        from core.state_utils import get_pending_action, set_pending_action

        old_review = {"anchor_review_required": True, "entries": [], "message": "old review"}
        new_review = {"anchor_review_required": True, "entries": [], "message": "new grounding ready"}
        outcomes = [new_review, {"error": "grounding failed"}, {"skipped": True}]
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "fish.mp4")
            open(video_path, "wb").close()
            for outcome in outcomes:
                with self.subTest(outcome=outcome):
                    state = {
                        "analysis_data": {
                            "experiment_root": tmpdir,
                            "video_path": video_path,
                            "review_anchors_before_tracking": True,
                        }
                    }
                    set_pending_action(state["analysis_data"], "anchor_review", old_review)
                    with (
                        mock.patch.object(interactive_tools, "GroundingTracking"),
                        mock.patch.object(
                            interactive_tools,
                            "_maybe_build_paintpoint_manual_example_request",
                            return_value=None,
                        ) as examples,
                        mock.patch.object(interactive_tools, "_every_n_from_anchor_count", return_value=1),
                        mock.patch.object(
                            interactive_tools, "_run_structured_tracking", return_value=outcome
                        ) as run,
                    ):
                        with self.assertRaises(ToolException) if outcome.get("error") else nullcontext():
                            message, _ = interactive_tools.track_behavior_features.func(
                                state,
                                tracking_objects=[
                                    {
                                        "name": "fish",
                                        "phrase": "real fish excluding reflections",
                                        "keypoints": [{"name": "body_center"}],
                                    }
                                ],
                                video_path=video_path,
                                tracking_scope="single_video",
                                model_reuse_action="train_fresh",
                                force_retrack=True,
                            )
                    self.assertFalse(run.call_args.kwargs["reuse_saved_anchors"])
                    self.assertTrue(examples.call_args.kwargs["original_tracking_request"]["force_retrack"])
                    self.assertEqual(
                        run.call_args.kwargs["tracking_objects"][0]["phrase"],
                        "real fish excluding reflections",
                    )
                    expected_review = new_review if outcome is new_review else old_review
                    self.assertEqual(
                        get_pending_action(state["analysis_data"], "anchor_review")["message"],
                        expected_review["message"],
                    )
                    if outcome is new_review:
                        self.assertEqual(message, new_review["message"])

    def test_shared_redo_applies_anchor_reuse_policy_to_each_selected_video(self):
        video_paths = ["/experiment/fish_a.mp4", "/experiment/fish_b.mp4"]
        prepared = {"prepared_anchor_only": True, "sampled_frame_indices": [0]}
        for reuse_saved_anchors in (True, False):
            with (
                self.subTest(reuse_saved_anchors=reuse_saved_anchors),
                mock.patch.object(
                    interactive_tools,
                    "_allocate_experiment_anchor_counts",
                    return_value=dict(zip(video_paths, [3, 7])),
                ),
                mock.patch.object(interactive_tools, "_every_n_from_anchor_count", return_value=1),
                mock.patch.object(
                    interactive_tools, "_run_structured_tracking", return_value=prepared
                ) as run,
                mock.patch.object(
                    interactive_tools,
                    "_experiment_shared_review_request",
                    return_value={"anchor_review_required": True},
                ),
            ):
                interactive_tools._run_experiment_shared_tracking(
                    tracker=mock.Mock(grounding_backend="paintpoint"),
                    analysis_data={},
                    video_paths=video_paths,
                    tracking_objects=[
                        {"name": f"fish_{index}", "phrase": "real fish", "keypoints": [{"name": "center"}]}
                        for index in range(5)
                    ],
                    per_video_object_counts=dict(zip(video_paths, [2, 5])),
                    target_anchor_count=10,
                    review_anchors_before_tracking=True,
                    reuse_saved_anchors=reuse_saved_anchors,
                )
            self.assertEqual(run.call_count, 2)
            for call, path, count, budget in zip(run.call_args_list, video_paths, [2, 5], [3, 7]):
                self.assertEqual(call.kwargs["video_path"], path)
                self.assertEqual(len(call.kwargs["tracking_objects"]), count)
                self.assertEqual(call.kwargs["target_anchor_count"], budget)
                self.assertEqual(call.kwargs["reuse_saved_anchors"], reuse_saved_anchors)

    def test_explicit_redo_bypasses_saved_anchor_loader(self):
        tracker = mock.Mock(grounding_backend="paintpoint")
        tracker.extract_frames.return_value = ([], [], 30, 100)
        with mock.patch.object(
            interactive_tools,
            "_run_sparse_tracking_from_saved_anchors",
            side_effect=AssertionError("must not reuse anchors"),
        ):
            result = interactive_tools._run_sparse_segmented_grounding(
                tracker,
                {},
                "fish.mp4",
                [{"name": "fish", "phrase": "real fish", "keypoints": [{"name": "center"}]}],
                every_n=1,
                reuse_saved_anchors=False,
            )
        self.assertIn("No frames", result["error"])

    def test_grouped_review_bundle_continues_each_training_group_separately(self):
        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.long_term_memory_dir = None
        tracker.dense_tracking_backend = "behaveagent_pose"

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = os.path.join(tmpdir, "video.mp4")
            anchor_path = os.path.join(tmpdir, "anchors.npy")
            anchors = np.arange(24, dtype=np.float32).reshape(3, 8)
            np.save(anchor_path, anchors)
            bundle = {
                "video_path": video_path,
                "feature_tuples": [],
                "prompt": "",
                "every_n": 100,
                "fps": 30.0,
                "total_frames": 3,
                "sampled_frame_indices": [0],
                "tracking_mode": "sparse_segmented_grounding",
                "grounding_backend": "seedvl",
                "tracking_backend": "behaveagent_pose",
                "label_order": ["a_nose", "a_tail", "b_nose", "b_tail"],
                "all_labels": ["a_nose", "a_tail", "b_nose", "b_tail"],
                "color_map": {},
                "anchor_coords_path": anchor_path,
                "video_dir": tmpdir,
                "artifact_prefix": "video_all",
                "base": "video",
                "short_features": "all",
                "training_groups": [
                    {
                        "labels": ["a_nose", "a_tail"],
                        "col_start": 0,
                        "col_end": 4,
                        "permutation_invariant": False,
                        "n_instances": 1,
                        "instance_size": 2,
                    },
                    {
                        "labels": ["b_nose", "b_tail"],
                        "col_start": 4,
                        "col_end": 8,
                        "permutation_invariant": False,
                        "n_instances": 1,
                        "instance_size": 2,
                    },
                ],
            }
            bundle_path = os.path.join(tmpdir, "bundle.json")
            with open(bundle_path, "w", encoding="utf-8") as handle:
                json.dump(bundle, handle)

            seen_phases = []

            def fake_continue(anchor_phase, reviewed_anchor_path=None):
                del reviewed_anchor_path
                seen_phases.append(anchor_phase)
                coords = np.load(anchor_phase["anchor_coords_path"]).astype(np.float32)
                raw_path = os.path.join(
                    anchor_phase["video_dir"], f"{anchor_phase['artifact_prefix']}_raw.npy"
                )
                np.save(raw_path, coords)
                return {
                    **anchor_phase,
                    "anchor_coords": coords,
                    "raw_coords": coords,
                    "raw_coords_path": raw_path,
                    "dense_tracking": {"method": "fake_dense"},
                    "interpolated_mask": np.zeros(
                        (coords.shape[0], len(anchor_phase["label_order"])), dtype=bool
                    ),
                }

            def fake_finalize(prepared_data, output_path=None):
                del output_path
                return prepared_data

            tracker._continue_prepared_tracking = fake_continue
            tracker.finalize_prepared_tracking = fake_finalize

            result = tracker.continue_tracking_from_review_bundle(bundle_path)

        self.assertEqual(len(seen_phases), 2)
        self.assertEqual(seen_phases[0]["label_order"], ["a_nose", "a_tail"])
        self.assertEqual(seen_phases[1]["label_order"], ["b_nose", "b_tail"])
        self.assertEqual(result["label_order"], ["a_nose", "a_tail", "b_nose", "b_tail"])
        self.assertEqual(result["raw_coords"].shape, (3, 8))
        self.assertEqual(result["dense_tracking"]["training_groups"], 2)

    def test_sparse_segmented_grounding_uses_native_paintpoint_segmentation(self):
        frame = np.full((32, 40, 3), 17, dtype=np.uint8)
        frame[4:14, 6:18] = 99
        mask = np.zeros((32, 40), dtype=np.uint8)
        mask[4:14, 6:18] = 1

        class FakePaintPointGrounder:
            calls = []

            def segment_objects_batch(self, frames, target, expected_count=1):
                self.calls.append((len(frames), target, expected_count))
                return [
                    [
                        {
                            "mask": mask.copy(),
                            "bbox": [6.0, 4.0, 18.0, 14.0],
                            "centroid": [11.5, 8.5],
                        }
                    ]
                    for _ in frames
                ]

        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.grounding_backend = "paintpoint"
        tracker.paintpoint_use_direct_bbox_localization = False
        tracker.use_superresolution_for_grounding = False
        tracker.grounding_superresolution_scale = 4
        tracker.extract_frames = mock.Mock(return_value=([frame], [0], 30.0, 1))
        grounded_crops = []

        def fake_ground_standard_frames(crops, feature_tuples, prompt=None, unordered_groups=None):
            del feature_tuples, prompt, unordered_groups
            grounded_crops.extend(crop.copy() for crop in crops)
            return [[("nose", [3.0, 4.0])]]

        tracker._ground_standard_frames = mock.Mock(side_effect=fake_ground_standard_frames)
        tracker.get_label_color_map = mock.Mock(return_value={"subject_nose": "#ffffff"})

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker._resolve_video_output_context = mock.Mock(
                return_value={
                    "ltm_dir": tmpdir,
                    "video_dir": tmpdir,
                    "base": "video",
                    "short_features": "subject_nose",
                    "artifact_prefix": "video_subject_nose",
                }
            )
            with (
                mock.patch.object(
                    interactive_tools,
                    "_run_sparse_tracking_from_saved_anchors",
                    return_value=None,
                ),
                mock.patch.object(
                    interactive_tools,
                    "_video_segmenter_from_analysis",
                    side_effect=AssertionError("PaintPoint must not route through VideoSegmenter/NeuroSAM"),
                ),
                mock.patch(
                    "tools.interactive.paintpoint_grounder.PaintPointGrounder",
                    FakePaintPointGrounder,
                ),
            ):
                result = interactive_tools._run_sparse_segmented_grounding(
                    tracker=tracker,
                    analysis_data={"experiment_root": tmpdir, "grounding_backend": "paintpoint"},
                    video_path=os.path.join(tmpdir, "video.mp4"),
                    tracking_objects=[
                        {
                            "name": "subject",
                            "phrase": "black subject",
                            "keypoints": [{"name": "nose", "description": "nose"}],
                        }
                    ],
                    every_n=1,
                    prepare_only=True,
                )
            self.assertTrue(result["prepared_anchor_only"])
            self.assertEqual(FakePaintPointGrounder.calls, [(1, "black subject", 1)])
            self.assertEqual(len(grounded_crops), 1)
            self.assertEqual(grounded_crops[0][0, 0].tolist(), [17, 17, 17])
            self.assertEqual(grounded_crops[0][5, 7].tolist(), [99, 99, 99])
            phase = result["anchor_phase"]
            boxes = np.load(phase["object_boxes_path"])
            np.testing.assert_allclose(boxes[0, 0], [6.0, 4.0, 18.0, 14.0])
            anchors = np.load(phase["anchor_coords_path"])
            np.testing.assert_allclose(anchors[0], [7.0, 6.0])

    def test_sparse_segmented_grounding_manual_backend_skips_segmentation_and_grounding(self):
        frame = np.full((32, 40, 3), 17, dtype=np.uint8)

        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.grounding_backend = "manual"
        tracker.use_superresolution_for_grounding = False
        tracker.grounding_superresolution_scale = 4
        tracker.extract_frames = mock.Mock(return_value=([frame], [0], 30.0, 1))
        tracker._ground_standard_frames = mock.Mock(
            side_effect=AssertionError("manual backend must not auto-ground keypoints")
        )
        tracker.get_label_color_map = mock.Mock(return_value={"subject_nose": "#ffffff"})

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker._resolve_video_output_context = mock.Mock(
                return_value={
                    "ltm_dir": tmpdir,
                    "video_dir": tmpdir,
                    "base": "video",
                    "short_features": "subject_nose",
                    "artifact_prefix": "video_subject_nose",
                }
            )
            with (
                mock.patch.object(
                    interactive_tools,
                    "_run_sparse_tracking_from_saved_anchors",
                    return_value=None,
                ),
                mock.patch.object(
                    interactive_tools,
                    "_video_segmenter_from_analysis",
                    side_effect=AssertionError(
                        "manual backend must not route through VideoSegmenter/NeuroSAM"
                    ),
                ),
            ):
                result = interactive_tools._run_sparse_segmented_grounding(
                    tracker=tracker,
                    analysis_data={"experiment_root": tmpdir, "grounding_backend": "manual"},
                    video_path=os.path.join(tmpdir, "video.mp4"),
                    tracking_objects=[
                        {
                            "name": "subject",
                            "phrase": "black subject",
                            "keypoints": [{"name": "nose", "description": "nose"}],
                        }
                    ],
                    every_n=1,
                    prepare_only=True,
                )
            self.assertTrue(result["prepared_anchor_only"])
            tracker._ground_standard_frames.assert_not_called()
            phase = result["anchor_phase"]
            anchors = np.load(phase["anchor_coords_path"])
            self.assertTrue(np.isnan(anchors).all())
            boxes = np.load(phase["object_boxes_path"])
            self.assertTrue(np.isnan(boxes).all())
            self.assertIsNone(phase.get("object_masks_path"))

    def test_sparse_segmented_grounding_can_use_paintpoint_direct_bboxes(self):
        frame = np.full((32, 40, 3), 17, dtype=np.uint8)
        frame[4:14, 6:18] = 99
        mask = np.zeros((32, 40), dtype=np.uint8)
        mask[4:14, 6:18] = 1

        class FakePaintPointGrounder:
            bbox_calls = []
            silhouette_calls = []

            def detect_object_bboxes_batch(self, frames, target, expected_count=1):
                self.bbox_calls.append((len(frames), target, expected_count))
                return [
                    [
                        {
                            "mask": mask.copy(),
                            "bbox": [6.0, 4.0, 18.0, 14.0],
                            "centroid": [11.5, 8.5],
                            "source": "paintpoint_direct_bbox",
                        }
                    ]
                    for _ in frames
                ]

            def segment_objects_batch(self, frames, target, expected_count=1):
                self.silhouette_calls.append((len(frames), target, expected_count))
                raise AssertionError("Direct bbox mode must not call silhouette segmentation")

        tracker = GroundingTracking.__new__(GroundingTracking)
        tracker.grounding_backend = "paintpoint"
        tracker.paintpoint_use_direct_bbox_localization = True
        tracker.use_superresolution_for_grounding = False
        tracker.grounding_superresolution_scale = 4
        tracker.extract_frames = mock.Mock(return_value=([frame], [0], 30.0, 1))
        grounded_crops = []

        def fake_ground_standard_frames(crops, feature_tuples, prompt=None, unordered_groups=None):
            del feature_tuples, prompt, unordered_groups
            grounded_crops.extend(crop.copy() for crop in crops)
            return [[("nose", [3.0, 4.0])]]

        tracker._ground_standard_frames = mock.Mock(side_effect=fake_ground_standard_frames)
        tracker.get_label_color_map = mock.Mock(return_value={"subject_nose": "#ffffff"})

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker._resolve_video_output_context = mock.Mock(
                return_value={
                    "ltm_dir": tmpdir,
                    "video_dir": tmpdir,
                    "base": "video",
                    "short_features": "subject_nose",
                    "artifact_prefix": "video_subject_nose",
                }
            )
            with (
                mock.patch.object(
                    interactive_tools,
                    "_run_sparse_tracking_from_saved_anchors",
                    return_value=None,
                ),
                mock.patch.object(
                    interactive_tools,
                    "_video_segmenter_from_analysis",
                    side_effect=AssertionError("PaintPoint must not route through VideoSegmenter/NeuroSAM"),
                ),
                mock.patch(
                    "tools.interactive.paintpoint_grounder.PaintPointGrounder",
                    FakePaintPointGrounder,
                ),
            ):
                result = interactive_tools._run_sparse_segmented_grounding(
                    tracker=tracker,
                    analysis_data={
                        "experiment_root": tmpdir,
                        "grounding_backend": "paintpoint",
                        "paintpoint_use_direct_bbox_localization": True,
                    },
                    video_path=os.path.join(tmpdir, "video.mp4"),
                    tracking_objects=[
                        {
                            "name": "subject",
                            "phrase": "black subject",
                            "keypoints": [{"name": "nose", "description": "nose"}],
                        }
                    ],
                    every_n=1,
                    prepare_only=True,
                )
            self.assertTrue(result["prepared_anchor_only"])
            self.assertEqual(FakePaintPointGrounder.bbox_calls, [(1, "black subject", 1)])
            self.assertEqual(FakePaintPointGrounder.silhouette_calls, [])
            self.assertEqual(len(grounded_crops), 1)
            phase = result["anchor_phase"]
            boxes = np.load(phase["object_boxes_path"])
            np.testing.assert_allclose(boxes[0, 0], [6.0, 4.0, 18.0, 14.0])
            anchors = np.load(phase["anchor_coords_path"])
            np.testing.assert_allclose(anchors[0], [7.0, 6.0])

    def test_paintpoint_roi_object_from_mask_uses_ten_percent_bbox_padding(self):
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[80:120, 90:130] = 1

        roi = interactive_tools._roi_object_from_mask(
            frame,
            mask,
            anchor_frame_idx=0,
            margin=None,
            roi_render_mode="raw_bbox",
        )

        self.assertIsNotNone(roi)
        crop = roi["crop"]
        transform = roi["transform"]
        self.assertEqual(crop.shape[:2], (48, 48))
        self.assertEqual(transform["crop_x1"], 86)
        self.assertEqual(transform["crop_y1"], 76)
        self.assertEqual(transform["crop_x2"], 134)
        self.assertEqual(transform["crop_y2"], 124)
