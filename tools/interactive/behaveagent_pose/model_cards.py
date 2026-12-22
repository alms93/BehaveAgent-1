"""Restore saved pose weights and map runtime instances to checkpoint channels."""

from __future__ import annotations

import os

import numpy as np

from core.tracking_schema import normalize_keypoint_name
from tools.interactive.behaveagent_pose.core import (
    _BehaveAgentPoseModel,
    _checkpoint_weights,
    _CropPoseModel,
    _infer_center_keypoint_indices,
    _infer_instance_groups,
    torch,
)
from tools.interactive.tracking_model_library import restore_model_groups


def _saved_crop_channels(state: dict) -> int:
    """Read the crop layout from the learned adapter, including RGB-only models."""
    if "cue_adapter.weight" not in state and "cue_adapter.bias" not in state:
        return 3
    shape = tuple(getattr(state.get("cue_adapter.weight"), "shape", ()))
    if shape not in {(3, 4, 1, 1), (3, 6, 1, 1)}:
        raise ValueError(f"Unsupported pose cue adapter shape {shape}. Expected a 4- or 6-channel crop.")
    return shape[1]


class BehaveAgentModelCardMixin:
    def _load_model_library_group(
        self,
        *,
        group_card: dict,
        label_order: list[str],
        groups: list[list[int]],
        output_dir: str,
        artifact_prefix: str,
    ) -> tuple[bool, dict]:
        diagnostics = dict(group_card.get("diagnostics") or {})
        files = dict(group_card.get("files") or {})
        detector_path = files.get("detector_model")
        if not detector_path or not os.path.isfile(str(detector_path)):
            return False, {
                "message": f"Saved detector checkpoint is missing for model group {group_card.get('index', 0)}."
            }

        crop_path = files.get("crop_pose_model")
        training = diagnostics.get("training")
        crop_run = training.get("crop_pose") if isinstance(training, dict) else None
        trained_crop = isinstance(crop_run, dict) and crop_run.get("trained")
        if (crop_path or trained_crop) and not (crop_path and os.path.isfile(str(crop_path))):
            return False, {
                "message": f"Saved crop pose checkpoint is missing for model group {group_card.get('index', 0)}."
            }

        def _int_value(key: str, current: int) -> int:
            try:
                value = diagnostics.get(key)
                return int(value) if value is not None else int(current)
            except Exception:
                return int(current)

        def _float_value(key: str, current: float) -> float:
            try:
                value = diagnostics.get(key)
                return float(value) if value is not None else float(current)
            except Exception:
                return float(current)

        num_keypoints = len(groups[0]) if groups else int(diagnostics.get("keypoints_per_object") or 1)
        max_objects = len(groups)
        self.input_size = _int_value("input_size", self.input_size)
        self.heatmap_size = _int_value("heatmap_size", self.heatmap_size)
        self.crop_size = _int_value("crop_size", self.crop_size)
        self.crop_heatmap_size = _int_value("crop_heatmap_size", self.crop_heatmap_size)
        self.backbone_name = str(diagnostics.get("backbone_name") or self.backbone_name)
        self.detector_backbone_name = str(
            diagnostics.get("detector_backbone_name")
            or diagnostics.get("backbone_name")
            or self.detector_backbone_name
        )
        self.crop_backbone_name = str(
            diagnostics.get("crop_backbone_name")
            or diagnostics.get("backbone_name")
            or self.crop_backbone_name
        )
        sigma_diag = diagnostics.get("sigma")
        if isinstance(sigma_diag, dict):
            try:
                self.detector_sigma = float(
                    sigma_diag.get("detector_value")
                    or (sigma_diag.get("detector") or {}).get("value")
                    or self.detector_sigma
                )
            except Exception:
                pass
            try:
                self.crop_sigma = float(
                    sigma_diag.get("crop_value")
                    or (sigma_diag.get("crop") or {}).get("value")
                    or self.crop_sigma
                )
                self.sigma = float(self.crop_sigma)
            except Exception:
                pass
            self._sigma_diag = sigma_diag
        self.crop_pad_frac = _float_value("crop_pad_frac", self.crop_pad_frac)
        self.object_side_multiplier = _float_value("object_side_multiplier", self.object_side_multiplier)
        self.infer_crop_side_multiplier = _float_value(
            "infer_crop_side_multiplier", self.infer_crop_side_multiplier
        )
        self._load_duplicate_keypoint_guard_from_diagnostics(diagnostics)

        def _saved_active_count(key: str) -> int:
            section = diagnostics.get(key)
            active = section.get("active") if isinstance(section, dict) else []
            count = 0
            for item in active or []:
                if not isinstance(item, dict):
                    continue
                try:
                    if len([int(v) for v in (item.get("local_indices") or [])]) >= 2:
                        count += 1
                except Exception:
                    continue
            return int(count)

        unordered_state_diag = {
            "enabled": bool(_saved_active_count("unordered_keypoint_groups") > 0),
            "deferred_until_after_raw_linking": True,
            "group_count": _saved_active_count("unordered_keypoint_groups"),
            "spacing_count": _saved_active_count("unordered_group_spacing"),
            "object_axis_count": _saved_active_count("object_local_axis"),
        }
        self._unordered_keypoint_groups = []
        self._unordered_group_spacing = {}
        self._object_local_axis_by_group = {}
        self._unordered_group_axis_ref = {}
        self._unordered_keypoint_group_diag = {
            "enabled": False,
            "reason": "deferred_until_after_raw_linking",
            "active_count": 0,
            "saved_active_count": int(unordered_state_diag["group_count"]),
        }
        self._unordered_group_spacing_diag = {
            "enabled": False,
            "reason": "deferred_until_after_raw_linking",
            "active_count": 0,
            "saved_active_count": int(unordered_state_diag["spacing_count"]),
        }
        self._object_local_axis_diag = {
            "enabled": False,
            "reason": "deferred_until_after_raw_linking",
            "active_count": 0,
            "saved_active_count": int(unordered_state_diag["object_axis_count"]),
        }
        crop_stats = diagnostics.get("crop_side_stats")
        self._crop_side_stats = dict(crop_stats) if isinstance(crop_stats, dict) else {}
        default_side = None
        if isinstance(diagnostics.get("match_gate"), dict):
            default_side = diagnostics["match_gate"].get("object_side_px")
        if default_side is None and self._crop_side_stats:
            default_side = self._crop_side_stats.get("p50") or self._crop_side_stats.get("median")
        try:
            if default_side is not None and np.isfinite(float(default_side)) and float(default_side) > 1.0:
                self._default_crop_side = float(default_side)
        except Exception:
            pass
        center_offset = diagnostics.get("crop_center_offset")
        if isinstance(center_offset, dict):
            offset_xy = center_offset.get("offset_xy")
            try:
                arr = np.asarray(offset_xy, dtype=np.float32)
                if arr.shape == (2,) and np.isfinite(arr).all():
                    self._pose_crop_center_offset = arr
                    self._pose_crop_center_offset_diag = dict(center_offset)
            except Exception:
                pass

        self._shared_landmark_calibration = None
        self._model = _BehaveAgentPoseModel(
            int(num_keypoints),
            int(self.input_size),
            int(self.heatmap_size),
            backbone_name=self.detector_backbone_name,
        ).to(self.device)
        state = torch.load(str(detector_path), map_location=self.device)
        try:
            self._model.load_detector_state(state)
        except (ValueError, RuntimeError) as exc:
            self._model = None
            return False, {"message": str(exc)}
        self._model.eval()

        self._pose_model = None
        if crop_path:
            crop_state = torch.load(str(crop_path), map_location=self.device)
            try:
                crop_state = _checkpoint_weights(crop_state)
                channels = _saved_crop_channels(crop_state)
            except ValueError as exc:
                return False, {"message": str(exc)}
            self._pose_model = _CropPoseModel(
                int(num_keypoints),
                int(self.crop_size),
                int(self.crop_heatmap_size),
                backbone_name=self.crop_backbone_name,
                cue_conditioned=channels > 3,
                relative_cue=channels == 6,
            ).to(self.device)
            self._pose_model.load_state_dict(crop_state, strict=True)
            self._pose_model.eval()

        self._active_num_keypoints = int(num_keypoints)
        self._active_permutation_invariant = bool(diagnostics.get("permutation_invariant", False))
        self._active_instance_count = int(max_objects)
        self._center_keypoint_local_indices = _infer_center_keypoint_indices(label_order, groups)
        if isinstance(diagnostics.get("center_keypoint_local_indices"), list):
            try:
                saved_centers = [
                    None if value is None else int(value)
                    for value in diagnostics["center_keypoint_local_indices"]
                ]
                if len(saved_centers) == len(groups):
                    self._center_keypoint_local_indices = saved_centers
            except Exception:
                pass
        self._keypoint_anchor_supported = np.ones(int(num_keypoints), dtype=bool)
        self._keypoint_anchor_support_diag = {
            "enabled": False,
            "reason": "model_library_inference_has_no_sparse_anchors",
            "supported_indices": list(range(int(num_keypoints))),
            "unsupported_indices": [],
        }
        motion_diag = diagnostics.get("motion_gate")
        self._motion_gate_diag = (
            dict(motion_diag)
            if isinstance(motion_diag, dict)
            else {
                "enabled": False,
                "configured_px": float(self.track_max_step_px),
                "active_px": float(self.track_max_step_px),
                "reason": "model_library_default",
            }
        )
        try:
            self._active_track_max_step_px = float(
                self._motion_gate_diag.get("active_px", self.track_max_step_px)
            )
        except Exception:
            self._active_track_max_step_px = float(self.track_max_step_px)
        nms_diag = diagnostics.get("nms_distance")
        self._nms_diag = (
            dict(nms_diag)
            if isinstance(nms_diag, dict)
            else {
                "enabled": False,
                "active_raw_px": None,
                "reason": "model_library_default",
            }
        )
        try:
            raw_nms = self._nms_diag.get("active_raw_px")
            self._active_nms_min_distance_raw_px = None if raw_nms is None else float(raw_nms)
        except Exception:
            self._active_nms_min_distance_raw_px = None
        self.single_keypoint_uses_detector_center = bool(
            diagnostics.get("single_keypoint_uses_detector_center", self.single_keypoint_uses_detector_center)
        )
        self.multi_object_single_keypoint_crop_pose = bool(
            diagnostics.get(
                "multi_object_single_keypoint_crop_pose", self.multi_object_single_keypoint_crop_pose
            )
        )
        self._single_keypoint_detector_center_active = bool(
            diagnostics.get(
                "single_keypoint_detector_center_active",
                self.single_keypoint_uses_detector_center
                and int(num_keypoints) == 1
                and not (self.multi_object_single_keypoint_crop_pose and int(max_objects) > 1),
            )
        )
        self._configure_debug_detector_output(output_dir, artifact_prefix, label_order)
        self._configure_debug_crop_output(output_dir, artifact_prefix, label_order)
        return True, {
            "detector_model": str(detector_path),
            "crop_pose_model": str(crop_path) if crop_path else None,
            "diagnostics": diagnostics,
            "unordered_state": unordered_state_diag,
        }

    @staticmethod
    def _model_card_group_keypoint_count(group_card: dict) -> tuple[int, int]:
        diagnostics = dict((group_card or {}).get("diagnostics") or {})
        saved_labels = [str(v) for v in ((group_card or {}).get("label_order") or [])]
        try:
            saved_tracks = int(diagnostics.get("tracks") or diagnostics.get("max_objects") or 0)
        except Exception:
            saved_tracks = 0
        if saved_tracks <= 0:
            saved_tracks = 1
        try:
            keypoints_per_object = int(diagnostics.get("keypoints_per_object") or 0)
        except Exception:
            keypoints_per_object = 0
        if keypoints_per_object <= 0 and saved_labels and len(saved_labels) % saved_tracks == 0:
            keypoints_per_object = max(1, len(saved_labels) // saved_tracks)
        if keypoints_per_object <= 0:
            keypoints_per_object = max(1, len(saved_labels) or 1)
        return keypoints_per_object, saved_tracks

    @staticmethod
    def _strip_block_prefix(block: list[str]) -> list[str]:
        prefix = os.path.commonprefix(list(block))
        return [label[len(prefix) :] for label in block]

    @staticmethod
    def _normalized_block(block: list[str]) -> list[str]:
        # Keep the first landmark token even if its initial letters happen
        # to match across the whole block (e.g. base_of_tail, body_center).
        prefix, boundary, _ = os.path.commonprefix(block).rpartition("_")
        start = len(prefix) + len(boundary)
        return [normalize_keypoint_name(label[start:]) for label in block]

    @classmethod
    def _saved_label_permutation(
        cls,
        requested_labels: list[str],
        saved_labels: list[str],
        keypoints_per_object: int,
    ) -> list[int] | None:
        """Per-label source indices mapping saved-model channels onto requested labels.

        Model reuse may match on keypoint set alone, so the saved per-object
        keypoint order can differ from the requested label order while the
        checkpoint's channels stay in saved order. Returns None when the orders
        already agree or no unambiguous name mapping exists (then positional
        assignment is kept).
        """
        if not saved_labels or keypoints_per_object <= 0:
            return None
        if len(saved_labels) % keypoints_per_object != 0 or len(requested_labels) % keypoints_per_object != 0:
            return None
        saved_block = [str(v) for v in saved_labels[:keypoints_per_object]]
        saved_names = cls._strip_block_prefix(saved_block)
        if len(set(saved_names)) != len(saved_names):
            return None
        permutation: list[int] = []
        for start in range(0, len(requested_labels), keypoints_per_object):
            requested_block = [str(v) for v in requested_labels[start : start + keypoints_per_object]]
            if requested_block == saved_block:
                permutation.extend(range(start, start + keypoints_per_object))
                continue
            requested_names = cls._strip_block_prefix(requested_block)
            source_names = saved_names
            if sorted(requested_names) != sorted(saved_names):
                source_names = cls._normalized_block(saved_block)
                requested_names = cls._normalized_block(requested_block)
                if len(set(source_names)) != len(source_names) or sorted(requested_names) != sorted(
                    source_names
                ):
                    return None
            permutation.extend(start + source_names.index(name) for name in requested_names)
        if permutation == list(range(len(requested_labels))):
            return None
        return permutation

    @staticmethod
    def _model_channel_labels(layout: dict) -> list[str]:
        """Put runtime instance names in the channel order used by the checkpoint."""
        labels = list(layout["group_labels"])
        permutation = layout.get("channel_permutation")
        if not permutation:
            return labels
        return [labels[index] for index in np.argsort(permutation)]

    def _model_card_runtime_layout(
        self, model_card: dict, label_order: list[str]
    ) -> tuple[list[dict], dict | None]:
        card_groups = restore_model_groups(model_card.get("groups") or [])
        if not card_groups:
            return [], {"message": "The saved model card has no loadable groups."}
        labels = [str(v) for v in (label_order or [])]
        if not labels:
            return [], {"message": "No labels were provided for saved-model inference."}

        if len(card_groups) == 1:
            group_card = card_groups[0]
            saved_labels = [str(v) for v in (group_card.get("label_order") or [])]
            keypoints_per_object, saved_tracks = self._model_card_group_keypoint_count(group_card)
            if len(labels) % keypoints_per_object != 0:
                return [], {
                    "message": (
                        f"Saved model keypoint schema has {keypoints_per_object} keypoint(s) per object, "
                        f"but this request has {len(labels)} output label(s)."
                    )
                }
            runtime_tracks = max(1, len(labels) // keypoints_per_object)
            groups = _infer_instance_groups(labels, runtime_tracks, keypoints_per_object)
            if not groups or any(len(item) != keypoints_per_object for item in groups):
                return [], {"message": "Saved model group has an incompatible object/keypoint layout."}
            return [
                {
                    "group_index": 0,
                    "group_card": group_card,
                    "group_labels": labels,
                    "groups": groups,
                    "keypoints_per_object": int(keypoints_per_object),
                    "max_objects": int(runtime_tracks),
                    "saved_tracks": int(saved_tracks),
                    "saved_group_labels": saved_labels,
                    "channel_permutation": self._saved_label_permutation(
                        labels, saved_labels, keypoints_per_object
                    ),
                    "count_flexible": bool(
                        runtime_tracks != saved_tracks or len(labels) != len(saved_labels)
                    ),
                }
            ], None

        # When all labels are known, associate a model with its subject before
        # permuting its keypoints. Older cards can have only local channel names.
        indexed = list(enumerate(card_groups))
        owners = {str(label): i for i, g in indexed for label in g.get("label_order") or []}
        lengths = [len(g.get("label_order") or []) for g in card_groups]
        if all(lengths) and len(owners) == sum(lengths) == len(labels) and set(labels) == owners.keys():
            order = [owners[label] for label in labels]
            blocks = [i for j, i in enumerate(order) if j == 0 or i != order[j - 1]]
            if len(set(blocks)) != len(blocks):
                return [], {"message": "Keep the landmarks of each saved model group together."}
            indexed = [(i, card_groups[i]) for i in blocks]

        layout: list[dict] = []
        cursor = 0
        for group_idx, group_card in indexed:
            saved_labels = [str(v) for v in (group_card.get("label_order") or [])]
            group_len = len(saved_labels)
            if group_len <= 0:
                return [], {"message": f"Saved model group {group_idx + 1} has no labels."}
            if cursor + group_len > len(labels):
                return [], {
                    "message": (
                        "The saved model expects more labels than this request provides "
                        f"(needed {cursor + group_len}, got {len(labels)})."
                    )
                }
            group_labels = labels[cursor : cursor + group_len]
            cursor += group_len
            keypoints_per_object, saved_tracks = self._model_card_group_keypoint_count(group_card)
            if len(group_labels) % keypoints_per_object != 0:
                return [], {
                    "message": f"Saved model group {group_idx + 1} has an incompatible object/keypoint layout."
                }
            runtime_tracks = max(1, len(group_labels) // keypoints_per_object)
            groups = _infer_instance_groups(group_labels, runtime_tracks, keypoints_per_object)
            if not groups or any(len(item) != keypoints_per_object for item in groups):
                return [], {
                    "message": f"Saved model group {group_idx + 1} has an incompatible object/keypoint layout."
                }
            layout.append(
                {
                    "group_index": int(group_idx),
                    "group_card": group_card,
                    "group_labels": group_labels,
                    "groups": groups,
                    "keypoints_per_object": int(keypoints_per_object),
                    "max_objects": int(runtime_tracks),
                    "saved_tracks": int(saved_tracks),
                    "saved_group_labels": saved_labels,
                    "channel_permutation": self._saved_label_permutation(
                        group_labels, saved_labels, keypoints_per_object
                    ),
                    "count_flexible": False,
                }
            )
        if cursor != len(labels):
            return [], {
                "message": f"The saved model consumed {cursor} labels, but this request has {len(labels)} labels."
            }
        return layout, None
