"""Orchestrate training, inference, linking and export for the pose tracker."""

from __future__ import annotations

import logging
import os
import time
import traceback
from dataclasses import dataclass

import cv2
import numpy as np

from core.cancellation import ExecutionCancelled, VideoInferenceSkipped
from core.file_store import atomic_save_array, atomic_write_json
from core.tracking_progress import emit_tracking_progress, tracking_diagnostic
from core.video_io import video_capture
from tools.interactive.behaveagent_pose.core import (
    _anchor_observations,
    _crop_sigma_divisor,
    _detector_sigma_divisor,
    _infer_center_keypoint_indices,
    _infer_instance_groups,
    _pose_flag,
    _smooth_tracks,
    nn,
    torch,
)
from tools.interactive.behaveagent_pose.core import (
    _crop_from_points as _crop_from_points,
)
from tools.interactive.behaveagent_pose.crop_pose import BehaveAgentCropPoseMixin
from tools.interactive.behaveagent_pose.debug import BehaveAgentDebugMixin
from tools.interactive.behaveagent_pose.detector import BehaveAgentDetectorMixin
from tools.interactive.behaveagent_pose.linker import BehaveAgentLinkerMixin
from tools.interactive.behaveagent_pose.model_cards import BehaveAgentModelCardMixin
from tools.interactive.behaveagent_pose.preview import BehaveAgentPreviewMixin
from tools.interactive.behaveagent_pose.refinement import PoseRefinementMixin
from tools.interactive.behaveagent_pose.unordered_slots import saved_landmark_warning, saved_unordered_groups
from tools.interactive.dense_tracking import DenseTrackingResult


@dataclass(frozen=True)
class _SharedLandmarkCalibration:
    labels: tuple[str, ...]
    groups: tuple[tuple[int, ...], ...]
    frame_shape: tuple[int, int]
    points: np.ndarray

    def matches(self, labels: list[str], groups: list[list[int]], frame_shape: tuple[int, int]) -> bool:
        return (
            self.labels == tuple(labels)
            and self.groups == tuple(map(tuple, groups))
            and self.frame_shape == frame_shape
        )


@dataclass
class _RefinedTracks:
    coordinates: np.ndarray
    confidence: np.ndarray
    interpolated_mask: np.ndarray
    duplicate_guard: dict
    unordered_slots: dict
    anchor_guard: dict
    smoothing: dict
    refinement: dict
    elapsed: float


class BehaveAgentPoseTracker(
    BehaveAgentPreviewMixin,
    BehaveAgentModelCardMixin,
    BehaveAgentDebugMixin,
    BehaveAgentCropPoseMixin,
    BehaveAgentDetectorMixin,
    BehaveAgentLinkerMixin,
    PoseRefinementMixin,
):
    """Identity-free dense pose backend.

    The model predicts unordered object centers and keypoint offsets. Identity is
    assigned after detection by a small online tracker, so VLM anchor ordering is
    treated as observations rather than ground truth identity.
    """

    def __init__(self, backbone_name: str | None = None):
        self._configure_network(backbone_name)
        self._configure_heatmaps()
        self._configure_training()
        self._configure_detection()
        self._configure_association()
        self._configure_refinement()
        self._configure_crop_retries()
        self._initialize_tracker_state()
        self._configure_diagnostics()
        self._configure_crop_geometry()

    def _configure_network(self, backbone_name: str | None) -> None:
        base_backbone_name = (
            (backbone_name or os.environ.get("BEHAVEAGENT_POSE_BACKBONE", "efficientnet_v2_s"))
            .strip()
            .lower()
        )
        self.backbone_name = base_backbone_name
        self.detector_backbone_name = (
            os.environ.get("BEHAVEAGENT_POSE_DETECTOR_BACKBONE", "resnet18").strip().lower()
        )
        self.crop_backbone_name = (
            os.environ.get("BEHAVEAGENT_POSE_CROP_BACKBONE", base_backbone_name).strip().lower()
        )
        self.input_size = int(os.environ.get("BEHAVEAGENT_POSE_INPUT_SIZE", "256"))
        self.heatmap_size = int(os.environ.get("BEHAVEAGENT_POSE_HEATMAP_SIZE", "96"))
        self.crop_size = int(os.environ.get("BEHAVEAGENT_POSE_CROP_SIZE", "384"))
        self.crop_heatmap_size = int(os.environ.get("BEHAVEAGENT_POSE_CROP_HEATMAP_SIZE", "192"))
        self.batch_crop_pose_enabled = _pose_flag("BEHAVEAGENT_POSE_BATCH_CROP_POSE", default=False)
        self.offline_fast_inference_enabled = _pose_flag("BEHAVEAGENT_POSE_OFFLINE_FAST", default=True)
        self.offline_fast_detector_batch_size = max(
            1, int(os.environ.get("BEHAVEAGENT_POSE_OFFLINE_FAST_DETECTOR_BATCH_SIZE", "32"))
        )
        self.offline_fast_crop_batch_size = max(
            1, int(os.environ.get("BEHAVEAGENT_POSE_OFFLINE_FAST_CROP_BATCH_SIZE", "128"))
        )
        self.offline_fast_frame_batch_size = max(
            1, int(os.environ.get("BEHAVEAGENT_POSE_OFFLINE_FAST_FRAME_BATCH_SIZE", "128"))
        )
        self.fast_crop_input_enabled = _pose_flag("BEHAVEAGENT_POSE_FAST_CROP_INPUT", default=True)
        self.prealloc_crop_batch_enabled = _pose_flag("BEHAVEAGENT_POSE_PREALLOC_CROP_BATCH", default=True)
        self.pinned_crop_batch_enabled = _pose_flag("BEHAVEAGENT_POSE_PINNED_CROP_BATCH", default=True)
        self.offline_fast_candidate_decode_enabled = _pose_flag(
            "BEHAVEAGENT_POSE_OFFLINE_FAST_CANDIDATES", default=False
        )

    def _configure_heatmaps(self) -> None:
        legacy_sigma_env = os.environ.get("BEHAVEAGENT_POSE_SIGMA")
        detector_sigma_env = os.environ.get("BEHAVEAGENT_POSE_DETECTOR_SIGMA")
        crop_sigma_env = os.environ.get("BEHAVEAGENT_POSE_CROP_SIGMA")
        detector_sigma_divisor = _detector_sigma_divisor()
        detector_sigma_default = max(1.0, float(self.heatmap_size) / detector_sigma_divisor)
        self.detector_sigma_manual = detector_sigma_env is not None or legacy_sigma_env is not None
        self.detector_sigma_autotune = _pose_flag("BEHAVEAGENT_POSE_DETECTOR_SIGMA_AUTOTUNE", default=True)
        if detector_sigma_env is not None:
            self.detector_sigma = float(detector_sigma_env)
            detector_sigma_source = "BEHAVEAGENT_POSE_DETECTOR_SIGMA"
        elif legacy_sigma_env is not None:
            self.detector_sigma = float(legacy_sigma_env)
            detector_sigma_source = "BEHAVEAGENT_POSE_SIGMA"
        else:
            self.detector_sigma = float(detector_sigma_default)
            detector_sigma_source = f"default_heatmap_size/{detector_sigma_divisor:g}"
        self.crop_sigma_autotune = _pose_flag("BEHAVEAGENT_POSE_SIGMA_AUTOTUNE", default=True)
        self.crop_sigma_manual = crop_sigma_env is not None
        if crop_sigma_env is not None:
            self.crop_sigma = float(crop_sigma_env)
            crop_sigma_source = "BEHAVEAGENT_POSE_CROP_SIGMA"
        elif self.crop_sigma_autotune:
            self.crop_sigma = float(self.crop_heatmap_size) / _crop_sigma_divisor()
            crop_sigma_source = "autotune_pending"
        else:
            self.crop_sigma = float(
                legacy_sigma_env if legacy_sigma_env is not None else str(self.heatmap_size / 32.0)
            )
            crop_sigma_source = "BEHAVEAGENT_POSE_SIGMA" if legacy_sigma_env is not None else "legacy_default"
        self.sigma = float(self.crop_sigma)
        self._sigma_diag: dict = {
            "detector": {
                "value": float(self.detector_sigma),
                "source": detector_sigma_source,
                "heatmap_divisor": float(detector_sigma_divisor),
                "autotune_enabled": bool(self.detector_sigma_autotune),
                "manual": bool(self.detector_sigma_manual),
            },
            "crop": {
                "value": float(self.crop_sigma),
                "source": crop_sigma_source,
                "autotune_enabled": bool(self.crop_sigma_autotune),
                "manual": bool(self.crop_sigma_manual),
            },
        }

    def _configure_training(self) -> None:
        self.epochs = int(os.environ.get("BEHAVEAGENT_POSE_EPOCHS", "200"))
        self.crop_epochs = int(os.environ.get("BEHAVEAGENT_POSE_CROP_EPOCHS", "300"))
        self.crop_checkpoint_every = max(
            0, int(os.environ.get("BEHAVEAGENT_POSE_CROP_CHECKPOINT_EVERY", "20"))
        )
        self.training_validation_enabled = _pose_flag("BEHAVEAGENT_POSE_VALIDATE", default=False)
        self.training_validation_mode = (
            os.environ.get("BEHAVEAGENT_POSE_VALIDATION_MODE", "none").strip().lower()
        )
        self.training_validation_fraction = float(
            os.environ.get("BEHAVEAGENT_POSE_VALIDATION_FRACTION", "0.20")
        )
        self.training_validation_eval_every = max(
            1,
            int(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_EVAL_EVERY", "10")),
        )
        self.training_validation_patience = max(
            0,
            int(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_PATIENCE", "6")),
        )
        self.training_validation_warmup_epochs = max(
            0,
            int(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_WARMUP_EPOCHS", "80")),
        )
        self.training_validation_seed = int(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_SEED", "13"))
        self.training_validation_selection_metric = os.environ.get(
            "BEHAVEAGENT_POSE_VALIDATE_SELECTION_METRIC",
            "mAP",
        ).strip()
        self.training_validation_top_k = max(
            1,
            int(os.environ.get("BEHAVEAGENT_POSE_VALIDATE_TOP_K", "3")),
        )
        self.training_validation_scorer = None
        self.training_validation_final_scorer = None
        self.training_iteration_progress_interval_sec = max(
            0.0,
            float(os.environ.get("BEHAVEAGENT_POSE_ITERATION_PROGRESS_INTERVAL_SEC", "0.25")),
        )
        self._training_progress_last_emit_time: dict[str, float] = {}
        self.batch_size = int(os.environ.get("BEHAVEAGENT_POSE_BATCH_SIZE", "16"))
        self.crop_batch_size = int(
            os.environ.get(
                "BEHAVEAGENT_POSE_CROP_BATCH_SIZE",
                os.environ.get("BEHAVEAGENT_POSE_BATCH_SIZE", "16"),
            )
        )
        self.learning_rate = float(os.environ.get("BEHAVEAGENT_POSE_LR", "0.0003"))
        self.crop_learning_rate = float(os.environ.get("BEHAVEAGENT_POSE_CROP_LR", str(self.learning_rate)))
        self.detector_lr_plateau_enabled = _pose_flag("BEHAVEAGENT_POSE_DETECTOR_LR_PLATEAU", default=True)
        self.detector_lr_plateau_factor = float(
            os.environ.get("BEHAVEAGENT_POSE_DETECTOR_LR_PLATEAU_FACTOR", "0.5")
        )
        self.detector_lr_plateau_patience = int(
            os.environ.get("BEHAVEAGENT_POSE_DETECTOR_LR_PLATEAU_PATIENCE", "15")
        )
        self.detector_lr_plateau_min_lr = float(
            os.environ.get("BEHAVEAGENT_POSE_DETECTOR_LR_PLATEAU_MIN_LR", str(self.learning_rate * 0.05))
        )
        self.crop_lr_plateau_enabled = _pose_flag("BEHAVEAGENT_POSE_CROP_LR_PLATEAU", default=True)
        self.crop_lr_plateau_factor = float(os.environ.get("BEHAVEAGENT_POSE_CROP_LR_PLATEAU_FACTOR", "0.5"))
        self.crop_lr_plateau_patience = int(os.environ.get("BEHAVEAGENT_POSE_CROP_LR_PLATEAU_PATIENCE", "15"))
        self.crop_lr_plateau_min_lr = float(
            os.environ.get("BEHAVEAGENT_POSE_CROP_LR_PLATEAU_MIN_LR", str(self.crop_learning_rate * 0.05))
        )

    def _configure_detection(self) -> None:
        allow_zero_conf = _pose_flag("BEHAVEAGENT_POSE_ALLOW_ZERO_CONFIDENCE", default=False)
        self.min_confidence = float(os.environ.get("BEHAVEAGENT_POSE_MIN_CONFIDENCE", "0.20"))
        self.center_min_confidence = float(os.environ.get("BEHAVEAGENT_POSE_CENTER_MIN_CONFIDENCE", "0.08"))
        self.keypoint_min_confidence = float(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MIN_CONFIDENCE", "0.05")
        )
        self.keypoint_peak_min_confidence = float(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_PEAK_MIN_CONFIDENCE", "0.20")
        )
        self.fallback_keypoint_min_confidence = float(
            os.environ.get("BEHAVEAGENT_POSE_FALLBACK_KEYPOINT_MIN_CONFIDENCE", "0.02")
        )
        if not allow_zero_conf:
            self.min_confidence = max(
                self.min_confidence, float(os.environ.get("BEHAVEAGENT_POSE_MIN_CONFIDENCE_FLOOR", "0.10"))
            )
            self.center_min_confidence = max(
                self.center_min_confidence,
                float(os.environ.get("BEHAVEAGENT_POSE_CENTER_MIN_CONFIDENCE_FLOOR", "0.05")),
            )
            self.keypoint_min_confidence = max(
                self.keypoint_min_confidence,
                float(os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MIN_CONFIDENCE_FLOOR", "0.05")),
            )
            self.fallback_keypoint_min_confidence = max(
                self.fallback_keypoint_min_confidence,
                float(os.environ.get("BEHAVEAGENT_POSE_FALLBACK_KEYPOINT_MIN_CONFIDENCE_FLOOR", "0.02")),
            )
        self.fallback_max_predict_gap = int(os.environ.get("BEHAVEAGENT_POSE_FALLBACK_MAX_GAP", "45"))
        self.nms_min_distance_px = float(os.environ.get("BEHAVEAGENT_POSE_NMS_MIN_DISTANCE_PX", "24"))
        self.raw_detection_multiplier = float(
            os.environ.get("BEHAVEAGENT_POSE_RAW_DETECTION_MULTIPLIER", "2.0")
        )
        self.raw_detection_extra = int(os.environ.get("BEHAVEAGENT_POSE_RAW_DETECTION_EXTRA", "2"))
        self.raw_detection_cap = int(os.environ.get("BEHAVEAGENT_POSE_RAW_DETECTION_CAP", "24"))
        self.raw_candidate_nms_frac = float(os.environ.get("BEHAVEAGENT_POSE_RAW_CANDIDATE_NMS_FRAC", "0.5"))
        self.raw_candidate_nms_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_RAW_CANDIDATE_NMS_FLOOR_PX", "8.0")
        )
        self.detector_candidate_cap_to_max = _pose_flag(
            "BEHAVEAGENT_POSE_DETECTOR_CAP_TO_MAX_OBJECTS", default=True
        )

    def _configure_association(self) -> None:
        self.link_real_detections_only = _pose_flag(
            "BEHAVEAGENT_POSE_LINK_REAL_DETECTIONS_ONLY", default=True
        )
        self.max_fill_gap = int(os.environ.get("BEHAVEAGENT_POSE_MAX_FILL_GAP", "5"))
        self.track_max_step_px = float(os.environ.get("BEHAVEAGENT_POSE_TRACK_MAX_STEP_PX", "180"))
        self.smooth_window = int(os.environ.get("BEHAVEAGENT_POSE_SMOOTH_WINDOW", "3"))
        self.border_penalty_frac = float(os.environ.get("BEHAVEAGENT_POSE_BORDER_PENALTY_FRAC", "0.06"))
        self.sticky_roi_weight = float(os.environ.get("BEHAVEAGENT_POSE_STICKY_ROI_WEIGHT", "0.6"))
        self.sticky_roi_motion_decay = _pose_flag("BEHAVEAGENT_POSE_STICKY_ROI_MOTION_DECAY", default=True)
        self.track_match_floor_px = float(os.environ.get("BEHAVEAGENT_POSE_TRACK_MATCH_FLOOR_PX", "40.0"))
        self.track_match_object_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_TRACK_MATCH_OBJECT_FRAC", "0.30")
        )
        self.track_match_cap_px = float(os.environ.get("BEHAVEAGENT_POSE_TRACK_MATCH_CAP_PX", "120.0"))
        self.duplicate_track_distance_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_TRACK_DISTANCE_FRAC", "0.18")
        )
        self.duplicate_track_distance_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_TRACK_DISTANCE_FLOOR_PX", "12.0")
        )
        self.duplicate_track_distance_cap_px = float(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_TRACK_DISTANCE_CAP_PX", "24.0")
        )
        self.occlusion_missing_over_duplicate = _pose_flag(
            "BEHAVEAGENT_POSE_OCCLUSION_MISSING_OVER_DUPLICATE", default=True
        )
        self.duplicate_keypoint_guard_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_KEYPOINT_GUARD_FRAC", "0.35")
        )
        self.duplicate_keypoint_guard_percentile = float(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_KEYPOINT_GUARD_PERCENTILE", "5.0")
        )
        self.duplicate_keypoint_guard_min_samples = int(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_KEYPOINT_GUARD_MIN_SAMPLES", "3")
        )
        self.duplicate_track_weak_conf_ratio = float(
            os.environ.get("BEHAVEAGENT_POSE_DUPLICATE_TRACK_WEAK_CONF_RATIO", "0.35")
        )
        self.event_occlusion_memory_enabled = _pose_flag(
            "BEHAVEAGENT_POSE_EVENT_OCCLUSION_MEMORY", default=True
        )
        self.event_occlusion_distance_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_DISTANCE_FRAC", "0.55")
        )
        self.event_occlusion_distance_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_DISTANCE_FLOOR_PX", "35.0")
        )
        self.event_occlusion_distance_cap_px = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_DISTANCE_CAP_PX", "90.0")
        )
        self.event_occlusion_competition_margin_px = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_MARGIN_PX", "14.0")
        )
        self.event_occlusion_reacquire_min_gap = int(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_REACQUIRE_MIN_GAP", "2")
        )
        self.event_occlusion_reacquire_max_gap = int(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_REACQUIRE_MAX_GAP", "420")
        )
        self.event_occlusion_reacquire_gate_cap_px = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_REACQUIRE_GATE_CAP_PX", "220.0")
        )
        self.event_occlusion_reacquire_margin_px = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_REACQUIRE_MARGIN_PX", "8.0")
        )
        self.event_occlusion_axis_weight = float(
            os.environ.get("BEHAVEAGENT_POSE_EVENT_OCCLUSION_AXIS_WEIGHT", "0.35")
        )
        self.lost_track_reacquire_enabled = _pose_flag("BEHAVEAGENT_POSE_LOST_REACQUIRE", default=True)
        self.lost_track_reacquire_min_gap = int(
            os.environ.get("BEHAVEAGENT_POSE_LOST_REACQUIRE_MIN_GAP", "3")
        )
        self.lost_track_reacquire_max_gap = int(
            os.environ.get(
                "BEHAVEAGENT_POSE_LOST_REACQUIRE_MAX_GAP", str(self.event_occlusion_reacquire_max_gap)
            )
        )
        self.lost_track_reacquire_gate_cap_px = float(
            os.environ.get(
                "BEHAVEAGENT_POSE_LOST_REACQUIRE_GATE_CAP_PX", str(self.event_occlusion_reacquire_gate_cap_px)
            )
        )
        self.lost_track_reacquire_margin_px = float(
            os.environ.get("BEHAVEAGENT_POSE_LOST_REACQUIRE_MARGIN_PX", "8.0")
        )
        self.lost_track_reacquire_step_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_LOST_REACQUIRE_STEP_FRAC", "0.50")
        )
        self.lost_track_reacquire_gap_cap = int(
            os.environ.get("BEHAVEAGENT_POSE_LOST_REACQUIRE_GAP_CAP", "12")
        )

    def _configure_refinement(self) -> None:
        self.refinement_anchor_sample_weight = float(
            os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_SAMPLE_WEIGHT", "1.0")
        )
        self.inference_anchor_resets_enabled = _pose_flag(
            "BEHAVEAGENT_POSE_INFER_ANCHOR_RESETS", default=False
        )
        self.identity_debug_event_limit = int(
            os.environ.get("BEHAVEAGENT_POSE_IDENTITY_DEBUG_EVENT_LIMIT", "200")
        )
        self.keypoint_motion_gate_multiplier = float(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MOTION_GATE_MULTIPLIER", "2.0")
        )
        self.keypoint_motion_gate_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MOTION_GATE_FLOOR_PX", "35.0")
        )
        self.keypoint_motion_gate_cap_px = float(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MOTION_GATE_CAP_PX", "120.0")
        )
        self.keypoint_motion_gate_gap_cap = int(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MOTION_GATE_GAP_CAP", "3")
        )
        self.keypoint_motion_gate_reset_gap = int(
            os.environ.get("BEHAVEAGENT_POSE_KEYPOINT_MOTION_GATE_RESET_GAP", "30")
        )
        self.anchor_proximity_window = int(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_PROXIMITY_WINDOW", "5"))
        self.anchor_proximity_multiplier = float(
            os.environ.get("BEHAVEAGENT_POSE_ANCHOR_PROXIMITY_MULTIPLIER", "2.0")
        )
        self.anchor_proximity_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_ANCHOR_PROXIMITY_FLOOR_PX", "35.0")
        )
        self.anchor_proximity_cap_px = float(
            os.environ.get("BEHAVEAGENT_POSE_ANCHOR_PROXIMITY_CAP_PX", "100.0")
        )
        self.unordered_candidate_peaks_per_channel = int(
            os.environ.get("BEHAVEAGENT_POSE_UNORDERED_CANDIDATES_PER_CHANNEL", "2")
        )
        self.unordered_candidate_nms_px = float(
            os.environ.get("BEHAVEAGENT_POSE_UNORDERED_CANDIDATE_NMS_PX", "8.0")
        )
        self.unordered_conservative_assignment = _pose_flag(
            "BEHAVEAGENT_POSE_UNORDERED_CONSERVATIVE_ASSIGNMENT", default=True
        )
        self.unordered_duplicate_distance_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_UNORDERED_DUPLICATE_DISTANCE_FRAC", "0.45")
        )
        self.unordered_duplicate_p05_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_UNORDERED_DUPLICATE_P05_FRAC", "0.85")
        )
        self.unordered_duplicate_distance_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_UNORDERED_DUPLICATE_DISTANCE_FLOOR_PX", "0.0")
        )
        self.object_local_side_enabled = _pose_flag("BEHAVEAGENT_POSE_OBJECT_LOCAL_SIDE", default=True)
        self.object_local_side_weight = float(
            os.environ.get("BEHAVEAGENT_POSE_OBJECT_LOCAL_SIDE_WEIGHT", "0.35")
        )
        self.object_local_side_min_axis_px = float(
            os.environ.get("BEHAVEAGENT_POSE_OBJECT_LOCAL_SIDE_MIN_AXIS_PX", "0.0")
        )
        self.object_local_side_min_samples = int(
            os.environ.get("BEHAVEAGENT_POSE_OBJECT_LOCAL_SIDE_MIN_SAMPLES", "4")
        )
        self.anchor_pairwise_loss_weight = float(
            os.environ.get("BEHAVEAGENT_POSE_ANCHOR_PAIRWISE_LOSS_WEIGHT", "0.04")
        )
        self.anchor_bone_loss_weight = float(
            os.environ.get("BEHAVEAGENT_POSE_ANCHOR_BONE_LOSS_WEIGHT", "0.10")
        )
        self.refinement_enabled = _pose_flag("BEHAVEAGENT_POSE_REFINEMENT", default=True)
        self.refinement_temporal_max_gap = int(
            os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_TEMPORAL_MAX_GAP", "12")
        )
        self.refinement_geometry_max_gap = int(
            os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_GEOMETRY_MAX_GAP", "18")
        )
        self.refinement_geometry_min_context = int(
            os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_GEOMETRY_MIN_CONTEXT", "2")
        )
        self.refinement_geometry_max_residual_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_GEOMETRY_MAX_RESIDUAL_FRAC", "0.10")
        )
        self.refinement_geometry_max_residual_floor_px = float(
            os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_GEOMETRY_MAX_RESIDUAL_FLOOR_PX", "8.0")
        )
        self.refinement_confidence = float(os.environ.get("BEHAVEAGENT_POSE_REFINEMENT_CONFIDENCE", "0.051"))

    def _configure_crop_retries(self) -> None:
        # Expanded retry crops can shift the cue onto a nearby animal.
        # Keep the primary fixed crop unless retry is explicitly enabled.
        self.retry_bad_pose_crop_enabled = _pose_flag("BEHAVEAGENT_POSE_RETRY_BAD_CROP", default=False)
        # Missing points can be retried independently of low-confidence and edge cases.
        self.retry_pose_crop_on_missing = _pose_flag("BEHAVEAGENT_POSE_RETRY_ON_MISSING", default=True)
        self.retry_bad_pose_crop_expand = float(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_EXPAND", "1.35")
        )
        self.retry_bad_pose_crop_edge_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_EDGE_FRAC", "0.10")
        )
        self.retry_bad_pose_crop_shift_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_SHIFT_FRAC", "0.12")
        )
        self.retry_bad_pose_crop_min_score_gain = float(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_MIN_SCORE_GAIN", "0.10")
        )
        self.retry_bad_pose_crop_probe_attempts = int(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_PROBE_ATTEMPTS", "128")
        )
        self.retry_bad_pose_crop_min_accept_rate = float(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_MIN_ACCEPT_RATE", "0.01")
        )
        self.retry_bad_pose_crop_backoff_every = int(
            os.environ.get("BEHAVEAGENT_POSE_RETRY_BAD_CROP_BACKOFF_EVERY", "150")
        )

    def _initialize_tracker_state(self) -> None:
        self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        self._model = None
        self._pose_model = None
        self._default_crop_side = 96.0
        self._crop_side_stats: dict = {}
        self._timing_diag: dict = {}
        self._pose_crop_predict_count = 0
        self._pose_crop_heatmap_cpu_count = 0
        self._pose_crop_candidate_count = 0
        self._active_track_max_step_px = self.track_max_step_px
        self._active_nms_min_distance_raw_px: float | None = None
        self._active_num_keypoints = 0
        self._keypoint_anchor_supported = np.ones(0, dtype=bool)
        self._keypoint_anchor_support_diag: dict = {}
        self.single_keypoint_uses_detector_center = os.environ.get(
            "BEHAVEAGENT_POSE_SINGLE_KEYPOINT_USE_DETECTOR_CENTER",
            os.environ.get("BEHAVEAGENT_POSE_SINGLE_KEYPOINT_USE_CENTER", "0"),
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.multi_object_single_keypoint_crop_pose = _pose_flag(
            "BEHAVEAGENT_POSE_MULTI_OBJECT_SINGLE_KEYPOINT_CROP_POSE", default=True
        )
        self._single_keypoint_detector_center_active = bool(self.single_keypoint_uses_detector_center)
        self._object_box_supervision_diag: dict = {}
        self.keypoint_order_fixed = _pose_flag("BEHAVEAGENT_POSE_KEYPOINT_ORDER_FIXED", default=True)
        self._motion_gate_diag: dict = {}
        self._nms_diag: dict = {}
        self._stream_anchor_reset_count = 0
        self._multiobject_tracking_diag: dict = {}
        self._identity_recovery_events: list[dict] = []
        self._occlusion_memory_events: list[dict] = []
        self._center_keypoint_local_indices: list[int | None] = []
        self._keypoint_motion_reject_count = 0
        self._keypoint_peak_reject_count = 0
        self._pose_crop_retry_count = 0
        self._pose_crop_retry_accept_count = 0
        self._pose_crop_retry_candidate_count = 0
        self._pose_crop_retry_skipped_count = 0
        self._shared_landmark_calibration: _SharedLandmarkCalibration | None = None
        self._unordered_keypoint_groups: list[list[int]] = []
        self._unordered_keypoint_group_diag: dict = {}
        self._unordered_group_spacing: dict[tuple[int, ...], dict] = {}
        self._unordered_group_spacing_diag: dict = {}
        self._object_local_axis_by_group: dict[tuple[int, ...], dict] = {}
        self._object_local_axis_diag: dict = {}
        self._duplicate_keypoint_guard_thresholds: dict[tuple[int, int], float] = {}
        self._duplicate_keypoint_guard_diag: dict = {}
        self._unordered_candidate_assignment_count = 0

    def _configure_diagnostics(self) -> None:
        self.debug_enabled = _pose_flag("BEHAVEAGENT_POSE_DEBUG", default=False)
        self.debug_crops_enabled = _pose_flag("BEHAVEAGENT_POSE_DEBUG_CROPS", default=False)
        self.debug_detector_heatmaps_enabled = _pose_flag(
            "BEHAVEAGENT_POSE_DEBUG_DETECTOR_HEATMAPS", default=False
        )
        self.debug_detector_show_proposal_boxes = _pose_flag(
            "BEHAVEAGENT_POSE_DEBUG_SHOW_PROPOSAL_BOXES", default=False
        )
        self.debug_crop_limit = int(os.environ.get("BEHAVEAGENT_POSE_DEBUG_CROP_LIMIT", "120"))
        self.debug_crop_every = int(os.environ.get("BEHAVEAGENT_POSE_DEBUG_CROP_EVERY", "0"))
        self.debug_detector_heatmap_limit = int(
            os.environ.get("BEHAVEAGENT_POSE_DEBUG_DETECTOR_HEATMAP_LIMIT", "120")
        )
        self.debug_detector_heatmap_every = int(
            os.environ.get("BEHAVEAGENT_POSE_DEBUG_DETECTOR_HEATMAP_EVERY", "0")
        )
        self.debug_low_quality_limit = int(os.environ.get("BEHAVEAGENT_POSE_DEBUG_LOW_QUALITY_LIMIT", "80"))
        self.debug_ambiguous_peak_ratio = float(
            os.environ.get("BEHAVEAGENT_POSE_DEBUG_AMBIGUOUS_PEAK_RATIO", "0.75")
        )
        self.debug_unordered_assignment_enabled = _pose_flag(
            "BEHAVEAGENT_POSE_DEBUG_UNORDERED_ASSIGNMENT", default=True
        )
        self.debug_unordered_assignment_event_limit = int(
            os.environ.get("BEHAVEAGENT_POSE_DEBUG_UNORDERED_ASSIGNMENT_LIMIT", "500")
        )
        self.debug_unordered_assignment_margin_px = float(
            os.environ.get("BEHAVEAGENT_POSE_DEBUG_UNORDERED_ASSIGNMENT_MARGIN_PX", "8.0")
        )
        self._debug_crop_dir: str | None = None
        self._debug_crop_counts: dict[str, int] = {}
        self._debug_crop_frames: set[int] = set()
        self._debug_detector_heatmap_dir: str | None = None
        self._debug_detector_heatmap_count = 0
        self._debug_detector_heatmap_frames: set[int] = set()
        self._unordered_assignment_events: list[dict] = []
        self._unordered_assignment_stats: dict = {}

    def _configure_crop_geometry(self) -> None:
        self.crop_side_clamp_margin = float(os.environ.get("BEHAVEAGENT_POSE_CROP_SIDE_CLAMP_MARGIN", "0.10"))
        self.crop_pad_frac = float(os.environ.get("BEHAVEAGENT_POSE_CROP_PAD_FRAC", "0.40"))
        self.object_side_multiplier = float(os.environ.get("BEHAVEAGENT_POSE_OBJECT_SIDE_MULTIPLIER", "1.75"))
        self.infer_crop_side_multiplier = float(
            os.environ.get("BEHAVEAGENT_POSE_INFER_CROP_SIDE_MULTIPLIER", str(self.object_side_multiplier))
        )
        self.infer_crop_match_train_scale = _pose_flag(
            "BEHAVEAGENT_POSE_INFER_CROP_MATCH_TRAIN_SCALE", default=True
        )
        self.infer_crop_match_percentile = float(
            os.environ.get("BEHAVEAGENT_POSE_INFER_CROP_MATCH_PERCENTILE", "50")
        )
        self.infer_crop_match_margin = float(
            os.environ.get("BEHAVEAGENT_POSE_INFER_CROP_MATCH_MARGIN", "0.08")
        )
        self.infer_crop_motion_expand = float(
            os.environ.get("BEHAVEAGENT_POSE_INFER_CROP_MOTION_EXPAND", "1.5")
        )
        self.pose_crop_center_offset_enabled = _pose_flag("BEHAVEAGENT_POSE_CROP_CENTER_OFFSET", default=True)
        self.pose_crop_center_offset_max_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_CROP_CENTER_OFFSET_MAX_FRAC", "0.30")
        )
        self.pose_crop_center_offset_max_mad_frac = float(
            os.environ.get("BEHAVEAGENT_POSE_CROP_CENTER_OFFSET_MAX_MAD_FRAC", "0.45")
        )
        self.pose_crop_center_offset_min_samples = int(
            os.environ.get("BEHAVEAGENT_POSE_CROP_CENTER_OFFSET_MIN_SAMPLES", "3")
        )
        self._pose_crop_center_offset = np.zeros(2, dtype=np.float32)
        self._pose_crop_center_offset_diag: dict = {
            "enabled": bool(self.pose_crop_center_offset_enabled),
            "active": False,
            "samples": 0,
            "offset_xy": [0.0, 0.0],
        }

    def _log(self, message: str):
        tracking_diagnostic(f"[BehaveAgentPoseTracker] {message}")

    def _emit_ui_progress(self, stage: str, **payload):
        emit_tracking_progress(stage, payload)

    @staticmethod
    def _training_iteration_entry(
        *,
        phase: str,
        epoch: int,
        epochs: int,
        batch: int,
        batches_per_epoch: int,
        iteration: int,
        iterations: int,
        loss: float,
        lr: float,
        elapsed_sec: float,
    ) -> dict:
        return {
            "phase": str(phase),
            "epoch": int(epoch),
            "epochs": int(epochs),
            "batch": int(batch),
            "batches_per_epoch": int(batches_per_epoch),
            "iteration": int(iteration),
            "iterations": int(iterations),
            "loss": float(loss),
            "lr": float(lr),
            "elapsed_sec": float(elapsed_sec),
        }

    def _should_emit_training_iteration_progress(
        self,
        phase: str,
        iteration: int,
        iterations: int,
        *,
        now: float | None = None,
        force: bool = False,
    ) -> bool:
        phase_key = str(phase)
        iteration = int(iteration)
        iterations = int(iterations)
        now = float(time.time() if now is None else now)
        if force or iteration <= 1 or (iterations > 0 and iteration >= iterations):
            self._training_progress_last_emit_time[phase_key] = now
            return True
        interval = max(0.0, float(getattr(self, "training_iteration_progress_interval_sec", 0.25)))
        last = self._training_progress_last_emit_time.get(phase_key)
        if last is None or interval <= 0.0 or now - float(last) >= interval:
            self._training_progress_last_emit_time[phase_key] = now
            return True
        return False

    def _emit_training_iteration_progress(
        self,
        *,
        phase: str,
        entry: dict,
        best_loss: float | None = None,
        epoch_loss: float | None = None,
        early_stopped: bool = False,
        force: bool = False,
        now: float | None = None,
    ) -> bool:
        iteration = int(entry.get("iteration") or 0)
        iterations = int(entry.get("iterations") or 0)
        if not self._should_emit_training_iteration_progress(
            phase,
            iteration,
            iterations,
            now=now,
            force=force,
        ):
            return False
        payload = {
            "training_phase": str(phase),
            "current": iteration,
            "total": iterations,
            "epoch": int(entry.get("epoch") or 0),
            "epochs": int(entry.get("epochs") or 0),
            "batch": int(entry.get("batch") or 0),
            "batches_per_epoch": int(entry.get("batches_per_epoch") or 0),
            "iteration": iteration,
            "iterations": iterations,
            "loss": float(entry.get("loss")),
            "lr": float(entry.get("lr", 0.0)),
            "iteration_progress": True,
            "progress_units": "iteration",
            "skippable": False,
        }
        if best_loss is not None:
            payload["best_loss"] = float(best_loss)
        if epoch_loss is not None:
            payload["epoch_loss"] = float(epoch_loss)
        if early_stopped:
            payload["early_stopped"] = True
        self._emit_ui_progress("training", **payload)
        return True

    def _load_anchor_object_masks(self, masks_path: str | None, n_groups: int) -> dict | None:
        """Load the sparse per-instance segmentation masks saved at anchor time
        into a {(frame_idx, instance_idx): full-frame mask} lookup, used to
        composite a clean distractor animal during crop-pose training. Returns
        None if no usable sidecar is available."""
        if not masks_path or not os.path.isfile(str(masks_path)) or int(n_groups) <= 0:
            return None
        try:
            from core.mask_store import load_sparse_mask_sidecar

            data = load_sparse_mask_sidecar(str(masks_path))
            frame_indices = np.asarray(data["frame_indices"], dtype=np.int64)
            masks = np.asarray(data["masks"])
            valid = np.asarray(data["valid"]).astype(bool)
            if masks.ndim != 4:
                return None
            lookup: dict = {}
            for local_idx, frame_idx_raw in enumerate(frame_indices):
                if local_idx >= masks.shape[0]:
                    break
                frame_idx = int(frame_idx_raw)
                for obj_idx in range(min(int(masks.shape[1]), int(n_groups))):
                    if (
                        local_idx < valid.shape[0]
                        and obj_idx < valid.shape[1]
                        and not bool(valid[local_idx, obj_idx])
                    ):
                        continue
                    m = np.asarray(masks[local_idx, obj_idx])
                    if m.any():
                        lookup[(frame_idx, obj_idx)] = m.astype(np.uint8)
            return lookup or None
        except Exception as exc:
            self._log(f"anchor object masks skipped: {exc}")
            return None

    def _coerce_object_boxes_for_groups(
        self,
        object_boxes_array: np.ndarray | None,
        *,
        total_frames: int,
        n_groups: int,
        emit_log: bool = True,
    ) -> tuple[np.ndarray | None, dict]:
        if object_boxes_array is None:
            return None, {"enabled": False}
        try:
            candidate_boxes = np.asarray(object_boxes_array, dtype=np.float32)
            if candidate_boxes.ndim == 2 and candidate_boxes.shape[1] == 4 and int(n_groups) == 1:
                candidate_boxes = candidate_boxes[:, None, :]
            if (
                candidate_boxes.ndim == 3
                and candidate_boxes.shape[0] == int(total_frames)
                and candidate_boxes.shape[1] == int(n_groups)
                and candidate_boxes.shape[2] == 4
            ):
                x1 = np.minimum(candidate_boxes[..., 0], candidate_boxes[..., 2])
                y1 = np.minimum(candidate_boxes[..., 1], candidate_boxes[..., 3])
                x2 = np.maximum(candidate_boxes[..., 0], candidate_boxes[..., 2])
                y2 = np.maximum(candidate_boxes[..., 1], candidate_boxes[..., 3])
                cleaned = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
                valid_boxes = (
                    np.isfinite(cleaned).all(axis=-1)
                    & ((cleaned[..., 2] - cleaned[..., 0]) > 1.0)
                    & ((cleaned[..., 3] - cleaned[..., 1]) > 1.0)
                )
                cleaned[~valid_boxes] = np.nan
                diag = {
                    "enabled": True,
                    "source": "sparse_segmentation_masks",
                    "frames": int(total_frames),
                    "tracks": int(n_groups),
                    "valid_boxes": int(valid_boxes.sum()),
                    "valid_anchor_frames": int(np.any(valid_boxes, axis=1).sum()),
                }
                if emit_log:
                    self._log(
                        "object box metadata: "
                        f"{int(valid_boxes.sum())} box(es) across "
                        f"{int(np.any(valid_boxes, axis=1).sum())} anchor frame(s)"
                    )
                return cleaned, diag
            diag = {
                "enabled": False,
                "reason": "shape_mismatch",
                "received_shape": list(candidate_boxes.shape),
                "expected_shape": [int(total_frames), int(n_groups), 4],
            }
            if emit_log:
                self._log(
                    "object box metadata skipped: "
                    f"received shape {tuple(candidate_boxes.shape)}, expected "
                    f"({int(total_frames)}, {int(n_groups)}, 4)"
                )
            return None, diag
        except Exception as exc:
            diag = {
                "enabled": False,
                "reason": "load_failed",
                "error": str(exc),
            }
            if emit_log:
                self._log(f"object box metadata skipped: {exc}")
            return None, diag

    def _shared_training_observations(
        self,
        training_sets: list[dict],
        *,
        label_order: list[str],
        groups: list[list[int]],
        num_keypoints: int,
        source_label: str = "shared training set",
    ) -> tuple[dict[int, np.ndarray], dict[int, list], list[int]]:
        frames_by_idx: dict[int, np.ndarray] = {}
        observations_by_frame: dict[int, list] = {}
        hard_global_indices: list[int] = []
        next_idx = 0
        canonical_labels = [str(v) for v in label_order]
        canonical_index = {label: idx for idx, label in enumerate(canonical_labels)}
        canonical_group_by_label: dict[int, int] = {}
        for group_idx, group in enumerate(groups):
            for label_idx in group:
                canonical_group_by_label[int(label_idx)] = int(group_idx)

        for payload in training_sets or []:
            try:
                video_path = str(payload["video_path"])
                anchors = np.asarray(payload["anchor_coords_array"], dtype=np.float32)
            except Exception:
                continue
            if anchors.ndim != 2:
                self._log(f"{source_label} skipped: bad anchor shape {tuple(anchors.shape)}")
                continue
            payload_labels = [str(v) for v in (payload.get("label_order") or [])]
            aligned_anchors = anchors
            total_frames = int(anchors.shape[0])
            aligned_boxes = None
            reordered = (
                payload_labels != canonical_labels
                and len(payload_labels) == len(canonical_labels)
                and set(payload_labels) == set(canonical_labels)
            )
            if reordered or anchors.shape[1] != len(label_order) * 2:
                if not payload_labels or anchors.shape[1] != len(payload_labels) * 2:
                    self._log(
                        f"{source_label} skipped: "
                        f"bad anchor shape {tuple(anchors.shape)} for payload labels={len(payload_labels)}"
                    )
                    continue
                aligned_anchors = np.full(
                    (total_frames, len(label_order) * 2),
                    np.nan,
                    dtype=np.float32,
                )
                copied_cols = 0
                for local_idx, label in enumerate(payload_labels):
                    canonical_idx = canonical_index.get(label)
                    if canonical_idx is None:
                        continue
                    aligned_anchors[:, canonical_idx * 2 : canonical_idx * 2 + 2] = anchors[
                        :, local_idx * 2 : local_idx * 2 + 2
                    ]
                    copied_cols += 1
                if copied_cols <= 0:
                    self._log(
                        f"{source_label} skipped: no payload labels matched the canonical shared layout"
                    )
                    continue
                try:
                    payload_groups = _infer_instance_groups(
                        payload_labels,
                        int(payload.get("n_instances", 1) or 1),
                        int(payload.get("instance_size", 1) or 1),
                    )
                except Exception:
                    payload_groups = []
                local_boxes, _ = self._coerce_object_boxes_for_groups(
                    payload.get("object_boxes_array"),
                    total_frames=total_frames,
                    n_groups=len(payload_groups),
                    emit_log=False,
                )
                if local_boxes is not None and payload_groups:
                    aligned_boxes = np.full(
                        (total_frames, len(groups), 4),
                        np.nan,
                        dtype=np.float32,
                    )
                    for local_group_idx, local_group in enumerate(payload_groups):
                        canonical_group_idx = None
                        for local_label_idx in local_group:
                            if local_label_idx >= len(payload_labels):
                                continue
                            canonical_label_idx = canonical_index.get(payload_labels[local_label_idx])
                            if canonical_label_idx is None:
                                continue
                            canonical_group_idx = canonical_group_by_label.get(int(canonical_label_idx))
                            if canonical_group_idx is not None:
                                break
                        if canonical_group_idx is None or local_group_idx >= local_boxes.shape[1]:
                            continue
                        aligned_boxes[:, int(canonical_group_idx), :] = local_boxes[:, local_group_idx, :]
                self._log(
                    f"{source_label}: "
                    f"{os.path.basename(video_path)} mapped {copied_cols}/{len(payload_labels)} "
                    "label(s) into the canonical shared layout"
                )
            with video_capture(video_path) as cap:
                frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if frame_w <= 0 or frame_h <= 0:
                self._log(f"{source_label} skipped: could not read video dimensions for {video_path}")
                continue
            coords_local = aligned_anchors.reshape(total_frames, len(label_order), 2).astype(np.float32)
            if aligned_boxes is None:
                boxes, _ = self._coerce_object_boxes_for_groups(
                    payload.get("object_boxes_array"),
                    total_frames=total_frames,
                    n_groups=len(groups),
                    emit_log=False,
                )
            else:
                boxes = aligned_boxes
            obs_local = _anchor_observations(
                coords_local,
                groups,
                self._center_keypoint_local_indices,
                object_boxes=boxes,
            )
            if not obs_local:
                continue
            frame_indices = sorted(obs_local.keys())
            decoded = self._decode_specific_frames(video_path, frame_indices)
            hard_local = {
                int(v)
                for v in payload.get("hard_frame_indices", [])
                if isinstance(v, (int, np.integer)) or str(v).strip().lstrip("-").isdigit()
            }
            added = 0
            for frame_idx in frame_indices:
                frame_rgb = decoded.get(int(frame_idx))
                if frame_rgb is None:
                    continue
                global_idx = next_idx
                next_idx += 1
                frames_by_idx[global_idx] = frame_rgb
                observations_by_frame[global_idx] = obs_local[int(frame_idx)]
                if int(frame_idx) in hard_local:
                    hard_global_indices.append(global_idx)
                added += 1
            self._log(f"{source_label}: {os.path.basename(video_path)} contributed {added} anchor frame(s)")
        return frames_by_idx, observations_by_frame, hard_global_indices

    @staticmethod
    def _coords_from_training_observations(
        observations_by_frame: dict[int, list],
        groups: list[list[int]],
        total_labels: int,
    ) -> np.ndarray:
        frame_keys = sorted(int(key) for key in (observations_by_frame or {}).keys())
        coords = np.full((len(frame_keys), int(total_labels), 2), np.nan, dtype=np.float32)
        for out_idx, frame_idx in enumerate(frame_keys):
            for group_idx, observation in enumerate(observations_by_frame.get(frame_idx, []) or []):
                if group_idx >= len(groups):
                    continue
                points = np.asarray(
                    getattr(observation, "keypoints", getattr(observation, "points", [])),
                    dtype=np.float32,
                )
                if points.ndim != 2 or points.shape[1] != 2:
                    continue
                group = groups[group_idx]
                for local_idx, label_idx in enumerate(group):
                    if local_idx >= points.shape[0] or int(label_idx) >= int(total_labels):
                        continue
                    coords[out_idx, int(label_idx), :] = points[local_idx]
        return coords

    def _fit_landmark_calibration(
        self,
        coords: np.ndarray,
        groups: list[list[int]],
        labels: list[str],
        frame_shape: tuple[int, int],
        *,
        pooled: np.ndarray | None = None,
        reuse: bool = False,
    ) -> tuple[dict, dict, dict, dict]:
        """Keep shared layout priors independent of the order of the videos.

        Positions are in source pixels. A new camera size or a different
        channel layout must not inherit pixel distances from another video.
        Motion gates, confidence and image coordinates remain video-specific.
        """
        if not reuse:
            self._shared_landmark_calibration = None
        if pooled is not None:
            self._shared_landmark_calibration = _SharedLandmarkCalibration(
                tuple(labels), tuple(map(tuple, groups)), frame_shape, pooled
            )
        shared = getattr(self, "_shared_landmark_calibration", None)
        use_shared = shared is not None and shared.matches(labels, groups, frame_shape)
        points = shared.points if use_shared else coords
        source = "shared_training" if use_shared else "anchor_coords"
        diagnostics = (
            self._fit_unordered_keypoint_groups(points, groups, labels),
            self._fit_unordered_group_spacing(points, groups),
            self._fit_object_local_axes(points, groups),
            self._fit_duplicate_keypoint_guard(points, groups),
        )
        for item in diagnostics:
            item["calibration_source"] = source
        return diagnostics

    def _reset_inference_state(self) -> None:
        """Clear per-video counters and estimates while retaining the trained model."""
        self._keypoint_motion_reject_count = 0
        self._keypoint_peak_reject_count = 0
        self._unordered_candidate_assignment_count = 0
        self._pose_crop_retry_count = 0
        self._pose_crop_retry_accept_count = 0
        self._pose_crop_retry_candidate_count = 0
        self._pose_crop_retry_skipped_count = 0
        self._pose_crop_predict_count = 0
        self._pose_crop_heatmap_cpu_count = 0
        self._pose_crop_candidate_count = 0
        self._timing_diag = {}
        self._multiobject_tracking_diag = {}
        self._identity_recovery_events = []
        self._occlusion_memory_events = []
        self._reset_unordered_assignment_debug()
        self._unordered_group_spacing = {}
        self._unordered_group_spacing_diag = {}
        self._object_local_axis_by_group = {}
        self._object_local_axis_diag = {}
        self._duplicate_keypoint_guard_thresholds = {}
        self._duplicate_keypoint_guard_diag = {}
        self._infer_crop_scale_match_count = 0
        self._infer_crop_scale_match_raw_sum = 0.0
        self._infer_crop_scale_match_out_sum = 0.0
        self._stream_inference_stride = 1
        self._stream_offline_fast_diag = {}
        self._stream_predicted_frame_indices = []

    def _finish_linked_tracks(
        self,
        points: np.ndarray,
        confidence: np.ndarray,
        groups: list[list[int]],
        labels: list[str],
        *,
        anchors: np.ndarray | None = None,
        reset_anchors: bool = False,
        output_channels: list[int] | None = None,
        debug_arrays: dict[str, np.ndarray] | None = None,
    ) -> _RefinedTracks:
        """Smooth and refine tracks in model order before projecting to output labels."""

        def snapshot(stage: str) -> None:
            if debug_arrays is not None:
                debug_arrays[f"{stage}_coords"] = points.astype(np.float32, copy=True)
                debug_arrays[f"{stage}_confidence"] = confidence.astype(np.float32, copy=True)

        def apply_anchors(*, record_overwrite: bool = False) -> dict:
            if reset_anchors:
                self._overwrite_aligned_anchors(points, confidence, anchors, groups)
            if record_overwrite:
                snapshot("anchor_overwritten")
            if reset_anchors:
                return self._apply_anchor_proximity_guard(points, confidence, anchors)
            return {"enabled": False, "reason": "inference_anchor_resets_disabled", "rejected_points": 0}

        points, confidence, collisions = self._reject_fixed_collisions(points, confidence, groups)
        points, confidence, pre_smooth = self._canonicalize_unordered_slots(points, confidence, groups)
        snapshot("linked")
        started = time.time()
        before = apply_anchors(record_overwrite=True)
        snapshot("anchor_guarded")
        points, smoothing = _smooth_tracks(points, confidence, self.smooth_window)
        snapshot("smoothed")
        after = apply_anchors()
        snapshot("pre_refinement")
        reference = anchors if anchors is not None else np.full_like(points, np.nan, dtype=np.float32)
        points, confidence, flags, refinement = self._refine_pose_tracks(
            points,
            confidence,
            reference,
            groups,
            labels,
        )
        refinement["fixed_landmark_collisions"] = collisions
        if anchors is not None:
            self._timing_diag["postprocess_refinement_sec"] = float(time.time() - started)
        points, confidence, post_refine = self._canonicalize_unordered_slots(
            points, confidence, groups, flags=flags
        )
        if reset_anchors:
            self._overwrite_aligned_anchors(points, confidence, anchors, groups)
            flags[confidence == 1] = 0
        duplicate_guard = self._apply_duplicate_track_guard(points, confidence, groups)
        snapshot("refined")
        missing = ~np.isfinite(points).all(axis=-1) | ~np.isfinite(confidence)
        missing |= (confidence < self.keypoint_min_confidence) | (confidence <= 0)
        flags[missing] = 0
        if refinement.get("enabled"):
            self._report_pose_repairs(refinement, flags, labels)
        if debug_arrays is not None:
            debug_arrays["refinement_flags"] = flags.astype(np.uint8, copy=True)
        # Preserve low-confidence repairs in the export, but never count them
        # as direct observations when reporting confidence or coverage.
        interpolated = missing | (flags != 0)
        points[missing] = np.nan
        confidence[~np.isfinite(confidence)] = 0
        if output_channels:
            points = points[:, output_channels, :]
            confidence = confidence[:, output_channels]
            interpolated = interpolated[:, output_channels]
        snapshot("final")
        return _RefinedTracks(
            coordinates=points,
            confidence=confidence,
            interpolated_mask=interpolated,
            duplicate_guard=duplicate_guard,
            unordered_slots={"pre_smoothing": pre_smooth, "post_refinement": post_refine},
            anchor_guard={
                "before_smoothing": before,
                "after_smoothing": after,
                "rejected_points": int(before.get("rejected_points", 0))
                + int(after.get("rejected_points", 0)),
            },
            smoothing=smoothing,
            refinement=refinement,
            elapsed=float(time.time() - started),
        )

    def track_from_model_card(
        self,
        video_path: str,
        model_card: dict,
        label_order: list[str],
        output_dir: str,
        artifact_prefix: str,
        fps: float = 30.0,
    ) -> DenseTrackingResult:
        """Run detector/linker inference from a saved model-library bundle."""
        total_labels = len(label_order)
        empty = np.zeros((0, total_labels * 2), dtype=np.float32)
        if torch is None or nn is None:
            return DenseTrackingResult(
                False, empty, {"message": "Torch unavailable for BehaveAgent pose backend."}, None
            )
        if not label_order:
            return DenseTrackingResult(
                False, empty, {"message": "No labels were provided for saved-model inference."}, None
            )
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return DenseTrackingResult(
                    False, empty, {"message": f"Could not open video: {video_path}"}, None
                )
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if total_frames <= 0 or src_w <= 0 or src_h <= 0:
            return DenseTrackingResult(False, empty, {"message": "Could not read video dimensions."}, None)
        os.makedirs(output_dir, exist_ok=True)

        self._reset_inference_state()
        self._object_box_supervision_diag = {"enabled": False, "reason": "model_library_inference"}

        runtime_layout, layout_error = self._model_card_runtime_layout(model_card, label_order)
        if layout_error:
            return DenseTrackingResult(False, empty, layout_error, None)
        landmark_warning = saved_landmark_warning(model_card)
        if landmark_warning:
            logging.getLogger(__name__).warning("%s", landmark_warning)

        timing_total_start = time.time()
        coord_chunks: list[np.ndarray] = []
        conf_chunks: list[np.ndarray] = []
        mask_chunks: list[np.ndarray] = []
        group_diagnostics: list[dict] = []
        group_label_orders: list[list[str]] = []
        try:
            for layout_item in runtime_layout:
                group_idx = int(layout_item["group_index"])
                group_card = layout_item["group_card"]
                group_labels = list(layout_item["group_labels"])
                groups = list(layout_item["groups"])
                keypoints_per_object = int(layout_item["keypoints_per_object"])
                saved_group_labels = list(layout_item["saved_group_labels"])
                ok, load_diag = self._load_model_library_group(
                    group_card=group_card,
                    label_order=self._model_channel_labels(layout_item),
                    groups=groups,
                    output_dir=output_dir,
                    artifact_prefix=f"{artifact_prefix}_modelreuse_group{group_idx + 1}",
                )
                if not ok:
                    return DenseTrackingResult(False, empty, load_diag, None)

                max_objects = len(groups)
                self._multiobject_tracking_diag = {
                    **self._candidate_diagnostics(max_objects),
                    "lost_track_reacquire_enabled": bool(self.lost_track_reacquire_enabled),
                    "inference_anchor_resets_enabled": False,
                    "model_library_reuse": True,
                    "single_keypoint_detector_center_active": bool(
                        self._single_keypoint_detector_center_active
                    ),
                    "link_real_detections_only": bool(self.link_real_detections_only),
                    "detector_candidate_cap_to_max": bool(self.detector_candidate_cap_to_max),
                }
                self._emit_ui_progress(
                    "training",
                    video=os.path.basename(video_path),
                    total_frames=int(total_frames),
                    reuse_model=True,
                    skippable=False,
                )
                self._log(
                    "Loading saved BehaveAgent model: "
                    f"model_id={model_card.get('id')} group={group_idx + 1}/{len(runtime_layout)} "
                    f"frames={total_frames}, tracks={max_objects}, keypoints_per_object={keypoints_per_object}, "
                    f"detector_backbone={self.detector_backbone_name}, crop_backbone={self.crop_backbone_name}"
                )
                self._emit_ui_progress(
                    "inference",
                    video=os.path.basename(video_path),
                    current=0,
                    total=int(total_frames),
                    skippable=True,
                )
                timing_stream_start = time.time()
                try:
                    detections_by_frame = self._stream_detections(
                        video_path,
                        total_frames,
                        max_objects=max_objects,
                        anchor_coords=None,
                        groups=None,
                        object_boxes=None,
                    )
                except VideoInferenceSkipped as exc:
                    self._emit_ui_progress(
                        "skipped",
                        video=os.path.basename(video_path),
                        current=int(total_frames),
                        total=int(total_frames),
                        skippable=False,
                    )
                    return DenseTrackingResult(
                        False,
                        empty,
                        {
                            "message": str(exc),
                            "skipped_by_user": True,
                            "video": os.path.basename(video_path),
                            "method": "behaveagent_pose_model_library",
                        },
                        None,
                    )
                stream_sec = float(time.time() - timing_stream_start)
                self._emit_ui_progress(
                    "linking",
                    video=os.path.basename(video_path),
                    current=int(total_frames),
                    total=int(total_frames),
                    skippable=False,
                )
                timing_link_start = time.time()
                saved = load_diag.get("diagnostics") or {}
                raw_groups, _ = saved_unordered_groups(saved, keypoints_per_object)
                dense_coords, confidence = self._link_detections(
                    detections_by_frame,
                    groups,
                    len(group_labels),
                    anchor_coords=None,
                    object_boxes=None,
                    raw_groups=raw_groups,
                )
                channel_permutation = layout_item.get("channel_permutation")
                # All learned geometry, including unordered pairs, uses checkpoint
                # channels. Apply the requested permutation only at output boundaries.
                linking_sec = float(time.time() - timing_link_start)
                unordered_state_restore = self._load_unordered_state_from_diagnostics(saved)
                raw_unordered_coordinates_path = None
                if getattr(self, "_unordered_keypoint_groups", []):
                    suffix = f"_group{group_idx + 1}" if len(runtime_layout) > 1 else ""
                    raw_unordered_coordinates_path = os.path.join(
                        output_dir,
                        f"{artifact_prefix}_model_library{suffix}_raw_unordered_coords.npy",
                    )
                    raw = dense_coords[:, channel_permutation, :] if channel_permutation else dense_coords
                    atomic_save_array(
                        raw_unordered_coordinates_path,
                        raw.reshape(total_frames, len(group_labels) * 2).astype(np.float32),
                    )
                tracks = self._finish_linked_tracks(
                    dense_coords,
                    confidence,
                    groups,
                    self._model_channel_labels(layout_item),
                    output_channels=channel_permutation,
                )
                dense_coords = tracks.coordinates
                confidence = tracks.confidence
                interpolated_mask = tracks.interpolated_mask
                post_sec = tracks.elapsed

                coord_chunks.append(
                    dense_coords.reshape(total_frames, len(group_labels) * 2).astype(np.float32)
                )
                conf_chunks.append(confidence.astype(np.float32))
                mask_chunks.append(interpolated_mask.astype(bool))
                group_label_orders.append(group_labels)
                group_diag = {
                    "method": "behaveagent_pose_model_library",
                    "message": "Loaded saved BehaveAgent model and ran detector/linker inference without new grounding.",
                    "reused_model": True,
                    "model_card_id": model_card.get("id"),
                    "model_card_path": model_card.get("card_path"),
                    "bundle_dir": model_card.get("bundle_dir"),
                    "group_index": int(group_idx),
                    "features": len(group_labels),
                    "frames": int(total_frames),
                    "tracks": int(max_objects),
                    "keypoints_per_object": int(keypoints_per_object),
                    "max_objects": int(max_objects),
                    "backbone_name": self.backbone_name,
                    "detector_backbone_name": self.detector_backbone_name,
                    "crop_backbone_name": self.crop_backbone_name,
                    "input_size": int(self.input_size),
                    "heatmap_size": int(self.heatmap_size),
                    "crop_size": int(self.crop_size),
                    "crop_heatmap_size": int(self.crop_heatmap_size),
                    "sigma": self._sigma_diag,
                    "crop_side_stats": dict(getattr(self, "_crop_side_stats", {})),
                    "crop_center_offset": dict(getattr(self, "_pose_crop_center_offset_diag", {})),
                    "model_path": load_diag.get("detector_model"),
                    "crop_pose_model_path": load_diag.get("crop_pose_model"),
                    **self._stream_diagnostics(),
                    "timing": {
                        "stream_inference_sec": stream_sec,
                        "linking_sec": linking_sec,
                        "postprocess_refinement_sec": post_sec,
                        "fps_stream_inference": float(total_frames) / max(stream_sec, 1e-6),
                    },
                    **self._association_diagnostics(max_objects),
                    "duplicate_track_guard": tracks.duplicate_guard,
                    "duplicate_keypoint_guard": dict(getattr(self, "_duplicate_keypoint_guard_diag", {})),
                    "raw_unordered_coordinates_path": raw_unordered_coordinates_path,
                    "unordered_keypoint_groups": dict(getattr(self, "_unordered_keypoint_group_diag", {})),
                    "unordered_group_spacing": dict(getattr(self, "_unordered_group_spacing_diag", {})),
                    "object_local_axis": dict(getattr(self, "_object_local_axis_diag", {})),
                    "unordered_state_restore": dict(unordered_state_restore or {}),
                    "unordered_slot_canonicalization": tracks.unordered_slots,
                    "pose_refinement": tracks.refinement,
                    "temporal_smoothing": tracks.smoothing,
                    "motion_gate": dict(getattr(self, "_motion_gate_diag", {})),
                    "nms_distance": dict(getattr(self, "_nms_diag", {})),
                    "min_confidence": float(self.min_confidence),
                    "center_min_confidence": float(self.center_min_confidence),
                    "keypoint_min_confidence": float(self.keypoint_min_confidence),
                    "single_keypoint_uses_detector_center": bool(self.single_keypoint_uses_detector_center),
                    "single_keypoint_detector_center_active": bool(
                        getattr(self, "_single_keypoint_detector_center_active", False)
                    ),
                    "multi_object_single_keypoint_crop_pose": bool(
                        self.multi_object_single_keypoint_crop_pose
                    ),
                    "center_keypoint_local_indices": [
                        None if idx is None else int(idx) for idx in self._center_keypoint_local_indices
                    ],
                    "output_label_order": group_labels,
                    "source_model_label_order": saved_group_labels,
                    "channel_permutation_from_saved": (
                        list(channel_permutation) if channel_permutation else None
                    ),
                    "count_flexible_reuse": bool(layout_item.get("count_flexible", False)),
                    "source_model_tracks": int(layout_item.get("saved_tracks", max_objects)),
                    **self._confidence_diagnostics(group_labels, confidence, interpolated_mask),
                    "training": {
                        "trained": False,
                        "reason": "model_library_reuse",
                        "source_model_id": model_card.get("id"),
                    },
                }
                group_diagnostics.append(group_diag)
        except ExecutionCancelled:
            raise
        except Exception as exc:
            return DenseTrackingResult(
                False,
                empty,
                {
                    "message": f"Saved BehaveAgent model inference failed: {exc}",
                    "traceback": traceback.format_exc(),
                },
                None,
            )

        dense = np.concatenate(coord_chunks, axis=1).astype(np.float32)
        confidence = np.concatenate(conf_chunks, axis=1).astype(np.float32)
        interpolated_mask = np.concatenate(mask_chunks, axis=1).astype(bool)
        confidence_path = os.path.join(output_dir, f"{artifact_prefix}_model_library_confidence.npy")
        summary_path = os.path.join(output_dir, f"{artifact_prefix}_model_library_summary.json")
        atomic_save_array(confidence_path, confidence)
        mask_path = os.path.join(output_dir, f"{artifact_prefix}_model_library_interpolated_mask.npy")
        atomic_save_array(mask_path, interpolated_mask)
        total_sec = float(time.time() - timing_total_start)
        diagnostics = {
            "method": "behaveagent_pose_model_library",
            "message": "Loaded saved BehaveAgent model bundle and ran model-only tracking inference.",
            "reused_model": True,
            "model_card_id": model_card.get("id"),
            "model_card_path": model_card.get("card_path"),
            "bundle_dir": model_card.get("bundle_dir"),
            "frames": int(total_frames),
            "features": int(len(label_order)),
            "groups": int(len(runtime_layout)),
            "group_diagnostics": group_diagnostics,
            "group_label_orders": group_label_orders,
            "output_label_order": label_order,
            "confidence_path": confidence_path,
            "interpolated_mask_path": mask_path,
            "timing": {
                "total_sec": total_sec,
                "fps_total": float(total_frames) / max(total_sec, 1e-6),
            },
            "training": {
                "trained": False,
                "reason": "model_library_reuse",
                "source_model_id": model_card.get("id"),
            },
        }
        if landmark_warning:
            diagnostics["landmark_warning"] = landmark_warning
        atomic_write_json(summary_path, diagnostics, newline=False)
        diagnostics["summary_path"] = summary_path
        self._emit_ui_progress(
            "completed_video",
            video=os.path.basename(video_path),
            current=int(total_frames),
            total=int(total_frames),
            skippable=False,
        )
        self._log(f"Finished saved-model BehaveAgent inference: model_id={model_card.get('id')}")
        return DenseTrackingResult(
            True,
            dense.reshape(total_frames, len(label_order) * 2),
            diagnostics,
            interpolated_mask,
        )

    def _configure_track_layout(
        self,
        groups: list[list[int]],
        label_order: list[str],
        num_keypoints: int,
        *,
        permutation_invariant: bool,
        unordered_keypoint_groups: list[dict] | list[list[int]] | None,
    ) -> None:
        self._active_num_keypoints = int(num_keypoints)
        self._active_permutation_invariant = bool(permutation_invariant)
        self._active_instance_count = int(len(groups))
        self._center_keypoint_local_indices = _infer_center_keypoint_indices(label_order, groups)
        self.unordered_groups_override = None
        if unordered_keypoint_groups is None:
            return
        # An explicitly empty schema means all landmarks have fixed semantics.
        declared: list[list[int]] = []
        occupied: set[int] = set()
        for item in unordered_keypoint_groups:
            raw = item.get("indices") if isinstance(item, dict) else item
            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                raise ValueError("Each unordered landmark group requires at least two local indices.")
            if not all(str(value).strip().isdecimal() for value in raw):
                raise ValueError("Unordered landmark indices must be nonnegative integers.")
            indices = sorted(int(value) for value in raw)
            if indices[-1] >= num_keypoints or len(set(indices)) != len(indices):
                raise ValueError("Unordered landmark indices must be distinct and within the object layout.")
            if occupied.intersection(indices):
                raise ValueError("A landmark cannot belong to more than one unordered group.")
            occupied.update(indices)
            declared.append(indices)
        self.unordered_groups_override = declared

    def _configure_tracking_candidates(self, num_keypoints: int, max_objects: int) -> None:
        self._single_keypoint_detector_center_active = bool(
            self.single_keypoint_uses_detector_center
            and int(num_keypoints) == 1
            and not (bool(self.multi_object_single_keypoint_crop_pose) and int(max_objects) > 1)
        )
        self._multiobject_tracking_diag = {
            **self._candidate_diagnostics(max_objects),
            "event_occlusion_distance_px": float(self._event_occlusion_distance_px()),
            "event_occlusion_reacquire_min_gap": int(self.event_occlusion_reacquire_min_gap),
            "event_occlusion_reacquire_max_gap": int(self.event_occlusion_reacquire_max_gap),
            "event_occlusion_reacquire_gate_cap_px": float(self.event_occlusion_reacquire_gate_cap_px),
            "lost_track_reacquire_enabled": bool(self.lost_track_reacquire_enabled),
            "lost_track_reacquire_min_gap": int(self.lost_track_reacquire_min_gap),
            "lost_track_reacquire_max_gap": int(self.lost_track_reacquire_max_gap),
            "lost_track_reacquire_gate_cap_px": float(self.lost_track_reacquire_gate_cap_px),
            "lost_track_reacquire_margin_px": float(self.lost_track_reacquire_margin_px),
            "refinement_anchor_sample_weight": float(self.refinement_anchor_sample_weight),
            "inference_anchor_resets_enabled": bool(self.inference_anchor_resets_enabled),
            "object_box_supervision": dict(getattr(self, "_object_box_supervision_diag", {})),
            "single_keypoint_detector_center_active": bool(self._single_keypoint_detector_center_active),
            "permutation_invariant": bool(self._active_permutation_invariant),
            "link_real_detections_only": bool(self.link_real_detections_only),
            "detector_candidate_cap_to_max": bool(self.detector_candidate_cap_to_max),
        }

    def track(
        self,
        video_path: str,
        anchor_coords_array: np.ndarray,
        label_order: list[str],
        output_dir: str,
        artifact_prefix: str,
        fps: float = 30.0,
        max_dim: int | None = None,
        permutation_invariant: bool = False,
        n_instances: int = 1,
        instance_size: int = 1,
        object_boxes_array: np.ndarray | None = None,
        object_masks_path: str | None = None,
        detector_only: bool = False,
        hard_frame_indices: list[int] | None = None,
        inference_stride: int = 1,
        shared_training_sets: list[dict] | None = None,
        reuse_trained_model: bool = False,
        detector_warm_start_model_path: str | None = None,
        unordered_keypoint_groups: list[dict] | list[list[int]] | None = None,
        crop_pose_warm_start_model_path: str | None = None,
    ) -> DenseTrackingResult:
        if torch is None or nn is None:
            return DenseTrackingResult(
                False,
                anchor_coords_array,
                {"message": "Torch unavailable for BehaveAgent pose backend."},
                None,
            )
        if anchor_coords_array.ndim != 2 or anchor_coords_array.shape[1] != len(label_order) * 2:
            return DenseTrackingResult(
                False, anchor_coords_array, {"message": "Anchor coordinate shape mismatch."}, None
            )
        os.makedirs(output_dir, exist_ok=True)
        total_frames = int(anchor_coords_array.shape[0])
        if total_frames <= 0 or not label_order:
            return DenseTrackingResult(False, anchor_coords_array, {"message": "No anchors or labels."}, None)
        timing_total_start = time.time()

        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return DenseTrackingResult(
                    False, anchor_coords_array, {"message": f"Could not open video: {video_path}"}, None
                )
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if src_w <= 0 or src_h <= 0:
            return DenseTrackingResult(
                False, anchor_coords_array, {"message": "Could not read video dimensions."}, None
            )

        groups = _infer_instance_groups(label_order, int(n_instances), int(instance_size))
        num_keypoints = len(groups[0])
        if not groups or any(len(g) != num_keypoints for g in groups):
            return DenseTrackingResult(
                False,
                anchor_coords_array,
                {"message": "BehaveAgent backend requires equal keypoint count per instance."},
                None,
            )
        self._configure_track_layout(
            groups,
            label_order,
            num_keypoints,
            permutation_invariant=permutation_invariant,
            unordered_keypoint_groups=unordered_keypoint_groups,
        )
        self._reset_inference_state()
        self._object_box_supervision_diag = {"enabled": False}
        self._configure_debug_detector_output(output_dir, artifact_prefix, label_order)
        self._configure_debug_crop_output(output_dir, artifact_prefix, label_order)

        coords = anchor_coords_array.reshape(total_frames, len(label_order), 2).astype(np.float32)
        object_boxes, self._object_box_supervision_diag = self._coerce_object_boxes_for_groups(
            object_boxes_array,
            total_frames=total_frames,
            n_groups=len(groups),
            emit_log=True,
        )
        object_masks_lookup = self._load_anchor_object_masks(object_masks_path, len(groups))
        observations_by_frame = _anchor_observations(
            coords,
            groups,
            self._center_keypoint_local_indices,
            object_boxes=object_boxes,
            object_masks=object_masks_lookup,
        )
        min_required_observations = 1 if (shared_training_sets or reuse_trained_model) else 2
        if len(observations_by_frame) < min_required_observations:
            return DenseTrackingResult(
                False, anchor_coords_array, {"message": "Insufficient anchor observations."}, None
            )
        max_objects = max(len(v) for v in observations_by_frame.values())
        max_objects = max(max_objects, len(groups))
        self._configure_tracking_candidates(num_keypoints, max_objects)
        anchor_indices = sorted(observations_by_frame.keys())
        frames_by_idx = self._decode_specific_frames(video_path, anchor_indices)
        missing = [idx for idx in anchor_indices if idx not in frames_by_idx]
        for idx in missing:
            observations_by_frame.pop(idx, None)
        if len(observations_by_frame) < min_required_observations:
            return DenseTrackingResult(
                False, anchor_coords_array, {"message": "Failed to decode enough anchor frames."}, None
            )
        keypoint_support_diag = self._fit_keypoint_anchor_support(observations_by_frame, num_keypoints)
        if keypoint_support_diag.get("unsupported_indices"):
            self._log(
                "keypoint anchor support: ignoring unsupported local keypoint(s) for retry quality "
                f"{keypoint_support_diag.get('unsupported_indices')}"
            )

        shared_training_active = bool(shared_training_sets) and not bool(reuse_trained_model)
        train_frames_by_idx = frames_by_idx
        train_observations_by_frame = observations_by_frame
        train_hard_frame_indices = hard_frame_indices
        pooled_coords = None
        self._external_crop_validation_frames_by_idx = {}
        self._external_crop_validation_observations_by_frame = {}
        self._external_crop_validation_frame_indices = []
        if shared_training_active:
            shared_frames, shared_observations, shared_hard = self._shared_training_observations(
                list(shared_training_sets or []),
                label_order=label_order,
                groups=groups,
                num_keypoints=num_keypoints,
            )
            if len(shared_observations) >= 2:
                train_frames_by_idx = shared_frames
                train_observations_by_frame = shared_observations
                train_hard_frame_indices = shared_hard
                pooled_coords = self._coords_from_training_observations(
                    shared_observations,
                    groups,
                    len(label_order),
                )
                max_objects = max(max_objects, max(len(v) for v in shared_observations.values()))
            else:
                self._log(
                    "shared training set had too few observations; falling back to current video anchors"
                )
                shared_training_active = False
        self._prepare_external_validation(label_order, groups, num_keypoints)
        (
            unordered_group_diag,
            unordered_spacing_diag,
            object_local_axis_diag,
            duplicate_keypoint_guard_diag,
        ) = self._fit_landmark_calibration(
            coords, groups, label_order, (src_h, src_w), pooled=pooled_coords, reuse=reuse_trained_model
        )

        train_action = (
            "Reusing shared BehaveAgent pose model" if reuse_trained_model else "Training BehaveAgent pose"
        )
        warm_start_path = str(detector_warm_start_model_path or "").strip()
        warm_start_active = bool(warm_start_path)
        active_inference_stride = max(1, int(inference_stride or 1))
        self._emit_ui_progress(
            "training",
            video=os.path.basename(video_path),
            total_frames=int(total_frames),
            detector_only=bool(detector_only),
            reuse_model=bool(reuse_trained_model),
            warm_start=bool(warm_start_active),
            skippable=False,
        )
        self._log(
            f"{train_action}: frames={total_frames}, anchors={len(train_observations_by_frame)}, "
            f"tracks={len(groups)}, keypoints_per_object={num_keypoints}, max_objects={max_objects}, "
            f"detector_backbone={self.detector_backbone_name}, crop_backbone={self.crop_backbone_name}"
            f", detector_sigma={self.detector_sigma:.2f}"
            f"{', detector_only=True' if detector_only else ''}"
            f"{', shared_training=True' if shared_training_active else ''}"
            f"{', warm_start=True' if warm_start_active else ''}"
        )
        if active_inference_stride > 1:
            self._log(f"refinement inference interval: every {active_inference_stride}th frame")
        self._fit_anchor_gates(coords, groups, (src_h, src_w), object_boxes)
        timing_train_start = time.time()
        if reuse_trained_model:
            if getattr(self, "_model", None) is None:
                return DenseTrackingResult(
                    False,
                    anchor_coords_array,
                    {"message": "No trained shared BehaveAgent model is available to reuse."},
                    None,
                )
            train_diag = {
                "trained": False,
                "reason": "reused_shared_model",
                "detector_only": bool(detector_only),
                "shared_training": False,
            }
        else:
            self._crop_pose_warm_start_path = str(crop_pose_warm_start_model_path or "").strip() or None
            try:
                train_diag = self._train(
                    train_frames_by_idx,
                    train_observations_by_frame,
                    num_keypoints,
                    max_objects,
                    detector_only=bool(detector_only),
                    hard_frame_indices=train_hard_frame_indices,
                    detector_warm_start_model_path=warm_start_path or None,
                    output_dir=output_dir,
                    artifact_prefix=artifact_prefix,
                )
            finally:
                self._crop_pose_warm_start_path = None
            train_diag["shared_training"] = bool(shared_training_active)
            train_diag["shared_training_videos"] = (
                int(len(shared_training_sets or [])) if shared_training_active else 1
            )
        self._timing_diag["training_sec"] = float(time.time() - timing_train_start)
        if not reuse_trained_model and not train_diag.get("trained"):
            self._shared_landmark_calibration = None
            return DenseTrackingResult(
                False,
                anchor_coords_array,
                {"message": f"BehaveAgent pose training failed: {train_diag.get('reason')}"},
                None,
            )
        inference_anchor_resets = bool(getattr(self, "inference_anchor_resets_enabled", False))
        if not inference_anchor_resets:
            self._log("inference anchor resets: disabled (anchors used for training/calibration only)")

        timing_stream_start = time.time()
        self._emit_ui_progress(
            "inference",
            video=os.path.basename(video_path),
            current=0,
            total=int(total_frames),
            skippable=True,
        )
        try:
            detections_by_frame = self._stream_detections(
                video_path,
                total_frames,
                max_objects=max_objects,
                anchor_coords=coords if inference_anchor_resets else None,
                groups=groups if inference_anchor_resets else None,
                object_boxes=object_boxes if inference_anchor_resets else None,
                inference_stride=active_inference_stride,
            )
        except VideoInferenceSkipped as exc:
            self._emit_ui_progress(
                "skipped",
                video=os.path.basename(video_path),
                current=int(total_frames),
                total=int(total_frames),
                skippable=False,
            )
            return DenseTrackingResult(
                False,
                anchor_coords_array,
                {
                    "message": str(exc),
                    "skipped_by_user": True,
                    "video": os.path.basename(video_path),
                    "method": "behaveagent_pose",
                },
                None,
            )
        self._timing_diag["stream_inference_sec"] = float(time.time() - timing_stream_start)
        self._emit_ui_progress(
            "linking",
            video=os.path.basename(video_path),
            current=int(total_frames),
            total=int(total_frames),
            skippable=False,
        )
        calibration_diag, debug_arrays = self._calibrate_detections(
            detections_by_frame,
            coords,
            groups,
            label_order,
            object_boxes,
            num_keypoints=num_keypoints,
            max_objects=max_objects,
        )
        timing_link_start = time.time()
        dense_coords, confidence = self._link_detections(
            detections_by_frame,
            groups,
            len(label_order),
            anchor_coords=coords if inference_anchor_resets else None,
            object_boxes=object_boxes if inference_anchor_resets else None,
        )
        self._timing_diag["linking_sec"] = float(time.time() - timing_link_start)
        raw_unordered_coordinates_path = None
        if getattr(self, "_unordered_keypoint_groups", []):
            raw_unordered_coordinates_path = os.path.join(
                output_dir,
                f"{artifact_prefix}_behaveagent_pose_raw_unordered_coords.npy",
            )
            atomic_save_array(
                raw_unordered_coordinates_path,
                dense_coords.reshape(total_frames, len(label_order) * 2).astype(np.float32),
            )
        tracks = self._finish_linked_tracks(
            dense_coords,
            confidence,
            groups,
            label_order,
            anchors=coords,
            reset_anchors=inference_anchor_resets,
            debug_arrays=debug_arrays if self.debug_enabled else None,
        )
        dense_coords = tracks.coordinates
        confidence = tracks.confidence
        interpolated_mask = tracks.interpolated_mask
        self._timing_diag["total_before_save_sec"] = float(time.time() - timing_total_start)

        model_path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_pose_model.pt")
        crop_pose_model_path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_crop_pose_model.pt")
        confidence_path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_pose_confidence.npy")
        summary_path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_pose_summary.json")
        debug_path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_pose_debug.npz")
        unordered_assignment_debug_path = self._write_unordered_assignment_debug(output_dir, artifact_prefix)
        unordered_track_stability = self._unordered_track_stability_report(
            dense_coords,
            confidence,
            label_order,
            groups,
        )
        timing_save_start = time.time()
        torch.save(self._model.state_dict(), model_path)
        if self._pose_model is not None:
            torch.save(self._pose_model.state_dict(), crop_pose_model_path)
        atomic_save_array(confidence_path, confidence.astype(np.float32))
        mask_path = os.path.join(output_dir, f"{artifact_prefix}_behaveagent_pose_interpolated_mask.npy")
        atomic_save_array(mask_path, interpolated_mask)
        self._timing_diag["artifact_save_sec"] = float(time.time() - timing_save_start)
        self._timing_diag["total_sec"] = float(time.time() - timing_total_start)
        output_label_order, output_label_diag = self._unordered_output_label_order(label_order, groups)
        diagnostics = {
            "method": "behaveagent_pose",
            "message": "BehaveAgent object detector plus crop keypoint heatmaps with online association.",
            "detector_only": bool(detector_only),
            "frames": total_frames,
            **self._stream_diagnostics(),
            "stream_inference_frame_indices": [
                int(v) for v in (getattr(self, "_stream_predicted_frame_indices", []) or [])
            ],
            "features": len(label_order),
            "tracks": len(groups),
            "keypoints_per_object": num_keypoints,
            "max_objects": max_objects,
            "backbone_name": self.backbone_name,
            "detector_backbone_name": self.detector_backbone_name,
            "crop_backbone_name": self.crop_backbone_name,
            "input_size": self.input_size,
            "heatmap_size": self.heatmap_size,
            "crop_size": self.crop_size,
            "crop_heatmap_size": self.crop_heatmap_size,
            "sigma": {
                **self._sigma_diag,
                "detector_value": float(self.detector_sigma),
                "crop_value": float(self.crop_sigma),
            },
            "crop_pad_frac": float(self.crop_pad_frac),
            "object_side_multiplier": float(self.object_side_multiplier),
            "infer_crop_side_multiplier": float(self.infer_crop_side_multiplier),
            "crop_side_stats": self._crop_side_stats,
            "crop_center_offset": getattr(self, "_pose_crop_center_offset_diag", {}),
            "keypoint_anchor_support": getattr(self, "_keypoint_anchor_support_diag", {}),
            "timing": {
                **getattr(self, "_timing_diag", {}),
                "fps_stream_inference": (
                    float(total_frames)
                    / max(float(getattr(self, "_timing_diag", {}).get("stream_inference_sec", 0.0)), 1e-6)
                ),
            },
            **self._crop_inference_diagnostics(),
            "match_gate": {
                "active_px": float(self._match_gate_px()),
                "anchor_gate_px": float(getattr(self, "_active_track_max_step_px", self.track_max_step_px)),
                "floor_px": float(self.track_match_floor_px),
                "object_frac": float(self.track_match_object_frac),
                "object_side_px": float(self._default_crop_side),
                "cap_px": float(self.track_match_cap_px),
                "sticky_roi_weight": float(self.sticky_roi_weight),
                "sticky_roi_motion_decay": bool(self.sticky_roi_motion_decay),
            },
            **self._association_diagnostics(max_objects),
            "duplicate_track_guard": tracks.duplicate_guard,
            "duplicate_keypoint_guard": duplicate_keypoint_guard_diag,
            "raw_unordered_coordinates_path": raw_unordered_coordinates_path,
            "unordered_slot_canonicalization": tracks.unordered_slots,
            **self._debug_image_diagnostics(),
            "min_confidence": self.min_confidence,
            "center_min_confidence": self.center_min_confidence,
            "keypoint_min_confidence": self.keypoint_min_confidence,
            "keypoint_peak_min_confidence": self.keypoint_peak_min_confidence,
            "keypoint_peak_rejected_points": int(getattr(self, "_keypoint_peak_reject_count", 0)),
            "keypoint_confidence_calibration": calibration_diag,
            "single_keypoint_uses_detector_center": bool(self.single_keypoint_uses_detector_center),
            "single_keypoint_detector_center_active": bool(
                getattr(
                    self, "_single_keypoint_detector_center_active", self.single_keypoint_uses_detector_center
                )
            ),
            "multi_object_single_keypoint_crop_pose": bool(self.multi_object_single_keypoint_crop_pose),
            "object_box_supervision": dict(getattr(self, "_object_box_supervision_diag", {})),
            "keypoint_order_fixed": bool(self.keypoint_order_fixed),
            "unordered_keypoint_groups": unordered_group_diag,
            "unordered_group_spacing": unordered_spacing_diag,
            "object_local_axis": object_local_axis_diag,
            "unordered_group_axis_ref": {
                ",".join(str(int(v)) for v in key): [int(ref[0]), int(ref[1])]
                for key, ref in getattr(self, "_unordered_group_axis_ref", {}).items()
            },
            "unordered_candidate_assignment": {
                "peaks_per_channel": int(self.unordered_candidate_peaks_per_channel),
                "nms_px": float(self.unordered_candidate_nms_px),
                "assignments": int(getattr(self, "_unordered_candidate_assignment_count", 0)),
            },
            "unordered_assignment_debug": {
                **{str(k): v for k, v in getattr(self, "_unordered_assignment_stats", {}).items()},
                "path": unordered_assignment_debug_path,
            },
            "unordered_track_stability": unordered_track_stability,
            "output_label_order": output_label_order,
            "output_label_aliases": output_label_diag,
            "center_keypoint_local_indices": [
                None if idx is None else int(idx) for idx in self._center_keypoint_local_indices
            ],
            "motion_gate": self._motion_gate_diag,
            "keypoint_motion_gate": {
                "base_px": float(self._keypoint_motion_gate_px(1)),
                "multiplier": float(self.keypoint_motion_gate_multiplier),
                "floor_px": float(self.keypoint_motion_gate_floor_px),
                "cap_px": float(self.keypoint_motion_gate_cap_px),
                "gap_cap": int(self.keypoint_motion_gate_gap_cap),
                "reset_gap": int(self.keypoint_motion_gate_reset_gap),
                "rejected_points": int(getattr(self, "_keypoint_motion_reject_count", 0)),
            },
            "anchor_proximity_guard": tracks.anchor_guard,
            "pose_refinement": tracks.refinement,
            "nms_distance": self._nms_diag,
            "stream_anchor_resets": int(getattr(self, "_stream_anchor_reset_count", 0)),
            "temporal_smoothing": tracks.smoothing,
            "permutation_invariant": bool(permutation_invariant),
            "training": train_diag,
            "model_path": model_path,
            "crop_pose_model_path": crop_pose_model_path if self._pose_model is not None else None,
            "confidence_path": confidence_path,
            "interpolated_mask_path": mask_path,
            **self._confidence_diagnostics(output_label_order, confidence, interpolated_mask),
        }
        if self.debug_enabled:
            diagnostics.update(
                self._save_track_stages(
                    debug_path,
                    debug_arrays,
                    coords,
                    label_order,
                    groups,
                    object_boxes,
                )
            )
        atomic_write_json(summary_path, diagnostics, newline=False)
        diagnostics["summary_path"] = summary_path
        self._emit_ui_progress(
            "completed_video",
            video=os.path.basename(video_path),
            current=int(total_frames),
            total=int(total_frames),
            skippable=False,
        )
        self._log("Finished BehaveAgent pose tracking.")
        return DenseTrackingResult(
            True,
            dense_coords.reshape(total_frames, len(label_order) * 2),
            diagnostics,
            interpolated_mask,
        )
