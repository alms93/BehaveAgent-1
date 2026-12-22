"""Ground sampled video frames and coordinate review, pose tracking and refinement."""

import asyncio
import base64
import json
import os
import re
import traceback

import aiohttp
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from core.cancellation import raise_if_cancelled
from core.file_store import atomic_save_array, atomic_write_json
from core.runtime_settings import load_repository_config
from core.tracking_progress import (
    tracking_diagnostic,
    tracking_diagnostics_enabled,
)
from core.tracking_schema import (
    attach_tracking_group_completion,
    build_tracking_group_completion,
    canonical_coordinate_paths,
    canonical_tracking_result,
    load_tracking_interpolated_mask,
    reviewed_landmark_groups,
    tracking_confidence_metadata,
)
from core.video_io import video_capture
from tools.interactive.anchor_sampling import extract_frames
from tools.interactive.grounding_common import (
    normalize_feature_name as normalize_feature_name,
)
from tools.interactive.grounding_common import (
    normalized_999_to_pixel as _normalized_999_to_pixel,
)
from tools.interactive.iterative_refinement import IterativeRefinementMixin
from tools.interactive.molmo_grounder import MolmoPointLocalGrounder
from tools.interactive.tracking_outputs import TrackingOutputMixin
from tools.superres import RealESRGANGrounderSR

load_repository_config()


def _lineage_training_payloads(
    lineage_sets: list[dict],
    *,
    current_video_path: str,
    label_order: list[str],
    n_instances: int = 1,
    instance_size: int = 1,
) -> tuple[list[dict], dict]:
    """Build shared-training payloads from a saved model's lineage anchors.

    Each set's anchor columns are re-ordered by label name to ``label_order``, so a
    set recorded with more objects or keypoints contributes only the labels of the
    current training group. Sets from the current video, sets without matching
    labels and sets without finite anchors are skipped and reported.
    """
    canonical = [str(v) for v in label_order]
    index = {label: idx for idx, label in enumerate(canonical)}
    current_key = os.path.abspath(os.path.expanduser(str(current_video_path or "")))
    payloads: list[dict] = []
    used: list[dict] = []
    skipped: list[dict] = []
    for item in lineage_sets or []:
        if not isinstance(item, dict):
            continue
        video_path = str(item.get("video_path") or "")
        video_key = os.path.abspath(os.path.expanduser(video_path)) if video_path else ""
        if not video_key or video_key == current_key:
            skipped.append({"video_path": video_path, "reason": "current_video"})
            continue
        try:
            anchors = np.load(str(item.get("anchor_path") or "")).astype(np.float32)
        except Exception as exc:
            skipped.append({"video_path": video_path, "reason": f"anchors_unreadable: {exc}"})
            continue
        labels = [str(v) for v in item.get("label_order") or []]
        if anchors.ndim != 2 or not labels or anchors.shape[1] != 2 * len(labels):
            skipped.append({"video_path": video_path, "reason": "anchor_shape"})
            continue
        aligned = np.full((anchors.shape[0], 2 * len(canonical)), np.nan, dtype=np.float32)
        matched = 0
        for local_idx, label in enumerate(labels):
            target = index.get(label)
            if target is None:
                continue
            aligned[:, 2 * target : 2 * target + 2] = anchors[:, 2 * local_idx : 2 * local_idx + 2]
            matched += 1
        if matched == 0:
            skipped.append({"video_path": video_path, "reason": "no_matching_labels"})
            continue
        anchor_frames = int(np.isfinite(aligned).any(axis=1).sum())
        if anchor_frames == 0:
            skipped.append({"video_path": video_path, "reason": "no_finite_anchors"})
            continue
        payloads.append(
            {
                "video_path": video_key,
                "anchor_coords_array": aligned,
                "label_order": list(canonical),
                "n_instances": int(n_instances),
                "instance_size": int(instance_size),
                "hard_frame_indices": [],
            }
        )
        used.append(
            {
                "video_path": video_key,
                "model_id": item.get("model_id"),
                "anchor_frames": anchor_frames,
                "matched_labels": matched,
            }
        )
    diag = {
        "enabled": True,
        "pooled_videos": len(payloads),
        "pooled_anchor_frames": int(sum(entry["anchor_frames"] for entry in used)),
        "sets": used,
        "skipped": skipped,
    }
    return payloads, diag


class GroundingTracking(IterativeRefinementMixin, TrackingOutputMixin):
    """Turn named features into reviewed anchors and frame-aligned trajectories."""

    def __init__(
        self,
        long_term_memory_dir=None,
        grounding_backend: str | None = None,
        use_superresolution_for_grounding: bool | None = None,
        grounding_superresolution_scale: int | None = None,
        roi_pose_backbone: str | None = None,
        training_validation_enabled: bool | None = None,
        training_validation_mode: str | None = None,
        training_validation_fraction: float | None = None,
        training_validation_eval_every: int | None = None,
        training_validation_patience: int | None = None,
        training_validation_warmup_epochs: int | None = None,
        training_validation_seed: int | None = None,
        training_validation_folds: int | None = None,
        paintpoint_use_direct_bbox_localization: bool | None = None,
        paintpoint_use_manual_examples: bool | None = None,
        paintpoint_manual_example_count: int | None = None,
        paintpoint_manual_examples: list[dict] | None = None,
    ):
        self.api_url = (
            os.environ.get("SEED_VL_API_URL") or "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
        )
        self.api_key = os.environ.get("SEED_VL_API_KEY")
        # Read this at construction time so a live `/model default seed-vl ...`
        # change applies to the next grounding job without reloading the module.
        self.model = os.environ.get("SEED_VL_VERSION")
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        self.grounding_backend = (
            str(grounding_backend or os.environ.get("TRACKING_GROUNDING_BACKEND", "gemini")).strip().lower()
        )
        if self.grounding_backend == "molmo_video":
            self.grounding_backend = "molmo"
        env_superres = os.environ.get("TRACKING_GROUNDING_SUPERRES", "0").strip().lower()
        self.use_superresolution_for_grounding = (
            (env_superres in ("1", "true", "yes", "on"))
            if use_superresolution_for_grounding is None
            else bool(use_superresolution_for_grounding)
        )
        env_grounding_scale = os.environ.get("TRACKING_GROUNDING_SUPERRES_SCALE", "4")
        try:
            parsed_grounding_scale = int(
                env_grounding_scale
                if grounding_superresolution_scale is None
                else grounding_superresolution_scale
            )
        except (TypeError, ValueError):
            parsed_grounding_scale = 4
        self.grounding_superresolution_scale = 2 if parsed_grounding_scale == 2 else 4
        direct_bbox_env = (
            (
                os.environ.get("PAINTPOINT_USE_DIRECT_BBOX_LOCALIZATION")
                or os.environ.get("PAINTPOINT_DIRECT_BBOX_LOCALIZATION")
                or os.environ.get("PAINTPOINT_USE_DIRECT_BBOX")
                or "1"
            )
            .strip()
            .lower()
        )
        self.paintpoint_use_direct_bbox_localization = (
            direct_bbox_env in ("1", "true", "yes", "on")
            if paintpoint_use_direct_bbox_localization is None
            else bool(paintpoint_use_direct_bbox_localization)
        )
        manual_examples_env = (
            (
                os.environ.get("PAINTPOINT_USE_MANUAL_EXAMPLES")
                or os.environ.get("PAINTPOINT_MANUAL_EXAMPLES")
                or "0"
            )
            .strip()
            .lower()
        )
        self.paintpoint_use_manual_examples = (
            manual_examples_env in ("1", "true", "yes", "on")
            if paintpoint_use_manual_examples is None
            else bool(paintpoint_use_manual_examples)
        )
        try:
            parsed_example_count = int(
                os.environ.get("PAINTPOINT_MANUAL_EXAMPLE_COUNT", "1")
                if paintpoint_manual_example_count is None
                else paintpoint_manual_example_count
            )
        except (TypeError, ValueError):
            parsed_example_count = 1
        self.paintpoint_manual_example_count = max(1, min(5, int(parsed_example_count)))
        self.paintpoint_manual_examples = list(paintpoint_manual_examples or [])
        self.roi_pose_backbone = roi_pose_backbone
        self.molmo_grounder = None
        self.paintpoint_grounder = None
        self.gemini_pointer = None
        # Set by the sparse segmented-grounding pipeline while it grounds
        # NeuroSAM-isolated crops; the pointing tool leaves them unset.
        self.gemini_segmented_crops = False
        self.gemini_subject = None
        self.superres_helper = None
        self.long_term_memory_dir = long_term_memory_dir
        self.tracking_backend = "behaveagent_pose"
        self.dense_tracking_backend = "behaveagent_pose"
        from tools.interactive.behaveagent_pose import BehaveAgentPoseTracker

        self.dense_tracker = BehaveAgentPoseTracker(
            backbone_name=self.roi_pose_backbone,
        )
        if training_validation_mode is not None:
            self.dense_tracker.training_validation_mode = str(training_validation_mode)
        self.dense_tracker.training_validation_enabled = bool(training_validation_enabled)
        if training_validation_fraction is not None:
            self.dense_tracker.training_validation_fraction = float(training_validation_fraction)
        if training_validation_eval_every is not None:
            self.dense_tracker.training_validation_eval_every = int(training_validation_eval_every)
        if training_validation_patience is not None:
            self.dense_tracker.training_validation_patience = int(training_validation_patience)
        if training_validation_warmup_epochs is not None:
            self.dense_tracker.training_validation_warmup_epochs = int(training_validation_warmup_epochs)
        if training_validation_seed is not None:
            self.dense_tracker.training_validation_seed = int(training_validation_seed)
        self.dense_tracker.training_validation_folds = int(training_validation_folds or 5)
        self.pairwise_metrics_max_features = max(
            2, int(os.environ.get("TRACKING_PAIRWISE_METRICS_MAX_FEATURES", "64"))
        )
        self.angular_metrics_max_features = max(
            3, int(os.environ.get("TRACKING_ANGULAR_METRICS_MAX_FEATURES", "128"))
        )

    def encode_frame(self, frame, image_format="jpeg"):
        from io import BytesIO

        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        buf = BytesIO()
        img_pil.save(buf, format=image_format.upper())
        base64_str = base64.b64encode(buf.getvalue()).decode("utf-8")
        return base64_str

    def extract_frames(self, video_path, every_n=3, target_count=None):
        return extract_frames(video_path, every_n=every_n, target_count=target_count)

    async def process_frame(self, session, frame, prompt, image_format="jpeg"):
        raise_if_cancelled()
        base64_str = self.encode_frame(frame, image_format)
        data_url = f"data:image/{image_format};base64,{base64_str}"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "thinking": {"type": "disabled"},
        }
        async with session.post(self.api_url, headers=self.headers, json=payload) as resp:
            raise_if_cancelled()
            if resp.status == 200:
                data = await resp.json()
                raise_if_cancelled()
                return data["choices"][0]["message"]["content"]
            try:
                err_body = await resp.text()
            except Exception:
                err_body = ""
            snippet = (err_body[:800] + "…") if len(err_body) > 800 else err_body
            tracking_diagnostic(
                f"[Grounding API] HTTP {resp.status} (expected 200). "
                f"Check key, quota, and rate limits. Body: {snippet!r}"
            )
            return None

    async def process_frames_in_batches(self, frames, prompt, batch_size=1000):
        results = [None] * len(frames)
        timeout = aiohttp.ClientTimeout(total=500)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            for i in tqdm(
                range(0, len(frames), batch_size),
                desc="API Batches",
                disable=not tracking_diagnostics_enabled(),
            ):
                raise_if_cancelled()
                batch = frames[i : i + batch_size]
                tasks = [self.process_frame(session, frame, prompt) for frame in batch]
                batch_results = await asyncio.gather(*tasks)
                raise_if_cancelled()
                results[i : i + batch_size] = batch_results
        return results

    def _backend_display_name(self) -> str:
        if self.grounding_backend == "manual":
            return "Manual"
        if self.grounding_backend == "molmo":
            return "Molmo"
        if self.grounding_backend == "paintpoint":
            return "PaintPoint"
        if self.grounding_backend == "gemini":
            return "Gemini JSON"
        return "SEED-VL"

    def _ensure_backend_ready(self):
        if self.grounding_backend == "manual":
            return
        if self.grounding_backend == "molmo":
            if self.molmo_grounder is None:
                self.molmo_grounder = MolmoPointLocalGrounder()
                self.molmo_grounder.image_batch_size = 1
            self.molmo_grounder._ensure_loaded()
            return
        if self.grounding_backend == "paintpoint":
            if self.paintpoint_grounder is None:
                from tools.interactive.paintpoint_grounder import PaintPointGrounder

                self.paintpoint_grounder = PaintPointGrounder()
            self.paintpoint_grounder._ensure_loaded()
            return
        if self.grounding_backend == "gemini":
            if self.gemini_pointer is None:
                from tools.interactive.gemini_pointing import GeminiJsonPointer

                self.gemini_pointer = GeminiJsonPointer()
            self.gemini_pointer._ensure_loaded()
            return
        if not self.api_key:
            raise RuntimeError("SEED_VL_API_KEY not set in environment/config.env.")
        if not self.model:
            raise RuntimeError("SEED_VL_VERSION not set in environment/config.env.")

    def _prompt_for_single_feature(self, label: str, desc: str) -> str:
        text = str(desc or label).strip()
        if not text:
            text = str(label).strip()
        lower = text.lower()
        if lower.startswith("point to"):
            return text
        if lower.startswith(("locate ", "mark ")):
            return text
        return f"Point to {text}."

    def _uses_normalized_coordinate_prompt(self) -> bool:
        return self.grounding_backend not in {"molmo", "paintpoint", "gemini"}

    def _should_use_molmo_image_grounding(self) -> bool:
        return self.grounding_backend == "molmo"

    def _ensure_superres_helper(self):
        if self.superres_helper is None:
            model_name = (
                "RealESRGAN_x2plus" if self.grounding_superresolution_scale == 2 else "RealESRGAN_x4plus"
            )
            self.superres_helper = RealESRGANGrounderSR(
                model_name=model_name,
                outscale=float(self.grounding_superresolution_scale),
            )
        return self.superres_helper

    def _prepare_grounding_frames(self, frames):
        # Gemini JSON pointing is more accurate on native crops than on
        # Real-ESRGAN 2x or 4x upscaled ones, so it never upscales.
        if not self.use_superresolution_for_grounding or self.grounding_backend == "gemini":
            return frames, None
        helper = self._ensure_superres_helper()
        prepared_frames = []
        metadata = []
        tracking_diagnostic(
            f"[DEBUG][SuperRes] Enhancing {len(frames)} sparse grounding frame(s) with Real-ESRGAN."
        )
        for idx, frame in enumerate(frames):
            raise_if_cancelled()
            result = helper.enhance_frame(frame)
            prepared_frames.append(result.image_bgr)
            metadata.append(result)
            if idx < 3:
                tracking_diagnostic(
                    "[DEBUG][SuperRes] "
                    f"frame={idx} src={result.source_size} out={result.output_size} device={result.device}"
                )
        return prepared_frames, metadata

    def _map_points_list_to_source_resolution(self, points_list, sr_metadata):
        if not sr_metadata:
            return points_list
        helper = self._ensure_superres_helper()
        mapped = []
        for frame_points, meta in zip(points_list, sr_metadata):
            mapped_points = []
            for label, point in frame_points:
                raw_point = helper.map_point_to_source(
                    point,
                    source_size=meta.source_size,
                    output_size=meta.output_size,
                )
                mapped_points.append((label, raw_point.astype(float).tolist()))
            mapped.append(mapped_points)
        return mapped

    def _map_detections_to_source_resolution(self, detections_per_frame, sr_metadata):
        if not sr_metadata:
            return detections_per_frame
        helper = self._ensure_superres_helper()
        mapped = []
        for detections, meta in zip(detections_per_frame, sr_metadata):
            mapped_detections = [
                helper.map_point_to_source(
                    point,
                    source_size=meta.source_size,
                    output_size=meta.output_size,
                )
                for point in detections
            ]
            mapped.append([np.asarray(point, dtype=np.float32) for point in mapped_detections])
        return mapped

    def _molmo_ground_standard_frames(self, frames, feature_tuples, prompt=None):
        """Per-frame Molmo image grounding for the ``molmo`` backend."""
        try:
            self._ensure_backend_ready()
            points_list = [[] for _ in frames]
            for label, feat_desc in feature_tuples:
                single_prompt = (
                    prompt
                    if prompt and len(feature_tuples) == 1
                    else self._prompt_for_single_feature(label, feat_desc)
                )
                tracking_diagnostic("[DEBUG][Molmo] ground_frames_batch start")
                tracking_diagnostic(f"[DEBUG][Molmo] label={label!r} batch_size=1 n_frames={len(frames)}")
                tracking_diagnostic(f"[DEBUG][Molmo] prompt={single_prompt}")
                batched_points = self.molmo_grounder.ground_frames_batch(
                    frames,
                    single_prompt,
                    max_points=1,
                    batch_size=1,
                )
                tracking_diagnostic(
                    "[DEBUG][Molmo] batched_points_type="
                    f"{type(batched_points).__name__} "
                    f"len={len(batched_points) if hasattr(batched_points, '__len__') else 'na'}"
                )
                if hasattr(batched_points, "__len__") and len(batched_points) > 0:
                    first_points = batched_points[0]
                    tracking_diagnostic(f"[DEBUG][Molmo] first_points_type={type(first_points).__name__}")
                    if hasattr(first_points, "shape"):
                        tracking_diagnostic(f"[DEBUG][Molmo] first_points_shape={tuple(first_points.shape)}")
                    elif hasattr(first_points, "__len__"):
                        tracking_diagnostic(f"[DEBUG][Molmo] first_points_len={len(first_points)}")
                for frame_idx, points in enumerate(batched_points):
                    point = np.array([np.nan, np.nan], dtype=np.float32)
                    if points is not None and len(points) > 0:
                        point = np.asarray(points[0], dtype=np.float32)
                    points_list[frame_idx].append(
                        (normalize_feature_name(label), point.astype(float).tolist())
                    )
            for frame_idx, frame_points in enumerate(points_list[:5]):
                tracking_diagnostic(f"[DEBUG] Frame {frame_idx} Molmo points: {frame_points}")
            return points_list
        except Exception as exc:
            tracking_diagnostic(
                f"[DEBUG][Molmo] _molmo_ground_standard_frames failed: {type(exc).__name__}: {exc}"
            )
            tracking_diagnostic(traceback.format_exc())
            raise

    def _paintpoint_ground_standard_frames(
        self,
        frames,
        feature_tuples,
        prompt=None,
        unordered_groups: list[dict] | None = None,
    ):
        """PaintPoint keypoint grounding through paired mask-plus-point refinement."""
        self._ensure_backend_ready()
        labels = [normalize_feature_name(label) for label, _ in feature_tuples]
        targets = [
            (str(feat_desc or label).strip() or str(label).strip()) for label, feat_desc in feature_tuples
        ]
        tracking_diagnostic(
            f"[DEBUG][PaintPoint] grounding {len(targets)} feature(s) in "
            f"hybrid mask-plus-point mode, n_frames={len(frames)} targets={targets!r}"
        )
        per_frame_points = self.paintpoint_grounder.ground_features_batch(
            frames,
            targets,
            target_names=labels,
            unordered_groups=unordered_groups,
            examples=(
                self.paintpoint_manual_examples
                if bool(getattr(self, "paintpoint_use_manual_examples", False))
                else None
            ),
            refinement_frames_bgr=getattr(self, "paintpoint_refinement_frames_bgr", None),
            refinement_origins_xy=getattr(self, "paintpoint_refinement_origins_xy", None),
        )
        points_list = []
        for frame_idx in range(len(frames)):
            frame_pts = per_frame_points[frame_idx] if frame_idx < len(per_frame_points) else None
            frame_points = []
            for i, label in enumerate(labels):
                point = frame_pts[i] if (frame_pts is not None and i < len(frame_pts)) else None
                pt = (
                    np.asarray(point, dtype=np.float32)
                    if point is not None
                    else np.array([np.nan, np.nan], dtype=np.float32)
                )
                frame_points.append((label, pt.astype(float).tolist()))
            points_list.append(frame_points)
        return points_list

    def _gemini_ground_standard_frames(self, frames, feature_tuples):
        """One Gemini JSON pointing call per frame (``gemini`` backend).

        Segmented crops from the sparse pipeline are padded to a white square
        and described as the isolated subject; other frames (pointing tool)
        are sent whole.
        """
        self._ensure_backend_ready()
        targets = [
            (normalize_feature_name(label), str(feat_desc or label).strip() or str(label))
            for label, feat_desc in feature_tuples
        ]
        segmented = bool(getattr(self, "gemini_segmented_crops", False))
        subject = getattr(self, "gemini_subject", None)
        tracking_diagnostic(
            f"[Gemini JSON] {len(frames)} frame(s), {len(targets)} target(s), "
            f"model={self.gemini_pointer.model}, segmented={segmented}"
        )
        per_frame = self.gemini_pointer.point_batch(frames, targets, subject=subject, segmented=segmented)
        raise_if_cancelled()
        points_list = [
            [(name, [float(xy[0]), float(xy[1])]) for name, xy in frame_points] for frame_points in per_frame
        ]
        for frame_idx, frame_points in enumerate(points_list[:3]):
            tracking_diagnostic(f"[DEBUG] Frame {frame_idx} Gemini JSON points: {frame_points}")
        return points_list

    def _ground_standard_frames(
        self,
        frames,
        feature_tuples,
        prompt=None,
        unordered_groups: list[dict] | None = None,
    ):
        raise_if_cancelled()
        if self.grounding_backend == "manual":
            # Manual mode: no automatic grounding. Emit empty (NaN) anchors so the
            # anchor-review dialog opens blank for the user to place keypoints by hand.
            return [
                [(normalize_feature_name(label), [float("nan"), float("nan")]) for label, _ in feature_tuples]
                for _ in frames
            ]
        self._ensure_backend_ready()
        if self.grounding_backend == "gemini":
            return self._gemini_ground_standard_frames(frames, feature_tuples)
        grounding_frames, sr_metadata = self._prepare_grounding_frames(frames)
        if self._should_use_molmo_image_grounding():
            points_list = self._molmo_ground_standard_frames(grounding_frames, feature_tuples, prompt=prompt)
            return self._map_points_list_to_source_resolution(points_list, sr_metadata)
        if self.grounding_backend == "paintpoint":
            points_list = self._paintpoint_ground_standard_frames(
                grounding_frames,
                feature_tuples,
                prompt=prompt,
                unordered_groups=unordered_groups,
            )
            return self._map_points_list_to_source_resolution(points_list, sr_metadata)

        prompt = self._build_prompt(feature_tuples, prompt)
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            messages = loop.run_until_complete(self.process_frames_in_batches(grounding_frames, prompt))
        finally:
            loop.close()
        raise_if_cancelled()

        points_list = []
        for i, (frame, msg) in enumerate(zip(grounding_frames, messages)):
            if i < 5:
                tracking_diagnostic(f"[DEBUG] Frame {i} API response: {msg}")
            h, w = frame.shape[:2]
            points_list.append(self.parse_points_from_message(msg or "", w, h) if msg else [])
        return self._map_points_list_to_source_resolution(points_list, sr_metadata)

    def parse_points_from_message(self, message, w, h):
        pattern = r'<point label="([^"]+)">(\-?\d+(?:\.\d+)?)\s+(\-?\d+(?:\.\d+)?)</point>'
        matches = re.finditer(pattern, message)
        points = []
        for match in matches:
            label = match.group(1)
            x, y = float(match.group(2)), float(match.group(3))
            if x == -1 and y == -1:
                points.append((label, [np.nan, np.nan]))
            else:
                x = min(max(x, 0.0), 999.0)
                y = min(max(y, 0.0), 999.0)
                x = _normalized_999_to_pixel(x, w)
                y = _normalized_999_to_pixel(y, h)
                points.append((label, [x, y]))
        return points

    def interpolate_points(self, points_list, idxs, total_frames, all_labels, jump_threshold=30):
        label_tracks = {label: [] for label in all_labels}
        for frame_idx, points in zip(idxs, points_list):
            label_dict = {label: np.array(coord) for label, coord in points}
            for label in all_labels:
                if label in label_dict:
                    label_tracks[label].append((frame_idx, label_dict[label]))
        for label in all_labels:
            track = label_tracks[label]
            filtered_track = []
            if track:
                if len(track) == 1:
                    filtered_track = track
                else:
                    filtered_track.append(track[0])
                    for i in range(1, len(track) - 1):
                        prev = track[i - 1][1]
                        curr = track[i][1]
                        nxt = track[i + 1][1]
                        if (
                            np.linalg.norm(curr - prev) > jump_threshold
                            and np.linalg.norm(nxt - curr) > jump_threshold
                        ):
                            continue
                        else:
                            filtered_track.append(track[i])
                    filtered_track.append(track[-1])
            label_tracks[label] = filtered_track
        interp_points = [{} for _ in range(total_frames)]
        for label, track in label_tracks.items():
            if not track:
                continue
            for i in range(len(track) - 1):
                start_idx, end_idx = track[i][0], track[i + 1][0]
                start_pt, end_pt = track[i][1], track[i + 1][1]
                for j in range(start_idx, end_idx):
                    alpha = (j - start_idx) / (end_idx - start_idx)
                    interp = (1 - alpha) * start_pt + alpha * end_pt
                    interp_points[j][label] = interp
            for j in range(track[0][0]):
                interp_points[j][label] = track[0][1]
            for j in range(track[-1][0], total_frames):
                interp_points[j][label] = track[-1][1]
        for frame_dict in interp_points:
            for label in all_labels:
                if label not in frame_dict:
                    frame_dict[label] = np.array([np.nan, np.nan])
        return interp_points

    def points_to_array(self, points_per_frame, label_order):
        coords = []
        for frame_dict in points_per_frame:
            frame_coords = []
            for label in label_order:
                coord = frame_dict.get(label, np.array([np.nan, np.nan]))
                if hasattr(coord, "tolist"):
                    coord = coord.tolist()
                frame_coords.extend(coord)
            coords.append(frame_coords)
        return np.array(coords, dtype=float)

    def array_to_points_per_frame(self, coords_array, label_order):
        points_per_frame = []
        reshaped = coords_array.reshape(coords_array.shape[0], len(label_order), 2)
        for frame_coords in reshaped:
            frame_dict = {}
            for label, coord in zip(label_order, frame_coords):
                frame_dict[label] = np.array(coord, dtype=float)
            points_per_frame.append(frame_dict)
        return points_per_frame

    def sampled_points_to_array(self, points_list, idxs, total_frames, label_order):
        coords = np.full((total_frames, len(label_order) * 2), np.nan, dtype=float)
        label_to_idx = {label: i for i, label in enumerate(label_order)}
        for frame_idx, points in zip(idxs, points_list):
            for label, coord in points:
                normalized_label = normalize_feature_name(label)
                if normalized_label not in label_to_idx:
                    continue
                base_idx = label_to_idx[normalized_label] * 2
                coords[frame_idx, base_idx] = coord[0]
                coords[frame_idx, base_idx + 1] = coord[1]
        return coords

    def _anchor_array_to_sampled_points(self, anchor_coords, idxs, label_order):
        sampled_points = []
        reshaped = anchor_coords.reshape(anchor_coords.shape[0], len(label_order), 2)
        for frame_idx in idxs:
            frame_points = []
            frame_coords = reshaped[frame_idx]
            for label, coord in zip(label_order, frame_coords):
                if np.isnan(coord).any():
                    continue
                frame_points.append((label, np.asarray(coord, dtype=float).tolist()))
            sampled_points.append(frame_points)
        return sampled_points

    def _write_anchor_review_bundle(self, anchor_phase):
        bundle_path = os.path.join(
            anchor_phase["video_dir"],
            f"{anchor_phase['artifact_prefix']}_anchor_review.json",
        )
        payload = {
            "video_path": anchor_phase["video_path"],
            "feature_tuples": [list(item) for item in anchor_phase.get("feature_tuples", [])],
            "prompt": anchor_phase.get("prompt"),
            "every_n": int(anchor_phase.get("every_n", 1)),
            "fps": float(anchor_phase.get("fps", 0.0)),
            "total_frames": int(anchor_phase.get("total_frames", 0)),
            "sampled_frame_indices": [int(v) for v in anchor_phase.get("sampled_frame_indices", [])],
            "tracking_mode": anchor_phase.get("tracking_mode"),
            "grounding_backend": anchor_phase.get("grounding_backend"),
            "multi_animal_request": anchor_phase.get("multi_animal_request"),
            "identity_assignment_path": anchor_phase.get("identity_assignment_path"),
            "identity_assignment": anchor_phase.get("identity_assignment"),
            "label_order": list(anchor_phase.get("label_order", [])),
            "all_labels": list(anchor_phase.get("all_labels", [])),
            "color_map": anchor_phase.get("color_map", {}),
            "anchor_coords_path": anchor_phase.get("anchor_coords_path"),
            "video_dir": anchor_phase.get("video_dir"),
            "artifact_prefix": anchor_phase.get("artifact_prefix"),
            "base": anchor_phase.get("base"),
            "short_features": anchor_phase.get("short_features"),
        }
        for key in (
            "review_stage",
            "group_completion",
            "permutation_invariant",
            "n_instances",
            "instance_size",
            "training_groups",
            "unordered_keypoint_groups",
            "per_object_label_ranges",
            "object_boxes_path",
            "object_masks_path",
            "tracking_backend",
            "use_superresolution_for_grounding",
            "grounding_superresolution_scale",
            "behaveagent_detector_only",
            "behaveagent_warm_start_model_path",
            "behaveagent_warm_start_model_paths_by_group",
            "behaveagent_crop_warm_start_model_path",
            "behaveagent_crop_warm_start_model_paths_by_group",
            "behaveagent_lineage_training_sets",
            "fine_tune_from_model_id",
            "fine_tune_from_model_display_name",
            "fine_tune_from_model_card_path",
            "base_anchor_coords_path",
            "base_object_boxes_path",
            "base_object_masks_path",
            "base_sampled_frame_indices",
            "iterative_refinement_state",
            "tracking_objects",
        ):
            if key in anchor_phase:
                payload[key] = anchor_phase.get(key)
        atomic_write_json(bundle_path, payload, newline=False)
        return bundle_path

    def _load_anchor_review_bundle(self, bundle_path):
        with open(bundle_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        payload["feature_tuples"] = [
            tuple(item)
            for item in payload.get("feature_tuples", [])
            if isinstance(item, (list, tuple)) and len(item) >= 2
        ]
        payload["sampled_frame_indices"] = [int(v) for v in payload.get("sampled_frame_indices", [])]
        payload["label_order"] = list(payload.get("label_order", []))
        payload["all_labels"] = list(payload.get("all_labels", []))
        payload["unordered_keypoint_groups"] = reviewed_landmark_groups(payload)
        return payload

    def _merge_prepared_tracking_groups(self, video_path: str, prepared_groups: list[dict]) -> dict:
        if not prepared_groups:
            return {"error": "No prepared tracking groups to merge."}

        merged_label_order: list[str] = []
        merged_raw_chunks: list[np.ndarray] = []
        merged_anchor_chunks: list[np.ndarray] = []
        for prepared in prepared_groups:
            merged_label_order.extend(prepared["label_order"])
            merged_raw_chunks.append(prepared["raw_coords"])
            merged_anchor_chunks.append(prepared["anchor_coords"])

        n_frames = min(c.shape[0] for c in merged_raw_chunks)
        merged_raw = np.concatenate([c[:n_frames] for c in merged_raw_chunks], axis=1).astype(np.float32)
        merged_anchor = np.concatenate([c[:n_frames] for c in merged_anchor_chunks], axis=1).astype(
            np.float32
        )
        # Validate scores and tracking masks before replacing any merged coordinate files.
        masks = []
        for prepared in prepared_groups:
            labels = prepared["label_order"]
            frames = len(prepared["raw_coords"])
            mask = prepared.get("interpolated_mask")
            if mask is None:
                info = tracking_confidence_metadata({**prepared, "labels": labels})
                mask = load_tracking_interpolated_mask(
                    info.get("interpolated_mask_path"),
                    n_frames=frames,
                    labels=labels,
                    source_labels=info.get("confidence_labels"),
                )
            elif mask.shape != (frames, len(labels)) or mask.dtype.kind != "b":
                raise ValueError("Prepared tracking interpolation mask does not match coordinates.")
            if mask is not None:
                masks.append(mask[:n_frames])

        confidence_chunks = [
            self._load_prepared_confidence(p, p["raw_coords"].shape[0], len(p["label_order"]))
            for p in prepared_groups
        ]

        output_ctx = self._resolve_video_output_context(
            video_path,
            [(label, label) for label in merged_label_order],
        )
        merged_anchor_path = os.path.join(
            output_ctx["video_dir"],
            f"{output_ctx['artifact_prefix']}_sparse_anchors.npy",
        )
        merged_raw_path = os.path.join(
            output_ctx["video_dir"],
            f"{output_ctx['artifact_prefix']}_raw.npy",
        )
        atomic_save_array(merged_anchor_path, merged_anchor)
        atomic_save_array(merged_raw_path, merged_raw)

        first = prepared_groups[0]
        merged_prepared = dict(first)
        merged_prepared.update(output_ctx)
        merged_prepared["label_order"] = merged_label_order
        merged_prepared["all_labels"] = sorted(set(merged_label_order))
        merged_prepared["feature_tuples"] = [(label, label) for label in merged_label_order]
        merged_prepared["raw_coords"] = merged_raw
        merged_prepared["anchor_coords"] = merged_anchor
        merged_prepared["raw_coords_path"] = merged_raw_path
        merged_prepared["anchor_coords_path"] = merged_anchor_path
        if any(group.get("reviewed_anchor_path") for group in prepared_groups):
            merged_prepared["reviewed_anchor_path"] = merged_anchor_path
        merged_prepared["color_map"] = self.get_label_color_map(merged_label_order)
        if (first.get("iterative_refinement_state") or {}).get("enabled"):
            from tools.interactive.saved_anchors import _retain_refinement_groups

            _retain_refinement_groups(merged_prepared, prepared_groups)

        dense = dict(first.get("dense_tracking") or {})
        dense["training_groups"] = len(prepared_groups)
        dense["group_diagnostics"] = [p.get("dense_tracking") for p in prepared_groups]
        dense["group_label_orders"] = [p.get("label_order") for p in prepared_groups]
        # Merge confidence in the same frame/column order as coordinates. Keeping
        # the first group's pointer silently associates scores with wrong labels.
        dense.pop("confidence_path", None)
        if any(chunk is not None for chunk in confidence_chunks):
            confidence_path = os.path.join(
                output_ctx["video_dir"],
                f"{output_ctx['artifact_prefix']}_confidence.npy",
            )
            atomic_save_array(
                confidence_path,
                np.concatenate(
                    [
                        chunk[:n_frames]
                        if chunk is not None
                        else np.full((n_frames, len(p["label_order"])), np.nan, dtype=np.float32)
                        for p, chunk in zip(prepared_groups, confidence_chunks)
                    ],
                    axis=1,
                ),
            )
            dense["confidence_path"] = confidence_path
        dense["source_label_order"] = list(merged_label_order)
        dense["output_label_order"] = list(merged_label_order)
        merged_prepared["dense_tracking"] = dense

        # A legacy group may have no provenance. In that case an all-false
        # placeholder would falsely certify the points as direct observations.
        dense.pop("interpolated_mask_path", None)
        merged_prepared["interpolated_mask"] = None
        if len(masks) == len(prepared_groups):
            mask = np.concatenate(masks, axis=1)
            mask_path = os.path.join(
                output_ctx["video_dir"], f"{output_ctx['artifact_prefix']}_interpolated_mask.npy"
            )
            atomic_save_array(mask_path, mask)
            dense["interpolated_mask_path"] = mask_path
            merged_prepared["interpolated_mask"] = mask
        return merged_prepared

    def _continue_grouped_tracking_from_review_bundle(
        self, bundle: dict, reviewed_anchor_path: str | None = None
    ) -> dict | None:
        groups = bundle.get("training_groups")
        if not isinstance(groups, list) or len(groups) <= 1:
            return None

        from tools.interactive.saved_anchors import _group_anchor_phase

        anchor_coords_source = reviewed_anchor_path or bundle.get("anchor_coords_path")
        if not anchor_coords_source or not os.path.exists(anchor_coords_source):
            return {"error": f"Anchor coordinates not found: {anchor_coords_source}"}
        merged_anchors = np.load(anchor_coords_source).astype(np.float32)
        merged_object_boxes = None
        merged_object_masks_path = bundle.get("object_masks_path")
        box_source = bundle.get("object_boxes_path")
        if box_source and os.path.exists(box_source):
            try:
                merged_object_boxes = np.load(box_source).astype(np.float32)
            except Exception as exc:
                tracking_diagnostic(f"[DEBUG] Ignoring grouped object box sidecar '{box_source}': {exc}")
                merged_object_boxes = None
        label_order = list(bundle.get("label_order", []))
        prepared_groups: list[dict] = []
        failed_group_messages: dict[int, str] = {}
        successful_group_indexes: list[int] = []

        for group_idx, group in enumerate(groups):
            try:
                col_start = int(group.get("col_start", 0))
                col_end = int(group.get("col_end", 0))
            except Exception:
                return {"error": f"Invalid training group column range at index {group_idx}."}
            if col_start < 0 or col_end <= col_start or col_end > merged_anchors.shape[1]:
                return {
                    "error": f"Training group {group_idx + 1} has invalid column range {col_start}:{col_end}."
                }
            group_labels = list(group.get("labels") or label_order[col_start // 2 : col_end // 2])
            group_coords = merged_anchors[:, col_start:col_end].astype(np.float32)
            output_ctx = self._resolve_video_output_context(
                bundle["video_path"],
                [(label, label) for label in group_labels],
            )
            group_anchor_path = os.path.join(
                output_ctx["video_dir"],
                f"{output_ctx['artifact_prefix']}_reviewed_group{group_idx + 1}_anchors.npy",
            )
            atomic_save_array(group_anchor_path, group_coords)
            group_object_boxes = None
            group_object_masks_path = None
            if merged_object_boxes is not None:
                try:
                    box_start = int(group.get("box_start", 0))
                    box_end = int(group.get("box_end", 0))
                    if 0 <= box_start < box_end <= merged_object_boxes.shape[1]:
                        group_object_boxes = merged_object_boxes[:, box_start:box_end, :].astype(np.float32)
                except Exception:
                    group_object_boxes = None
            if merged_object_masks_path:
                try:
                    from tools.interactive.saved_anchors import (
                        _slice_sparse_object_masks_file,
                    )

                    box_start = int(group.get("box_start", 0))
                    box_end = int(group.get("box_end", 0))
                    candidate_path = os.path.join(
                        output_ctx["video_dir"],
                        f"{output_ctx['artifact_prefix']}_reviewed_group{group_idx + 1}_object_masks.h5d",
                    )
                    group_object_masks_path = _slice_sparse_object_masks_file(
                        merged_object_masks_path,
                        candidate_path,
                        box_start,
                        box_end,
                    )
                except Exception as exc:
                    tracking_diagnostic(
                        f"[DEBUG] Ignoring grouped object mask sidecar '{merged_object_masks_path}': {exc}"
                    )
                    group_object_masks_path = None

            group_phase = _group_anchor_phase(
                bundle,
                group,
                group_idx,
                output_context=output_ctx,
                labels=group_labels,
                anchors=group_coords,
                anchor_path=group_anchor_path,
            )
            if group_object_boxes is not None:
                group_boxes_path = os.path.join(
                    output_ctx["video_dir"],
                    f"{output_ctx['artifact_prefix']}_reviewed_group{group_idx + 1}_object_boxes.npy",
                )
                atomic_save_array(group_boxes_path, group_object_boxes)
                group_phase["object_boxes_array"] = group_object_boxes
                group_phase["object_boxes_path"] = group_boxes_path
            if group_object_masks_path:
                group_phase["object_masks_path"] = group_object_masks_path

            prepared = self._continue_prepared_tracking(group_phase)
            if prepared.get("error"):
                failed_group_messages[group_idx] = str(prepared["error"])
                tracking_diagnostic(f"[grouped review] Group {group_idx + 1} failed: {prepared['error']}")
                continue
            prepared_groups.append(prepared)
            successful_group_indexes.append(group_idx)

        completion = build_tracking_group_completion(
            groups,
            successful_group_indexes,
            failed_group_messages,
        )
        if not prepared_groups:
            return attach_tracking_group_completion(
                {"error": "All reviewed tracking groups failed."},
                completion,
            )
        if len(prepared_groups) == 1:
            prepared_result = prepared_groups[0]
        else:
            prepared_result = self._merge_prepared_tracking_groups(
                bundle["video_path"],
                prepared_groups,
            )
            if prepared_result.get("error"):
                return prepared_result
        return attach_tracking_group_completion(
            prepared_result,
            completion,
        )

    def _build_feature_tuples(self, features):
        pairs = []
        for feature in features or []:
            if isinstance(feature, dict):
                label = feature.get("original_name") or feature.get("name") or str(feature)
                pairs.append((label, feature.get("description") or label))
            else:
                pairs.append((str(feature), str(feature)))
        return pairs

    def _build_prompt(self, feature_tuples, prompt=None):
        if prompt:
            return prompt
        coord_hint = (
            "Use relative normalized coordinates from 0 to 999. "
            if self._uses_normalized_coordinate_prompt()
            else ""
        )
        if feature_tuples:
            prompt = (
                'For each feature, output ONLY in the format <point label="feature_name">x y</point>. '
                f"{coord_hint}"
                "Do NOT use <point>x y</point> format. "
                "ALWAYS include the label attribute, even if there is only one feature. "
                "If a feature is missing or not visible, use -1 -1 for its coordinates. Features:"
            )
            for label, desc in feature_tuples:
                normalized_label = normalize_feature_name(label)
                prompt += f'\n<point label="{normalized_label}">x y</point>  # {desc}'
            return prompt
        return (
            'For each feature, output ONLY in the format <point label="feature_name">x y</point>. '
            f"{coord_hint}"
            "Do NOT use <point>x y</point> format. "
            "ALWAYS include the label attribute, even if there is only one feature. "
            "If a feature is missing or not visible, use -1 -1 for its coordinates."
        )

    def prepare_tracking_data(
        self,
        video_path,
        features=None,
        prompt=None,
        every_n=3,
        identity_context=None,
        stop_after_anchors=False,
    ):
        if not os.path.exists(video_path):
            return {"error": f"Video path '{video_path}' not found."}
        try:
            self._ensure_backend_ready()
        except Exception as exc:
            return {"error": str(exc)}

        tracking_diagnostic(f"[DEBUG] Using every_n={every_n} for frame extraction")
        feature_tuples = self._build_feature_tuples(features)
        prompt = self._build_prompt(feature_tuples, prompt)

        frames, idxs, fps, total_frames = self.extract_frames(video_path, every_n=every_n)
        tracking_diagnostic(
            f"[DEBUG] Extracted {len(frames)} frames (every {every_n}th), total frames: {total_frames}"
        )

        tracking_diagnostic(f"[DEBUG] Tracking prompt being sent to {self._backend_display_name()}:")
        tracking_diagnostic("=" * 80)
        tracking_diagnostic(prompt)
        tracking_diagnostic("=" * 80)

        output_context = self._resolve_video_output_context(video_path, feature_tuples)

        all_labels = set()
        points_list = self._ground_standard_frames(frames, feature_tuples, prompt=prompt)
        for pts in points_list:
            for label, _ in pts:
                all_labels.add(normalize_feature_name(label))
        label_order = sorted(all_labels)
        anchor_coords = self.sampled_points_to_array(points_list, idxs, total_frames, label_order)

        color_map = self.get_label_color_map(all_labels)
        anchor_coords_path = os.path.join(
            output_context["video_dir"],
            f"{output_context['artifact_prefix']}_anchors.npy",
        )
        atomic_save_array(anchor_coords_path, anchor_coords)

        anchor_phase = {
            "video_path": video_path,
            "feature_tuples": feature_tuples,
            "prompt": prompt,
            "every_n": every_n,
            "fps": fps,
            "total_frames": total_frames,
            "sampled_frame_indices": [int(v) for v in idxs],
            "tracking_mode": "standard_point_tracking",
            "grounding_backend": self.grounding_backend,
            "label_order": label_order,
            "all_labels": sorted(all_labels),
            "color_map": color_map,
            "anchor_coords": anchor_coords,
            "anchor_coords_path": anchor_coords_path,
            "tracking_backend": self.tracking_backend,
            "use_superresolution_for_grounding": self.use_superresolution_for_grounding,
            "grounding_superresolution_scale": self.grounding_superresolution_scale,
            "paintpoint_use_manual_examples": self.paintpoint_use_manual_examples,
            "paintpoint_manual_example_count": self.paintpoint_manual_example_count,
            **output_context,
        }
        if stop_after_anchors:
            anchor_phase["review_bundle_path"] = self._write_anchor_review_bundle(anchor_phase)
            anchor_phase["needs_anchor_review"] = True
            return anchor_phase
        return self._continue_prepared_tracking(anchor_phase)

    def _continue_prepared_tracking(
        self,
        anchor_phase,
        reviewed_anchor_path=None,
        shared_training_sets: list[dict] | None = None,
        reuse_trained_model: bool = False,
    ):
        if anchor_phase.get("error"):
            return anchor_phase

        anchor_coords_source = reviewed_anchor_path or anchor_phase.get("anchor_coords_path")
        if not anchor_coords_source or not os.path.exists(anchor_coords_source):
            return {"error": f"Anchor coordinates not found: {anchor_coords_source}"}
        anchor_coords = np.load(anchor_coords_source)
        object_boxes_array = None
        if anchor_phase.get("object_boxes_array") is not None:
            try:
                object_boxes_array = np.asarray(anchor_phase.get("object_boxes_array"), dtype=np.float32)
            except Exception as exc:
                tracking_diagnostic(f"[DEBUG] Ignoring object box sidecar from memory: {exc}")
                object_boxes_array = None
        elif anchor_phase.get("object_boxes_path"):
            box_path = anchor_phase.get("object_boxes_path")
            if box_path and os.path.exists(box_path):
                try:
                    object_boxes_array = np.load(box_path).astype(np.float32)
                except Exception as exc:
                    tracking_diagnostic(f"[DEBUG] Ignoring object box sidecar '{box_path}': {exc}")
                    object_boxes_array = None
        label_order = list(anchor_phase.get("label_order", []))
        sampled_idxs = [int(v) for v in anchor_phase.get("sampled_frame_indices", [])]
        total_frames = int(anchor_phase.get("total_frames", 0))
        all_labels = set(anchor_phase.get("all_labels", label_order))
        video_path = anchor_phase["video_path"]
        refinement_state = dict(anchor_phase.get("iterative_refinement_state") or {})
        hard_frame_indices = [
            int(v)
            for v in refinement_state.get("selected_frame_history", [])
            if isinstance(v, (int, np.integer)) or str(v).strip().lstrip("-").isdigit()
        ]
        detector_only = bool(anchor_phase.get("behaveagent_detector_only", False))
        detector_warm_start_model_path = anchor_phase.get("behaveagent_warm_start_model_path")
        crop_warm_start_model_path = anchor_phase.get("behaveagent_crop_warm_start_model_path")
        refinement_inference_stride = (
            max(1, int(refinement_state.get("inference_stride", 1) or 1))
            if bool(refinement_state.get("enabled", False))
            else 1
        )

        # Align anchor row count to the actual video frame count (cv2 can off-by-one).
        with video_capture(video_path) as cap_meta:
            actual_total = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if actual_total > 0 and anchor_coords.shape[0] != actual_total:
            tracking_diagnostic(
                f"[DEBUG] Frame count mismatch: anchors={anchor_coords.shape[0]}, video={actual_total}. Aligning."
            )
            if anchor_coords.shape[0] > actual_total:
                anchor_coords = anchor_coords[:actual_total]
            else:
                pad = np.full(
                    (actual_total - anchor_coords.shape[0], anchor_coords.shape[1]),
                    np.nan,
                    dtype=anchor_coords.dtype,
                )
                anchor_coords = np.concatenate([anchor_coords, pad], axis=0)
            total_frames = actual_total
        if (
            object_boxes_array is not None
            and actual_total > 0
            and object_boxes_array.shape[0] != actual_total
        ):
            if object_boxes_array.shape[0] > actual_total:
                object_boxes_array = object_boxes_array[:actual_total]
            else:
                pad_shape = (actual_total - object_boxes_array.shape[0],) + tuple(
                    object_boxes_array.shape[1:]
                )
                pad = np.full(pad_shape, np.nan, dtype=np.float32)
                object_boxes_array = np.concatenate([object_boxes_array, pad], axis=0)

        dense_interpolated_mask = None
        if anchor_phase.get("every_n", 1) == 1:
            raw_coords = anchor_coords.copy()
            dense_tracking = {
                "method": "anchor_passthrough",
                "message": "Dense tracker skipped because every_n=1 already provides per-frame anchors.",
                "debug_preview_paths": [],
            }
        else:
            lineage_training_diag = None
            effective_shared_training_sets = shared_training_sets
            lineage_sets = anchor_phase.get("behaveagent_lineage_training_sets")
            if (
                not shared_training_sets
                and not reuse_trained_model
                and isinstance(lineage_sets, list)
                and lineage_sets
            ):
                lineage_payloads, lineage_training_diag = _lineage_training_payloads(
                    lineage_sets,
                    current_video_path=video_path,
                    label_order=label_order,
                    n_instances=int(anchor_phase.get("n_instances", 1)),
                    instance_size=int(anchor_phase.get("instance_size", 1)),
                )
                if lineage_payloads:
                    current_payload = {
                        "video_path": video_path,
                        "anchor_coords_array": np.asarray(anchor_coords, dtype=np.float32),
                        "label_order": list(label_order),
                        "n_instances": int(anchor_phase.get("n_instances", 1)),
                        "instance_size": int(anchor_phase.get("instance_size", 1)),
                        "hard_frame_indices": list(hard_frame_indices),
                    }
                    if object_boxes_array is not None:
                        current_payload["object_boxes_array"] = object_boxes_array
                    effective_shared_training_sets = [current_payload, *lineage_payloads]
                    tracking_diagnostic(
                        f"[fine-tune] pooling anchors from {len(lineage_payloads)} earlier video(s) "
                        f"({lineage_training_diag.get('pooled_anchor_frames', 0)} anchor frames) "
                        "with the current video"
                    )
            warm_start_kwargs = {}
            if crop_warm_start_model_path and not reuse_trained_model:
                warm_start_kwargs["crop_pose_warm_start_model_path"] = crop_warm_start_model_path
            dense_result = self.dense_tracker.track(
                video_path=video_path,
                anchor_coords_array=anchor_coords,
                label_order=label_order,
                output_dir=anchor_phase["video_dir"],
                artifact_prefix=anchor_phase["artifact_prefix"],
                fps=anchor_phase["fps"],
                permutation_invariant=bool(anchor_phase.get("permutation_invariant", False)),
                n_instances=int(anchor_phase.get("n_instances", 1)),
                instance_size=int(anchor_phase.get("instance_size", 1)),
                object_boxes_array=object_boxes_array,
                object_masks_path=anchor_phase.get("object_masks_path"),
                detector_only=detector_only,
                hard_frame_indices=hard_frame_indices,
                inference_stride=refinement_inference_stride,
                shared_training_sets=effective_shared_training_sets,
                reuse_trained_model=reuse_trained_model,
                detector_warm_start_model_path=detector_warm_start_model_path,
                **warm_start_kwargs,
                # Review bundles store [] when no keypoint declares a group.
                # The tracker uses None to request automatic detection.
                unordered_keypoint_groups=anchor_phase.get("unordered_keypoint_groups") or None,
            )
            dense_tracking = {
                **(dense_result.diagnostics or {}),
                "selected_backend": self.dense_tracking_backend,
            }
            if lineage_training_diag is not None:
                dense_tracking["lineage_training"] = lineage_training_diag
            dense_interpolated_mask = getattr(dense_result, "interpolated_mask", None)
            if dense_result.success:
                raw_coords = dense_result.coordinates
                output_label_order = dense_tracking.get("output_label_order")
                if (
                    isinstance(output_label_order, list)
                    and len(output_label_order) == len(label_order)
                    and any(str(a) != str(b) for a, b in zip(output_label_order, label_order))
                ):
                    dense_tracking["source_label_order"] = list(label_order)
                    dense_tracking["export_label_order"] = [str(label) for label in output_label_order]
            elif dense_tracking.get("skipped_by_user"):
                return {
                    "skipped": True,
                    "video_path": video_path,
                    "label_order": label_order,
                    "message": dense_tracking.get("message", "Tracking inference skipped by user."),
                    "dense_tracking": dense_tracking,
                }
            else:
                tracking_diagnostic(f"[DEBUG] BehaveAgent pose backend fallback triggered: {dense_tracking}")
                sampled_points = self._anchor_array_to_sampled_points(
                    anchor_coords, sampled_idxs, label_order
                )
                interp_points = self.interpolate_points(
                    sampled_points, sampled_idxs, total_frames, all_labels
                )
                raw_coords = self.points_to_array(interp_points, label_order)
                dense_tracking = {
                    **dense_tracking,
                    "fallback_used": "linear_interpolation",
                    "message": dense_result.diagnostics.get(
                        "message", "Dense tracking failed; used interpolation fallback."
                    ),
                }

        raw_coords_path = os.path.join(
            anchor_phase["video_dir"],
            f"{anchor_phase['artifact_prefix']}_raw.npy",
        )
        atomic_save_array(raw_coords_path, raw_coords)

        prepared_data = {
            **anchor_phase,
            "label_order": label_order,
            "all_labels": sorted(all_labels),
            "color_map": self.get_label_color_map(label_order),
            "anchor_coords": anchor_coords,
            # The next refinement round and the model library reload this file.
            "anchor_coords_path": os.fspath(anchor_coords_source),
            "raw_coords": raw_coords,
            "dense_tracking": dense_tracking,
            "raw_coords_path": raw_coords_path,
            "interpolated_mask": dense_interpolated_mask,
        }
        next_warm_start_model_path = dense_tracking.get("model_path") or detector_warm_start_model_path
        if next_warm_start_model_path:
            prepared_data["behaveagent_warm_start_model_path"] = next_warm_start_model_path
        if reviewed_anchor_path:
            prepared_data["reviewed_anchor_path"] = prepared_data["anchor_coords_path"]
        return prepared_data

    def continue_tracking_from_review_bundle(self, bundle_path, reviewed_anchor_path=None, output_path=None):
        bundle = self._load_anchor_review_bundle(bundle_path)
        anchor_override_path = reviewed_anchor_path
        review_stage = str(bundle.get("review_stage") or "")
        if review_stage == "behaveagent_iterative_refinement":
            return self._continue_behaveagent_iterative_refinement_bundle(
                bundle_path,
                reviewed_anchor_path=anchor_override_path,
                output_path=output_path,
            )
        if review_stage:
            return {"error": f"Unsupported anchor review stage '{review_stage}'."}
        grouped_prepared = self._continue_grouped_tracking_from_review_bundle(
            bundle,
            reviewed_anchor_path=anchor_override_path,
        )
        if grouped_prepared is not None:
            if grouped_prepared.get("error"):
                return grouped_prepared
            iterative_result = self.continue_or_request_iterative_refinement(
                grouped_prepared,
                output_path=output_path,
            )
            if iterative_result is not None:
                return iterative_result
            return self.finalize_prepared_tracking(grouped_prepared, output_path=output_path)
        prepared_data = self._continue_prepared_tracking(bundle, reviewed_anchor_path=anchor_override_path)
        if prepared_data.get("error"):
            return prepared_data
        iterative_result = self.continue_or_request_iterative_refinement(
            prepared_data,
            output_path=output_path,
        )
        if iterative_result is not None:
            return iterative_result
        return self.finalize_prepared_tracking(prepared_data, output_path=output_path)

    def finalize_prepared_tracking(self, prepared_data, output_path=None):
        if prepared_data.get("error"):
            return prepared_data

        final_coords = np.asarray(prepared_data["raw_coords"])
        # Intermediate refinement can recover empty detections. Only publish a
        # final dataset if at least one frame has a complete (x, y) pair.
        if final_coords.ndim != 2 or final_coords.shape[1] != 2 * len(prepared_data["label_order"]):
            error = "Tracking output does not match the requested keypoint layout."
        elif not np.isfinite(final_coords.reshape(-1, 2)).all(axis=1).any():
            error = "No valid keypoint coordinates were detected. Check the video, anchors and model."
        else:
            error = None
        if error:
            return {
                "error": error,
                "tracking_complete": False,
                "video_path": prepared_data.get("video_path"),
                "raw_coords_path": prepared_data.get("raw_coords_path"),
                "dense_tracking": prepared_data.get("dense_tracking", {}),
            }

        coordinate_paths = canonical_coordinate_paths(
            raw=prepared_data["raw_coords_path"],
            anchors=prepared_data["anchor_coords_path"],
            reviewed_anchors=prepared_data.get("reviewed_anchor_path"),
        )
        if prepared_data.get("identity_assignment_path"):
            coordinate_paths["identity_assignment"] = prepared_data["identity_assignment_path"]

        saved_output_path = None
        if output_path:
            self.write_overlay_video(
                prepared_data["video_path"],
                final_coords,
                prepared_data["label_order"],
                prepared_data["color_map"],
                output_path,
                prepared_data["fps"],
            )
            saved_output_path = output_path

        metrics_data = self.calculate_extensive_metrics(
            final_coords,
            prepared_data["label_order"],
            prepared_data["fps"],
            prepared_data["base"],
            prepared_data["short_features"],
            prepared_data["video_dir"],
            tracking_mode=prepared_data.get("tracking_mode"),
        )

        metadata_path = os.path.join(prepared_data["video_dir"], "metadata.json")
        tracking_id = self.update_metadata(
            metadata_path,
            prepared_data["base"],
            prepared_data["short_features"],
            prepared_data["label_order"],
            coordinate_paths,
            metrics_data,
            prepared_data["fps"],
            prepared_data["total_frames"],
            prepared_data["dense_tracking"],
            None,
            saved_output_path,
            tracking_mode=prepared_data.get("tracking_mode"),
            tracking_request=prepared_data.get("multi_animal_request"),
        )

        tracking_diagnostic(f"[DEBUG] Saved raw coordinates to NPY file: {prepared_data['raw_coords_path']}")
        tracking_diagnostic(f"[DEBUG] Final coordinate file: {coordinate_paths['raw']}")
        tracking_diagnostic(f"[DEBUG] Coordinate shape: {final_coords.shape} (frames, n_features*2)")
        tracking_diagnostic(f"[DEBUG] Feature order: {prepared_data['label_order']}")
        tracking_diagnostic(
            f"[DEBUG] Dense tracking method: {prepared_data['dense_tracking'].get('method', 'unknown')}"
        )
        tracking_diagnostic(f"[DEBUG] Calculated {len(metrics_data)} metric files")

        tracking_overlay = {
            "type": "coordinate_overlay",
            "video_path": prepared_data["video_path"],
            "path": coordinate_paths.get("raw"),
            "metadata_path": metadata_path,
            "labels": prepared_data["label_order"],
            "fps": prepared_data["fps"],
            "rendered_video": saved_output_path,
            "note": (
                "The Qt viewer renders tracking overlays from the coordinate file. "
                "`output_video` is only populated when a rendered overlay MP4 is explicitly requested."
            ),
        }

        return canonical_tracking_result(
            id=tracking_id,
            output_video=saved_output_path,
            video_path=prepared_data["video_path"],
            labels=prepared_data["label_order"],
            coordinate_paths=coordinate_paths,
            metric_paths=metrics_data,
            metadata_path=metadata_path,
            dense_tracking=prepared_data["dense_tracking"],
            tracking_mode=prepared_data.get("tracking_mode"),
            fps=prepared_data["fps"],
            total_frames=prepared_data["total_frames"],
            overlay_source=tracking_overlay,
            multi_animal_request=prepared_data.get("multi_animal_request"),
            tracking_objects=prepared_data.get("tracking_objects"),
            fine_tune_from_model_id=prepared_data.get("fine_tune_from_model_id"),
            fine_tune_from_model_display_name=prepared_data.get("fine_tune_from_model_display_name"),
            model_library_card=prepared_data.get("model_library_card"),
            tracking_complete=prepared_data.get("tracking_complete", True),
            partial_success=prepared_data.get("partial_success", False),
            group_completion=prepared_data.get("group_completion"),
        )

    def __call__(
        self,
        video_path,
        features=None,
        prompt=None,
        every_n=3,
        output_path=None,
        identity_context=None,
    ):
        prepared_data = self.prepare_tracking_data(
            video_path,
            features=features,
            prompt=prompt,
            every_n=every_n,
            identity_context=identity_context,
        )
        if prepared_data.get("error"):
            return prepared_data
        return self.finalize_prepared_tracking(prepared_data, output_path=output_path)


__all__ = ["GroundingTracking"]
