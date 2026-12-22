"""Predict object centers and stream detections from video."""

from __future__ import annotations

import math
import os

import cv2
import numpy as np

from core.cancellation import raise_if_tracking_interrupted
from core.tracking_progress import tracking_diagnostics_enabled
from core.video_io import video_capture
from tools.interactive.behaveagent_pose.core import (
    _clean_object_bbox,
    _crop_from_center_size,
    _nms_topk_centers,
    _observation_center,
    _resize_frame,
    torch,
)
from tools.interactive.behaveagent_pose.detector_training import DetectorTrainingMixin


class BehaveAgentDetectorMixin(DetectorTrainingMixin):
    def _raw_detection_limit(self, max_objects: int) -> int:
        final_count = max(1, int(max_objects))
        if final_count <= 1:
            return final_count
        by_multiplier = int(math.ceil(float(final_count) * max(1.0, float(self.raw_detection_multiplier))))
        by_extra = final_count + max(0, int(self.raw_detection_extra))
        cap = max(final_count, int(self.raw_detection_cap))
        return int(min(cap, max(final_count, by_multiplier, by_extra)))

    def _suppress_near_duplicate_detector_detections(
        self,
        detections: list[dict],
        max_objects: int,
    ) -> list[dict]:
        return self._cap_detector_detections_to_max(detections, max_objects)

    def _cap_detector_detections_to_max(self, detections: list[dict], max_objects: int) -> list[dict]:
        limit = max(0, int(max_objects))
        if (
            not bool(getattr(self, "detector_candidate_cap_to_max", True))
            or limit <= 0
            or len(detections) <= limit
        ):
            return detections
        ranked = sorted(
            enumerate(detections),
            key=lambda item: (
                float(item[1].get("score", 0.0)),
                float(item[1].get("center_score", 0.0)),
            ),
            reverse=True,
        )
        keep_indices = sorted(int(idx) for idx, _ in ranked[:limit])
        suppressed = len(detections) - len(keep_indices)
        if suppressed > 0:
            diag = getattr(self, "_multiobject_tracking_diag", None)
            if isinstance(diag, dict):
                diag["detector_candidate_cap_suppressed"] = int(
                    diag.get("detector_candidate_cap_suppressed", 0)
                ) + int(suppressed)
        return [detections[idx] for idx in keep_indices]

    def _center_is_duplicate(self, center: np.ndarray, accepted_centers: list[np.ndarray]) -> bool:
        threshold = self._duplicate_track_distance_px()
        if threshold <= 0 or not accepted_centers:
            return False
        arr = np.asarray(center, dtype=np.float32)
        if arr.shape != (2,) or np.isnan(arr).any():
            return False
        return any(float(np.linalg.norm(arr - prev)) < threshold for prev in accepted_centers)

    def _anchor_proximity_limit_px(self, frame_delta: int) -> float:
        delta = max(1, int(abs(frame_delta)))
        limit = max(
            float(getattr(self, "anchor_proximity_floor_px", 35.0)),
            self._match_gate_px() * float(getattr(self, "anchor_proximity_multiplier", 2.0)) * float(delta),
        )
        cap_px = float(getattr(self, "anchor_proximity_cap_px", 100.0))
        if cap_px > 0:
            limit = min(limit, cap_px)
        return float(limit)

    def _nms_distance_heatmap_px(self, frame_h: int, frame_w: int, heatmap_w: int) -> float:
        raw_nms = self._active_nms_min_distance_raw_px
        if raw_nms is None:
            raw_nms = (
                self.nms_min_distance_px
                * max(float(frame_h), float(frame_w))
                / max(float(self.input_size), 1.0)
            )
        return max(1.0, float(raw_nms) * float(heatmap_w) / max(float(max(frame_h, frame_w)), 1.0))

    def _raw_candidate_nms_distance_heatmap_px(self, frame_h: int, frame_w: int, heatmap_w: int) -> float:
        base = self._nms_distance_heatmap_px(frame_h, frame_w, heatmap_w)
        raw_floor = max(0.0, float(getattr(self, "raw_candidate_nms_floor_px", 8.0)))
        heatmap_floor = raw_floor * float(heatmap_w) / max(float(max(frame_h, frame_w)), 1.0)
        return max(
            1.0, max(heatmap_floor, base * max(0.0, float(getattr(self, "raw_candidate_nms_frac", 0.5))))
        )

    @staticmethod
    def _decode_specific_frames(video_path: str, indices: list[int]) -> dict[int, np.ndarray]:
        frames: dict[int, np.ndarray] = {}
        if not indices:
            return frames
        wanted = sorted(set(int(i) for i in indices if int(i) >= 0))
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return frames
            for idx in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok:
                    frames[idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frames

    def _maybe_batch_crop_logits(self, frame_rgb: np.ndarray, geoms: list):
        """Return (logits, visibility) pairs in crop order, or None to use per-crop inference.

        BEHAVEAGENT_POSE_BATCH_CROP_POSE enables batching for multiple crops
        when a pose model supplies the keypoints.
        """
        if not bool(getattr(self, "batch_crop_pose_enabled", False)) or self._pose_model is None:
            return None
        if (
            bool(
                getattr(
                    self, "_single_keypoint_detector_center_active", self.single_keypoint_uses_detector_center
                )
            )
            and int(getattr(self, "_active_num_keypoints", 999)) == 1
        ):
            return None
        run_idx = [i for i, g in enumerate(geoms) if not g.get("skip")]
        if len(run_idx) < 2:
            return None
        batch = self._batch_pose_crop_logits(
            frame_rgb,
            [geoms[i]["crop"] for i in run_idx],
            [geoms[i]["crop_center"] for i in run_idx],
        )
        out = [None] * len(geoms)
        for b, i in enumerate(run_idx):
            out[i] = batch[b]
        return out

    def _should_use_offline_fast_inference(
        self,
        *,
        anchor_coords: np.ndarray | None,
        groups: list[list[int]] | None,
    ) -> bool:
        if not bool(getattr(self, "offline_fast_inference_enabled", False)):
            return False
        if anchor_coords is not None or groups:
            return False
        if getattr(self, "_model", None) is None:
            return False
        if getattr(self, "_pose_model", None) is not None and bool(
            getattr(self, "retry_bad_pose_crop_enabled", False)
        ):
            return False
        if (
            bool(
                getattr(
                    self, "_single_keypoint_detector_center_active", self.single_keypoint_uses_detector_center
                )
            )
            and int(getattr(self, "_active_num_keypoints", 999)) == 1
        ):
            return False
        return True

    def _detector_gpu_topk_centers(
        self,
        center_probs: "torch.Tensor",
        *,
        max_objects: int,
        nms_radii_px: list[float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        b, h, w = int(center_probs.shape[0]), int(center_probs.shape[1]), int(center_probs.shape[2])
        raw_limit = max(1, int(max_objects))
        work = center_probs.float().clone()
        centers_x: list[torch.Tensor] = []
        centers_y: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        peak_idx: list[torch.Tensor] = []
        yy = torch.arange(h, device=work.device, dtype=torch.float32).view(1, h, 1)
        xx = torch.arange(w, device=work.device, dtype=torch.float32).view(1, 1, w)
        radii = torch.as_tensor(
            [max(1.0, float(v)) for v in nms_radii_px],
            device=work.device,
            dtype=torch.float32,
        ).view(b, 1, 1)
        batch_idx = torch.arange(b, device=work.device)
        local_offsets = torch.arange(-2, 3, device=work.device)
        for _rank in range(raw_limit):
            flat_scores, flat_idx = work.view(b, -1).max(dim=1)
            py = (flat_idx // w).long()
            px = (flat_idx % w).long()
            gy = py.view(b, 1, 1) + local_offsets.view(1, -1, 1)
            gx = px.view(b, 1, 1) + local_offsets.view(1, 1, -1)
            valid = (gy >= 0) & (gy < h) & (gx >= 0) & (gx < w)
            gy_clamped = gy.clamp(0, h - 1)
            gx_clamped = gx.clamp(0, w - 1)
            patch = center_probs[batch_idx.view(b, 1, 1), gy_clamped, gx_clamped].float()
            patch = torch.where(valid, patch.clamp_min(0.0), torch.zeros_like(patch))
            patch_sum = patch.sum(dim=(1, 2))
            cx = (patch * gx.float()).sum(dim=(1, 2)) / patch_sum.clamp_min(1e-9)
            cy = (patch * gy.float()).sum(dim=(1, 2)) / patch_sum.clamp_min(1e-9)
            no_mass = patch_sum <= 1e-9
            cx = torch.where(no_mass, px.float(), cx)
            cy = torch.where(no_mass, py.float(), cy)
            centers_x.append(cx)
            centers_y.append(cy)
            scores.append(flat_scores)
            peak_idx.append(flat_idx)
            suppress = ((yy - py.float().view(b, 1, 1)) ** 2 + (xx - px.float().view(b, 1, 1)) ** 2) <= (
                radii**2
            )
            active = flat_scores.view(b, 1, 1) > 1e-6
            work = work.masked_fill(suppress & active, float("-inf"))
        center_x_np = torch.stack(centers_x, dim=1).detach().float().cpu().numpy().astype(np.float32)
        center_y_np = torch.stack(centers_y, dim=1).detach().float().cpu().numpy().astype(np.float32)
        scores_np = torch.stack(scores, dim=1).detach().float().cpu().numpy().astype(np.float32)
        peak_idx_np = torch.stack(peak_idx, dim=1).detach().cpu().numpy().astype(np.int64)
        return center_x_np, center_y_np, scores_np, peak_idx_np

    def _detector_batch_candidate_outputs(
        self,
        frames_rgb: list[np.ndarray],
        max_objects: int,
        include_keypoint_heads: bool = False,
    ) -> list[dict | None]:
        """Decode the top K center candidates per frame on the GPU.

        Transfer keypoint offsets and visibility only for detector-only refinement.
        """
        if getattr(self, "_model", None) is None or torch is None or not frames_rgb:
            return [None] * len(frames_rgb)
        tensors = []
        index_map = []
        frame_shapes: list[tuple[int, int]] = []
        for idx, frame_rgb in enumerate(frames_rgb):
            if frame_rgb is None:
                continue
            frame_h, frame_w = frame_rgb.shape[:2]
            image = _resize_frame(frame_rgb, self.input_size).transpose(2, 0, 1)
            tensors.append(image)
            index_map.append(idx)
            frame_shapes.append((int(frame_h), int(frame_w)))
        out: list[dict | None] = [None] * len(frames_rgb)
        if not tensors:
            return out
        batch = torch.from_numpy(np.stack(tensors)).float().to(self.device)
        if str(getattr(self, "device", "")).startswith("cuda"):
            batch = batch.to(memory_format=torch.channels_last)
        amp_enabled = str(getattr(self, "device", "")).startswith("cuda")
        raw_limit = self._raw_detection_limit(max_objects)
        offsets_np = None
        vis_np = None
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = self._model(batch)
            center_logits = outputs[0]
            center_probs = torch.sigmoid(center_logits.float())[:, 0]
            heatmap_h = int(center_probs.shape[1])
            heatmap_w = int(center_probs.shape[2])
            nms_radii = [
                self._raw_candidate_nms_distance_heatmap_px(frame_h, frame_w, heatmap_w)
                for frame_h, frame_w in frame_shapes
            ]
            center_x_np, center_y_np, scores_np, peak_idx_np = self._detector_gpu_topk_centers(
                center_probs,
                max_objects=raw_limit,
                nms_radii_px=nms_radii,
            )
            if bool(include_keypoint_heads) and len(outputs) >= 3:
                offsets_np = outputs[1].detach().float().cpu().numpy()
                vis_np = torch.sigmoid(outputs[2].float()).detach().float().cpu().numpy()
        hm_scale_x = float(self.input_size) / max(float(heatmap_w), 1.0)
        hm_scale_y = float(self.input_size) / max(float(heatmap_h), 1.0)
        for b_idx, frame_idx in enumerate(index_map):
            frame_h, frame_w = frame_shapes[b_idx]
            candidate_infos: list[dict] = []
            for raw_rank in range(raw_limit):
                center_score = float(scores_np[b_idx, raw_rank])
                center_hm = np.asarray(
                    [center_x_np[b_idx, raw_rank], center_y_np[b_idx, raw_rank]],
                    dtype=np.float32,
                )
                if (
                    not np.isfinite(center_score)
                    or center_score < float(getattr(self, "center_min_confidence", 0.05))
                    or center_score < 1e-6
                    or np.isnan(center_hm).any()
                ):
                    continue
                flat_idx = int(peak_idx_np[b_idx, raw_rank])
                py = int(np.clip(flat_idx // max(heatmap_w, 1), 0, heatmap_h - 1))
                px = int(np.clip(flat_idx % max(heatmap_w, 1), 0, heatmap_w - 1))
                center_input = np.array(
                    [
                        (float(center_hm[0]) + 0.5) * hm_scale_x,
                        (float(center_hm[1]) + 0.5) * hm_scale_y,
                    ],
                    dtype=np.float32,
                )
                center_raw = np.array(
                    [
                        center_input[0] * float(frame_w) / max(float(self.input_size), 1.0),
                        center_input[1] * float(frame_h) / max(float(self.input_size), 1.0),
                    ],
                    dtype=np.float32,
                )
                candidate_infos.append(
                    {
                        "raw_rank": int(raw_rank),
                        "center_hm": center_hm,
                        "score": float(center_score),
                        "center_score": float(center_score),
                        "px": px,
                        "py": py,
                        "center_input": center_input,
                        "center_raw": center_raw,
                    }
                )
            out[frame_idx] = {
                "candidate_infos": candidate_infos,
                "detector_decode": "gpu_topk",
                "raw_candidate_limit": int(raw_limit),
                "raw_candidate_nms_heatmap_px": float(nms_radii[b_idx]),
                "frame_shape": (int(frame_h), int(frame_w)),
            }
            if offsets_np is not None and vis_np is not None:
                out[frame_idx]["offsets_np"] = offsets_np[b_idx]
                out[frame_idx]["vis_np"] = vis_np[b_idx]
        return out

    def _predict_frame(
        self,
        frame_rgb: np.ndarray,
        max_objects: int,
        proposal_hints: list[np.ndarray] | None = None,
        frame_idx: int = -1,
    ) -> list[dict]:
        """proposal_hints: optional list of [x, y] centers from prior-frame
        tracking proposals. When provided, the crop fed to the crop-pose model
        is centered on a blend of the matched hint and the current detection
        center, controlled by self.sticky_roi_weight. Stabilises the crop
        across frames so detector-center wobble does not propagate to keypoints.
        """
        if self._model is None:
            return []
        frame_h, frame_w = frame_rgb.shape[:2]
        image = _resize_frame(frame_rgb, self.input_size).transpose(2, 0, 1)
        tensor = torch.from_numpy(image[None]).float().to(self.device)
        amp_enabled = str(self.device).startswith("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = self._model(tensor)
            center_logits, offsets, visibility_logits = outputs[:3]
            center_prob = torch.sigmoid(center_logits)[0, 0].detach().float().cpu().numpy()
            offsets_np = offsets[0].detach().float().cpu().numpy()
            vis_np = torch.sigmoid(visibility_logits[0]).detach().float().cpu().numpy()

        valid_hints: list[np.ndarray] = []
        if proposal_hints is not None:
            for h in proposal_hints:
                if h is None:
                    continue
                arr = np.asarray(h, dtype=np.float32)
                if arr.shape == (2,) and not np.isnan(arr).any():
                    valid_hints.append(arr)

        raw_limit = self._raw_detection_limit(max_objects)
        raw_nms_px = self._raw_candidate_nms_distance_heatmap_px(frame_h, frame_w, center_prob.shape[1])
        centers_hm, scores = _nms_topk_centers(
            center_prob,
            max_objects=raw_limit,
            min_distance_px=raw_nms_px,
        )
        hm_scale_x = float(self.input_size) / max(float(center_prob.shape[1]), 1.0)
        hm_scale_y = float(self.input_size) / max(float(center_prob.shape[0]), 1.0)
        candidate_infos: list[dict] = []
        for raw_rank, (center_hm, center_score) in enumerate(zip(centers_hm, scores)):
            if np.isnan(center_hm).any():
                continue
            px = int(np.clip(round(float(center_hm[0])), 0, center_prob.shape[1] - 1))
            py = int(np.clip(round(float(center_hm[1])), 0, center_prob.shape[0] - 1))
            score = float(center_score)
            if score < self.center_min_confidence or float(center_score) < 1e-6:
                continue
            center_input = np.array(
                [
                    (float(center_hm[0]) + 0.5) * hm_scale_x,
                    (float(center_hm[1]) + 0.5) * hm_scale_y,
                ],
                dtype=np.float32,
            )
            center_raw = np.array(
                [
                    center_input[0] * float(frame_w) / max(float(self.input_size), 1.0),
                    center_input[1] * float(frame_h) / max(float(self.input_size), 1.0),
                ],
                dtype=np.float32,
            )
            candidate_infos.append(
                {
                    "raw_rank": int(raw_rank),
                    "center_hm": center_hm,
                    "score": float(score),
                    "center_score": float(center_score),
                    "px": px,
                    "py": py,
                    "center_input": center_input,
                    "center_raw": center_raw,
                }
            )
        if raw_limit > int(max_objects):
            diag = getattr(self, "_multiobject_tracking_diag", None)
            if isinstance(diag, dict):
                diag["raw_candidate_limit"] = int(raw_limit)
                diag["raw_candidate_nms_heatmap_px"] = float(raw_nms_px)
                diag["raw_candidate_nms_raw_px"] = (
                    float(raw_nms_px)
                    * max(float(max(frame_h, frame_w)), 1.0)
                    / max(float(center_prob.shape[1]), 1.0)
                )
                diag["max_candidates_seen"] = max(
                    int(diag.get("max_candidates_seen", 0)), int(len(candidate_infos))
                )
                if len(candidate_infos) > int(max_objects):
                    diag["frames_with_extra_candidates"] = (
                        int(diag.get("frames_with_extra_candidates", 0)) + 1
                    )
                    diag["extra_candidates_total"] = int(diag.get("extra_candidates_total", 0)) + int(
                        len(candidate_infos) - int(max_objects)
                    )
        hint_matches = self._assign_hints_to_centers(
            [np.asarray(info["center_raw"], dtype=np.float32) for info in candidate_infos],
            valid_hints,
        )
        detections: list[dict] = []
        default_side_raw = max(1.0, float(getattr(self, "_default_crop_side", 96.0)))
        default_size_input = (
            default_side_raw * float(self.input_size) / max(float(max(frame_h, frame_w)), 1.0)
        )
        geoms: list[dict] = []
        for det_idx, info in enumerate(candidate_infos):
            score = float(info["score"])
            px = int(info["px"])
            py = int(info["py"])
            center_input = np.asarray(info["center_input"], dtype=np.float32)
            center_raw = np.asarray(info["center_raw"], dtype=np.float32)
            bbox_source = "anchor_scale"
            pred_size_input = np.array([default_size_input, default_size_input], dtype=np.float32)
            pred_side_input = max(
                float(pred_size_input[0]),
                float(pred_size_input[1]),
                default_size_input,
            )
            side_raw = (
                pred_side_input * max(float(frame_w), float(frame_h)) / max(float(self.input_size), 1.0)
            )
            side_unclamped = max(
                float(self._default_crop_side),
                side_raw * max(1.0, float(getattr(self, "infer_crop_side_multiplier", 1.75))),
            )
            side_clamped = self._clamp_pose_crop_side(side_unclamped)
            crop_center = center_raw
            matched_hint, hint_motion_px = (
                hint_matches[det_idx] if det_idx < len(hint_matches) else (None, 0.0)
            )
            if matched_hint is not None and self.sticky_roi_weight > 0.0:
                w = float(self.sticky_roi_weight)
                if getattr(self, "sticky_roi_motion_decay", True):
                    w *= max(0.0, 1.0 - float(hint_motion_px) / max(1.0, float(self._match_gate_px())))
                crop_center = (w * matched_hint + (1.0 - w) * center_raw).astype(np.float32)
            side_raw, crop_match_diag = self._match_inference_crop_side_to_training(
                side_clamped, motion_px=hint_motion_px
            )
            crop_center_unoffset = crop_center.astype(np.float32, copy=True)
            crop_center = self._apply_pose_crop_center_offset(crop_center, frame_h, frame_w)
            crop_offset = crop_center - crop_center_unoffset
            if crop_match_diag.get("capped"):
                self._infer_crop_scale_match_count = (
                    int(getattr(self, "_infer_crop_scale_match_count", 0)) + 1
                )
                self._infer_crop_scale_match_raw_sum = float(
                    getattr(self, "_infer_crop_scale_match_raw_sum", 0.0)
                ) + float(side_clamped)
                self._infer_crop_scale_match_out_sum = float(
                    getattr(self, "_infer_crop_scale_match_out_sum", 0.0)
                ) + float(side_raw)
            crop = _crop_from_center_size(crop_center, side_raw, frame_h, frame_w)
            geoms.append(
                {
                    "score": score,
                    "px": px,
                    "py": py,
                    "center_input": center_input,
                    "center_raw": center_raw,
                    "side_raw": side_raw,
                    "side_unclamped": side_unclamped,
                    "side_clamped": side_clamped,
                    "crop_center": crop_center,
                    "crop_offset": crop_offset,
                    "hint_motion_px": hint_motion_px,
                    "matched_hint": matched_hint,
                    "bbox_source": bbox_source,
                    "crop": crop,
                }
            )
        precomputed_crop_logits = self._maybe_batch_crop_logits(frame_rgb, geoms)
        for det_idx, info in enumerate(candidate_infos):
            g = geoms[det_idx]
            score = g["score"]
            px = g["px"]
            py = g["py"]
            center_input = g["center_input"]
            center_raw = g["center_raw"]
            side_raw = g["side_raw"]
            side_unclamped = g["side_unclamped"]
            side_clamped = g["side_clamped"]
            crop_center = g["crop_center"]
            crop_offset = g["crop_offset"]
            hint_motion_px = g["hint_motion_px"]
            matched_hint = g["matched_hint"]
            bbox_source = g["bbox_source"]
            crop = g["crop"]
            candidates: list[np.ndarray] = []
            if (
                bool(
                    getattr(
                        self,
                        "_single_keypoint_detector_center_active",
                        self.single_keypoint_uses_detector_center,
                    )
                )
                and int(getattr(self, "_active_num_keypoints", vis_np.shape[0])) == 1
            ):
                kp = center_raw.reshape(1, 2).astype(np.float32)
                vis = float(vis_np[0, py, px]) if vis_np.shape[0] > 0 else 1.0
                conf = np.array([math.sqrt(max(0.0, float(score)) * max(0.0, vis))], dtype=np.float32)
            elif self._pose_model is not None:
                pose_result = self._predict_pose_crop(
                    frame_rgb,
                    crop,
                    debug_stage="infer",
                    frame_idx=frame_idx,
                    center_xy=crop_center,
                    details=(
                        f"det={det_idx} center_score={float(score):.3f} "
                        f"crop_side={float(side_raw):.1f} raw_side={float(side_unclamped):.1f} "
                        f"clamped={float(side_clamped):.1f} motion={float(hint_motion_px):.1f} "
                        f"crop_offset=({float(crop_offset[0]):.1f},{float(crop_offset[1]):.1f})"
                    ),
                    return_candidates=True,
                    precomputed_logits=(
                        precomputed_crop_logits[det_idx][0]
                        if precomputed_crop_logits and precomputed_crop_logits[det_idx]
                        else None
                    ),
                    precomputed_visibility_logits=(
                        precomputed_crop_logits[det_idx][1]
                        if precomputed_crop_logits and precomputed_crop_logits[det_idx]
                        else None
                    ),
                )
                if len(pose_result) == 3:
                    kp, conf, candidates = pose_result
                else:
                    kp, conf = pose_result
                    candidates = []
                conf = conf.astype(np.float32)
                first_quality = self._pose_crop_quality(kp, conf, crop, candidates)
                # Retrying because a keypoint is merely *missing* rarely recovers it
                # on hard/low-contrast crops. Edge/low-quality retries are the ones
                # that pay off by re-centering a crop whose keypoints fell near an edge.
                retry_on_missing = bool(getattr(self, "retry_pose_crop_on_missing", True))
                should_retry = bool(getattr(self, "retry_bad_pose_crop_enabled", True)) and (
                    (retry_on_missing and int(first_quality.get("missing", 0)) > 0)
                    or int(first_quality.get("edge_count", 0)) > 0
                    or bool(first_quality.get("low_quality", False))
                )
                if should_retry:
                    self._pose_crop_retry_candidate_count = (
                        int(getattr(self, "_pose_crop_retry_candidate_count", 0)) + 1
                    )
                    if not self._allow_pose_crop_retry_probe():
                        self._pose_crop_retry_skipped_count = (
                            int(getattr(self, "_pose_crop_retry_skipped_count", 0)) + 1
                        )
                        should_retry = False
                if should_retry:
                    retry_side = min(
                        float(max(frame_h, frame_w)),
                        max(
                            float(side_raw)
                            * max(1.0, float(getattr(self, "retry_bad_pose_crop_expand", 1.35))),
                            float(side_raw) + 16.0,
                        ),
                    )
                    if retry_side > float(side_raw) + 1.0:
                        retry_center = self._pose_crop_retry_center(
                            crop_center,
                            kp,
                            conf,
                            crop,
                            frame_h,
                            frame_w,
                        )
                        retry_crop = _crop_from_center_size(retry_center, retry_side, frame_h, frame_w)
                        self._pose_crop_retry_count = int(getattr(self, "_pose_crop_retry_count", 0)) + 1
                        retry_result = self._predict_pose_crop(
                            frame_rgb,
                            retry_crop,
                            debug_stage="infer",
                            frame_idx=frame_idx,
                            center_xy=retry_center,
                            details=(
                                f"retry=1 det={det_idx} reason="
                                f"missing:{int(first_quality.get('missing', 0))},"
                                f"edge:{int(first_quality.get('edge_count', 0))},"
                                f"lowq:{int(bool(first_quality.get('low_quality', False)))} "
                                f"crop_side={float(retry_side):.1f} first_side={float(side_raw):.1f}"
                            ),
                            return_candidates=True,
                        )
                        if len(retry_result) == 3:
                            retry_kp, retry_conf, retry_candidates = retry_result
                        else:
                            retry_kp, retry_conf = retry_result
                            retry_candidates = []
                        retry_conf = retry_conf.astype(np.float32)
                        retry_quality = self._pose_crop_quality(
                            retry_kp, retry_conf, retry_crop, retry_candidates
                        )
                        score_gain = float(retry_quality.get("score", 0.0)) - float(
                            first_quality.get("score", 0.0)
                        )
                        accept_retry = (
                            int(retry_quality.get("missing", 0)) < int(first_quality.get("missing", 0))
                            or (
                                int(retry_quality.get("edge_count", 0))
                                < int(first_quality.get("edge_count", 0))
                                and int(retry_quality.get("missing", 0))
                                <= int(first_quality.get("missing", 0))
                            )
                            or (
                                bool(first_quality.get("low_quality", False))
                                and not bool(retry_quality.get("low_quality", False))
                                and int(retry_quality.get("missing", 0))
                                <= int(first_quality.get("missing", 0))
                            )
                            or score_gain >= float(getattr(self, "retry_bad_pose_crop_min_score_gain", 0.10))
                        )
                        if accept_retry:
                            kp, conf, candidates = retry_kp, retry_conf, retry_candidates
                            self._pose_crop_retry_accept_count = (
                                int(getattr(self, "_pose_crop_retry_accept_count", 0)) + 1
                            )
                kp[conf < self.keypoint_min_confidence] = np.nan
            else:
                kp = np.full((vis_np.shape[0], 2), np.nan, dtype=np.float32)
                conf = np.zeros(vis_np.shape[0], dtype=np.float32)
                for k in range(vis_np.shape[0]):
                    ox = offsets_np[k * 2, py, px]
                    oy = offsets_np[k * 2 + 1, py, px]
                    p_input = center_input + np.array([ox, oy], dtype=np.float32)
                    kp[k, 0] = p_input[0] * float(frame_w) / max(float(self.input_size), 1.0)
                    kp[k, 1] = p_input[1] * float(frame_h) / max(float(self.input_size), 1.0)
                    conf[k] = float(vis_np[k, py, px])
                    if conf[k] < self.keypoint_min_confidence:
                        kp[k] = np.nan
            det = {
                "keypoints": kp,
                "confidence": conf,
                "center": center_raw,
                "score": float(score),
                "center_score": float(info.get("center_score", score)),
                "raw_rank": int(info.get("raw_rank", det_idx)),
                "hint_distance_px": float(hint_motion_px),
                "hinted": bool(matched_hint is not None),
                "bbox_source": bbox_source,
            }
            if candidates:
                det["keypoint_candidates"] = candidates
            detections.append(det)
        detections = self._suppress_near_duplicate_detector_detections(detections, max_objects)
        self._save_debug_detector_heatmap_image(
            frame_rgb,
            center_prob,
            detections,
            candidate_infos,
            frame_idx,
            max_objects,
        )
        return detections

    def _fit_anchor_gates(
        self,
        coords: np.ndarray,
        groups: list[list[int]],
        frame_shape: tuple[int, int],
        object_boxes: np.ndarray | None,
    ) -> None:
        self._active_track_max_step_px, self._motion_gate_diag = self._estimate_anchor_motion_gate(
            coords, groups
        )
        if self._motion_gate_diag.get("enabled"):
            self._log(
                "anchor motion gate: "
                f"{self._active_track_max_step_px:.1f}px/frame "
                f"(configured={self.track_max_step_px:.1f}, "
                f"anchor_p95={self._motion_gate_diag.get('speed_px_per_frame_p95', 0.0):.2f})"
            )
        self._active_nms_min_distance_raw_px, self._nms_diag = self._estimate_anchor_nms_distance(
            coords,
            groups,
            frame_shape,
            object_boxes=object_boxes,
        )
        if self._nms_diag.get("enabled"):
            self._log(
                "anchor NMS distance: "
                f"{self._nms_diag.get('active_raw_px', 0.0):.1f}px raw "
                f"(anchor_sep_p05={self._nms_diag.get('separation_px_p05', 0.0):.1f})"
            )

    def _estimate_anchor_motion_gate(
        self,
        coords: np.ndarray,
        groups: list[list[int]],
    ) -> tuple[float, dict]:
        configured = float(self.track_max_step_px)
        diag: dict = {
            "enabled": False,
            "configured_px": configured,
            "active_px": configured,
            "samples": 0,
        }
        if configured <= 0 or coords.ndim != 3 or not groups:
            return configured, diag

        observations: list[tuple[int, np.ndarray]] = []
        for frame_idx in range(coords.shape[0]):
            centers: list[np.ndarray] = []
            for group_idx, group in enumerate(groups):
                center = self._target_center_for_anchor_group(coords[frame_idx], group_idx, group)
                if not np.isnan(center).any():
                    centers.append(center.astype(np.float32))
            if centers:
                observations.append((int(frame_idx), np.stack(centers).astype(np.float32)))
        if len(observations) < 2:
            return configured, diag

        speeds: list[float] = []
        prev_frame, prev_centers = observations[0]
        for frame_idx, centers in observations[1:]:
            gap = max(1, int(frame_idx - prev_frame))
            diff = prev_centers[:, None, :] - centers[None, :, :]
            cost = np.linalg.norm(diff, axis=-1)
            for row, col in self._linear_assignment(cost):
                val = float(cost[int(row), int(col)]) / float(gap)
                if np.isfinite(val):
                    speeds.append(val)
            prev_frame, prev_centers = frame_idx, centers

        if not speeds:
            return configured, diag

        speed_arr = np.asarray(speeds, dtype=np.float32)
        p50 = float(np.percentile(speed_arr, 50))
        p90 = float(np.percentile(speed_arr, 90))
        p95 = float(np.percentile(speed_arr, 95))
        p99 = float(np.percentile(speed_arr, 99))
        multiplier = float(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_MOTION_GATE_MULTIPLIER", "4.0"))
        floor_px = float(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_MOTION_GATE_FLOOR_PX", "20.0"))
        cap_px = float(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_MOTION_GATE_CAP_PX", "80.0"))
        proposed = max(floor_px, p95 * multiplier)
        active = min(configured, max(1.0, min(cap_px, proposed)))
        diag = {
            "enabled": True,
            "configured_px": configured,
            "active_px": float(active),
            "samples": int(speed_arr.size),
            "anchor_frames": int(len(observations)),
            "speed_px_per_frame_p50": p50,
            "speed_px_per_frame_p90": p90,
            "speed_px_per_frame_p95": p95,
            "speed_px_per_frame_p99": p99,
            "multiplier": multiplier,
            "floor_px": floor_px,
            "cap_px": cap_px,
        }
        return float(active), diag

    def _object_box_center_size_for_group(
        self,
        object_boxes_frame: np.ndarray | None,
        group_idx: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if object_boxes_frame is None:
            return (
                np.array([np.nan, np.nan], dtype=np.float32),
                np.array([np.nan, np.nan], dtype=np.float32),
            )
        try:
            boxes = np.asarray(object_boxes_frame, dtype=np.float32)
            if boxes.ndim != 2 or boxes.shape[1] != 4 or int(group_idx) >= boxes.shape[0]:
                return (
                    np.array([np.nan, np.nan], dtype=np.float32),
                    np.array([np.nan, np.nan], dtype=np.float32),
                )
            bbox = _clean_object_bbox(boxes[int(group_idx)])
            if bbox is None:
                return (
                    np.array([np.nan, np.nan], dtype=np.float32),
                    np.array([np.nan, np.nan], dtype=np.float32),
                )
            center = np.array(
                [(float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5],
                dtype=np.float32,
            )
            size = np.array([float(bbox[2] - bbox[0]), float(bbox[3] - bbox[1])], dtype=np.float32)
            return center, size
        except Exception:
            return (
                np.array([np.nan, np.nan], dtype=np.float32),
                np.array([np.nan, np.nan], dtype=np.float32),
            )

    def _anchor_centers_for_frame(
        self,
        anchor_frame: np.ndarray,
        groups: list[list[int]],
        object_boxes_frame: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        centers: list[np.ndarray] = []
        for group_idx, group in enumerate(groups):
            center, _ = self._object_box_center_size_for_group(object_boxes_frame, group_idx)
            if np.isnan(center).any():
                center = self._target_center_for_anchor_group(anchor_frame, group_idx, group)
            if not np.isnan(center).any():
                centers.append(center.astype(np.float32))
        return centers

    def _estimate_anchor_nms_distance(
        self,
        coords: np.ndarray,
        groups: list[list[int]],
        frame_shape: tuple[int, int],
        object_boxes: np.ndarray | None = None,
    ) -> tuple[float | None, dict]:
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        default_raw = (
            float(self.nms_min_distance_px)
            * max(float(frame_h), float(frame_w))
            / max(float(self.input_size), 1.0)
        )
        diag: dict = {
            "enabled": False,
            "configured_input_px": float(self.nms_min_distance_px),
            "default_raw_px": float(default_raw),
            "active_raw_px": None,
            "samples": 0,
        }
        if coords.ndim != 3 or len(groups) < 2:
            return None, diag

        separations: list[float] = []
        for frame_idx in range(coords.shape[0]):
            box_frame = (
                object_boxes[frame_idx]
                if object_boxes is not None and frame_idx < object_boxes.shape[0]
                else None
            )
            centers = self._anchor_centers_for_frame(coords[frame_idx], groups, box_frame)
            if len(centers) < 2:
                continue
            for i in range(len(centers)):
                for j in range(i + 1, len(centers)):
                    dist = float(np.linalg.norm(centers[i] - centers[j]))
                    if np.isfinite(dist) and dist > 0:
                        separations.append(dist)
        if not separations:
            return None, diag

        sep = np.asarray(separations, dtype=np.float32)
        p05 = float(np.percentile(sep, 5))
        p50 = float(np.percentile(sep, 50))
        multiplier = float(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_NMS_SEPARATION_FRAC", "0.35"))
        max_frac = float(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_NMS_MAX_SEPARATION_FRAC", "0.65"))
        absolute_cap = float(os.environ.get("BEHAVEAGENT_POSE_ANCHOR_NMS_CAP_PX", "160.0"))
        proposed = max(1.0, max(default_raw, p05 * multiplier))
        active = min(proposed, max(1.0, p05 * max_frac), max(1.0, absolute_cap))
        diag = {
            "enabled": True,
            "configured_input_px": float(self.nms_min_distance_px),
            "default_raw_px": float(default_raw),
            "active_raw_px": float(active),
            "samples": int(sep.size),
            "separation_px_p05": p05,
            "separation_px_p50": p50,
            "separation_frac": multiplier,
            "max_separation_frac": max_frac,
            "absolute_cap_px": absolute_cap,
        }
        return float(active), diag

    def _apply_anchor_centers_to_proposals(
        self,
        anchor_centers: list[np.ndarray],
        proposal_centers: np.ndarray,
        proposal_velocity: np.ndarray,
        proposal_active: np.ndarray,
        proposal_gap: np.ndarray,
    ) -> int:
        valid_centers = [
            np.asarray(center, dtype=np.float32)
            for center in anchor_centers
            if np.asarray(center).shape == (2,) and not np.isnan(np.asarray(center, dtype=np.float32)).any()
        ]
        if not valid_centers:
            return 0
        centers = np.stack(valid_centers).astype(np.float32)
        assigned_anchor_rows: set[int] = set()
        resets = 0

        active_slots = np.where(proposal_active)[0]
        if active_slots.size:
            cost = np.full((len(active_slots), len(centers)), 1e9, dtype=np.float64)
            for row, slot in enumerate(active_slots):
                pred = proposal_centers[slot] + proposal_velocity[slot]
                for col, center in enumerate(centers):
                    cost[row, col] = float(np.linalg.norm(pred - center))
            for row, col in self._linear_assignment(cost):
                slot = int(active_slots[int(row)])
                anchor_row = int(col)
                proposal_centers[slot] = centers[anchor_row]
                proposal_velocity[slot] = 0.0
                proposal_gap[slot] = 0
                proposal_active[slot] = True
                assigned_anchor_rows.add(anchor_row)
                resets += 1

        for anchor_row, center in enumerate(centers):
            if anchor_row in assigned_anchor_rows:
                continue
            free = np.where(~proposal_active)[0]
            if free.size == 0:
                break
            slot = int(free[0])
            proposal_centers[slot] = center
            proposal_velocity[slot] = 0.0
            proposal_gap[slot] = 0
            proposal_active[slot] = True
            resets += 1

        return resets

    def _offline_fast_frame_geometries(
        self,
        frame_rgb: np.ndarray,
        max_objects: int,
        *,
        frame_idx: int,
        detector_output: dict | None = None,
    ) -> dict:
        if self._model is None:
            return {
                "candidate_infos": [],
                "geoms": [],
                "center_prob": None,
                "vis_np": None,
                "offsets_np": None,
            }
        frame_h, frame_w = frame_rgb.shape[:2]
        if detector_output is None:
            detector_output = self._detector_batch_candidate_outputs([frame_rgb], max_objects=max_objects)[0]
        if detector_output is None:
            return {
                "candidate_infos": [],
                "geoms": [],
                "center_prob": None,
                "vis_np": None,
                "offsets_np": None,
            }
        center_prob = detector_output.get("center_prob")
        offsets_np = detector_output.get("offsets_np")
        vis_np = detector_output.get("vis_np")
        candidate_infos: list[dict] = list(detector_output.get("candidate_infos") or [])
        if not candidate_infos and center_prob is not None:
            center_prob = np.asarray(center_prob, dtype=np.float32)
            offsets_np = None if offsets_np is None else np.asarray(offsets_np, dtype=np.float32)
            vis_np = None if vis_np is None else np.asarray(vis_np, dtype=np.float32)
            raw_limit = self._raw_detection_limit(max_objects)
            raw_nms_px = self._raw_candidate_nms_distance_heatmap_px(frame_h, frame_w, center_prob.shape[1])
            centers_hm, scores = _nms_topk_centers(
                center_prob, max_objects=raw_limit, min_distance_px=raw_nms_px
            )
            hm_scale_x = float(self.input_size) / max(float(center_prob.shape[1]), 1.0)
            hm_scale_y = float(self.input_size) / max(float(center_prob.shape[0]), 1.0)
            for raw_rank, (center_hm, center_score) in enumerate(zip(centers_hm, scores)):
                if np.isnan(center_hm).any():
                    continue
                px = int(np.clip(round(float(center_hm[0])), 0, center_prob.shape[1] - 1))
                py = int(np.clip(round(float(center_hm[1])), 0, center_prob.shape[0] - 1))
                score = float(center_score)
                if score < self.center_min_confidence or float(center_score) < 1e-6:
                    continue
                center_input = np.array(
                    [
                        (float(center_hm[0]) + 0.5) * hm_scale_x,
                        (float(center_hm[1]) + 0.5) * hm_scale_y,
                    ],
                    dtype=np.float32,
                )
                center_raw = np.array(
                    [
                        center_input[0] * float(frame_w) / max(float(self.input_size), 1.0),
                        center_input[1] * float(frame_h) / max(float(self.input_size), 1.0),
                    ],
                    dtype=np.float32,
                )
                candidate_infos.append(
                    {
                        "raw_rank": int(raw_rank),
                        "center_hm": center_hm,
                        "score": float(score),
                        "center_score": float(center_score),
                        "px": px,
                        "py": py,
                        "center_input": center_input,
                        "center_raw": center_raw,
                    }
                )
        default_side_raw = max(1.0, float(getattr(self, "_default_crop_side", 96.0)))
        default_size_input = (
            default_side_raw * float(self.input_size) / max(float(max(frame_h, frame_w)), 1.0)
        )
        geoms: list[dict] = []
        for info in candidate_infos:
            score = float(info["score"])
            center_raw = np.asarray(info["center_raw"], dtype=np.float32)
            side_raw = (
                default_size_input * max(float(frame_w), float(frame_h)) / max(float(self.input_size), 1.0)
            )
            side_unclamped = max(
                float(self._default_crop_side),
                side_raw * max(1.0, float(getattr(self, "infer_crop_side_multiplier", 1.75))),
            )
            side_clamped = self._clamp_pose_crop_side(side_unclamped)
            crop_center = center_raw.astype(np.float32, copy=True)
            side_raw, crop_match_diag = self._match_inference_crop_side_to_training(
                side_clamped, motion_px=0.0
            )
            crop_center_unoffset = crop_center.astype(np.float32, copy=True)
            crop_center = self._apply_pose_crop_center_offset(crop_center, frame_h, frame_w)
            crop_offset = crop_center - crop_center_unoffset
            if crop_match_diag.get("capped"):
                self._infer_crop_scale_match_count = (
                    int(getattr(self, "_infer_crop_scale_match_count", 0)) + 1
                )
                self._infer_crop_scale_match_raw_sum = float(
                    getattr(self, "_infer_crop_scale_match_raw_sum", 0.0)
                ) + float(side_clamped)
                self._infer_crop_scale_match_out_sum = float(
                    getattr(self, "_infer_crop_scale_match_out_sum", 0.0)
                ) + float(side_raw)
            geoms.append(
                {
                    "score": score,
                    "px": int(info["px"]),
                    "py": int(info["py"]),
                    "center_input": np.asarray(info["center_input"], dtype=np.float32),
                    "center_raw": center_raw,
                    "side_raw": side_raw,
                    "side_unclamped": side_unclamped,
                    "side_clamped": side_clamped,
                    "crop_center": crop_center,
                    "crop_offset": crop_offset,
                    "hint_motion_px": 0.0,
                    "matched_hint": None,
                    "bbox_source": "offline_fast_detector_center",
                    "crop": _crop_from_center_size(crop_center, side_raw, frame_h, frame_w),
                }
            )
        return {
            "candidate_infos": candidate_infos,
            "geoms": geoms,
            "center_prob": center_prob,
            "vis_np": vis_np,
            "offsets_np": offsets_np,
            "detector_decode": str(detector_output.get("detector_decode", "cpu_heatmap_nms")),
            "frame_shape": (int(frame_h), int(frame_w)),
        }

    def _offline_fast_finalize_frame(
        self,
        frame_rgb: np.ndarray,
        decoded: dict,
        max_objects: int,
        *,
        frame_idx: int,
    ) -> list[dict]:
        candidate_infos = list(decoded.get("candidate_infos") or [])
        geoms = list(decoded.get("geoms") or [])
        offsets_np = decoded.get("offsets_np")
        vis_np = decoded.get("vis_np")
        frame_h, frame_w = frame_rgb.shape[:2]
        detections: list[dict] = []
        for det_idx, info in enumerate(candidate_infos):
            if det_idx >= len(geoms):
                continue
            g = geoms[det_idx]
            score = float(g["score"])
            pose_result = g.get("pose_result")
            if pose_result is None:
                kp = np.empty((0, 2), dtype=np.float32)
                conf = np.empty((0,), dtype=np.float32)
                if offsets_np is not None and vis_np is not None:
                    offsets_arr = np.asarray(offsets_np, dtype=np.float32)
                    vis_arr = np.asarray(vis_np, dtype=np.float32)
                    if (
                        offsets_arr.ndim == 3
                        and vis_arr.ndim == 3
                        and offsets_arr.shape[0] >= vis_arr.shape[0] * 2
                    ):
                        px = int(np.clip(int(info.get("px", 0)), 0, vis_arr.shape[2] - 1))
                        py = int(np.clip(int(info.get("py", 0)), 0, vis_arr.shape[1] - 1))
                        center_input = np.asarray(
                            info.get("center_input", g.get("center_raw")), dtype=np.float32
                        )
                        kp = np.full((vis_arr.shape[0], 2), np.nan, dtype=np.float32)
                        conf = np.zeros(vis_arr.shape[0], dtype=np.float32)
                        for k in range(vis_arr.shape[0]):
                            ox = float(offsets_arr[k * 2, py, px])
                            oy = float(offsets_arr[k * 2 + 1, py, px])
                            p_input = center_input + np.array([ox, oy], dtype=np.float32)
                            kp[k, 0] = p_input[0] * float(frame_w) / max(float(self.input_size), 1.0)
                            kp[k, 1] = p_input[1] * float(frame_h) / max(float(self.input_size), 1.0)
                            conf[k] = float(vis_arr[k, py, px])
                            if conf[k] < self.keypoint_min_confidence:
                                kp[k] = np.nan
                candidates = []
            elif len(pose_result) == 3:
                kp, conf, candidates = pose_result
            else:
                kp, conf = pose_result
                candidates = []
            kp = np.asarray(kp, dtype=np.float32)
            conf = np.asarray(conf, dtype=np.float32)
            if conf.size:
                kp[conf < self.keypoint_min_confidence] = np.nan
            det = {
                "keypoints": kp,
                "confidence": conf,
                "center": np.asarray(g["center_raw"], dtype=np.float32),
                "score": float(score),
                "center_score": float(info.get("center_score", score)),
                "raw_rank": int(info.get("raw_rank", det_idx)),
                "hint_distance_px": 0.0,
                "hinted": False,
                "bbox_source": str(g.get("bbox_source", "offline_fast_detector_center")),
            }
            if candidates:
                det["keypoint_candidates"] = candidates
            detections.append(det)
        detections = self._suppress_near_duplicate_detector_detections(detections, max_objects)
        center_prob = decoded.get("center_prob")
        if center_prob is not None:
            self._save_debug_detector_heatmap_image(
                frame_rgb,
                center_prob,
                detections,
                candidate_infos,
                frame_idx,
                max_objects,
            )
        return detections

    def _predict_frames_offline_fast_batch(
        self,
        frames_rgb: list[np.ndarray],
        max_objects: int,
        detector_outputs: list[dict | None],
        *,
        start_frame_idx: int,
        frame_indices: list[int] | None = None,
    ) -> tuple[list[list[dict]], dict]:
        decoded_frames: list[dict] = []
        crop_jobs: list[dict] = []
        for local_idx, frame_rgb in enumerate(frames_rgb):
            frame_idx = (
                int(frame_indices[local_idx])
                if frame_indices is not None
                else int(start_frame_idx + local_idx)
            )
            decoded = self._offline_fast_frame_geometries(
                frame_rgb,
                max_objects,
                frame_idx=frame_idx,
                detector_output=detector_outputs[local_idx] if local_idx < len(detector_outputs) else None,
            )
            decoded_frames.append(decoded)
            for det_idx, geom in enumerate(decoded.get("geoms") or []):
                if self._pose_model is None:
                    continue
                job = {
                    "frame_rgb": frame_rgb,
                    "crop": geom["crop"],
                    "center_xy": geom["crop_center"],
                    "debug_stage": "infer",
                    "frame_idx": frame_idx,
                    "det_idx": int(det_idx),
                    "details": (
                        f"offline_fast=1 det={det_idx} center_score={float(geom['score']):.3f} "
                        f"crop_side={float(geom['side_raw']):.1f} raw_side={float(geom['side_unclamped']):.1f} "
                        f"clamped={float(geom['side_clamped']):.1f}"
                    ),
                }
                geom["pose_job"] = job
                crop_jobs.append(job)
        batch_diag = self._run_offline_fast_pose_crop_jobs(
            crop_jobs,
            int(getattr(self, "offline_fast_crop_batch_size", 128) or 128),
        )
        for decoded in decoded_frames:
            for geom in decoded.get("geoms") or []:
                job = geom.get("pose_job")
                if job is not None:
                    geom["pose_result"] = job.get("pose_result")
        detections = []
        for local_idx, (frame_rgb, decoded) in enumerate(zip(frames_rgb, decoded_frames)):
            frame_idx = (
                int(frame_indices[local_idx])
                if frame_indices is not None
                else int(start_frame_idx + local_idx)
            )
            detections.append(
                self._offline_fast_finalize_frame(frame_rgb, decoded, max_objects, frame_idx=frame_idx)
            )
        return detections, batch_diag

    def _stream_detections_offline_fast(
        self,
        video_path: str,
        total_frames: int,
        max_objects: int,
        inference_stride: int = 1,
    ) -> list[list[dict]]:
        detections: list[list[dict]] = [[] for _ in range(total_frames)]
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return detections
            try:
                from tqdm import tqdm as _tqdm
            except Exception:
                _tqdm = None
            frame_batch_size = max(1, int(getattr(self, "offline_fast_frame_batch_size", 128) or 128))
            detector_batch_size = max(1, int(getattr(self, "offline_fast_detector_batch_size", 32) or 32))
            predicted_frame_indices: list[int] = []
            detector_batches = 0
            detector_batched_frames = 0
            crop_batches = 0
            crop_jobs = 0
            valid_crop_jobs = 0
            block_count = 0
            stride = max(1, int(inference_stride or 1))
            include_keypoint_heads = getattr(self, "_pose_model", None) is None
            iterator = range(0, int(total_frames), frame_batch_size)
            if _tqdm is not None:
                iterator = _tqdm(
                    iterator,
                    desc="[BehaveAgentPoseTracker] offline-fast inference",
                    unit="batch",
                    leave=False,
                    disable=not tracking_diagnostics_enabled(),
                )
            for block_start in iterator:
                raise_if_tracking_interrupted(os.path.basename(video_path))
                frames: list[np.ndarray] = []
                frame_indices: list[int] = []
                frames_read = 0
                while frames_read < frame_batch_size and (block_start + frames_read) < int(total_frames):
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    frame_idx = int(block_start + frames_read)
                    frames_read += 1
                    if frame_idx % stride != 0:
                        continue
                    frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
                    frame_indices.append(frame_idx)
                if frames_read <= 0:
                    break
                current = min(int(block_start + frames_read), int(total_frames))
                if not frames:
                    emit = getattr(self, "_emit_ui_progress", None)
                    if callable(emit):
                        emit(
                            "inference",
                            video=os.path.basename(video_path),
                            current=int(current),
                            total=int(total_frames),
                            skippable=True,
                        )
                    continue
                detector_outputs: list[dict | None] = []
                for det_start in range(0, len(frames), detector_batch_size):
                    det_frames = frames[det_start : det_start + detector_batch_size]
                    detector_outputs.extend(
                        self._detector_batch_candidate_outputs(
                            det_frames,
                            max_objects=max_objects,
                            include_keypoint_heads=include_keypoint_heads,
                        )
                    )
                    detector_batches += 1
                    detector_batched_frames += len(det_frames)
                batch_kwargs = {"start_frame_idx": int(block_start)}
                if stride > 1:
                    batch_kwargs["frame_indices"] = frame_indices
                block_dets, diag = self._predict_frames_offline_fast_batch(
                    frames,
                    max_objects,
                    detector_outputs,
                    **batch_kwargs,
                )
                block_count += 1
                crop_batches += int(diag.get("batches", 0))
                crop_jobs += int(diag.get("jobs", 0))
                valid_crop_jobs += int(diag.get("valid_jobs", 0))
                for frame_idx, frame_dets in zip(frame_indices, block_dets):
                    if frame_idx >= int(total_frames):
                        continue
                    detections[frame_idx] = frame_dets
                    predicted_frame_indices.append(frame_idx)
                if current > 0:
                    emit = getattr(self, "_emit_ui_progress", None)
                    if callable(emit):
                        emit(
                            "inference",
                            video=os.path.basename(video_path),
                            current=int(current),
                            total=int(total_frames),
                            skippable=True,
                        )
        self._stream_offline_fast_diag = {
            "enabled": True,
            "mode": (
                "detector_only_coarse_keypoints"
                if include_keypoint_heads
                else "detector_center_primary_crops_final_linker"
            ),
            "detector_decode": "gpu_topk",
            "crop_decode": "batched",
            "detector_keypoint_heads": bool(include_keypoint_heads),
            "frame_batch_size": int(frame_batch_size),
            "detector_batch_size": int(detector_batch_size),
            "crop_batch_size": int(getattr(self, "offline_fast_crop_batch_size", 128) or 128),
            "blocks": int(block_count),
            "detector_batches": int(detector_batches),
            "detector_frames": int(detector_batched_frames),
            "crop_jobs": int(crop_jobs),
            "valid_crop_jobs": int(valid_crop_jobs),
            "crop_batches": int(crop_batches),
            "frames": int(len(predicted_frame_indices)),
            "inference_stride": int(stride),
            "retry_bad_crop_enabled": bool(getattr(self, "retry_bad_pose_crop_enabled", False)),
        }
        self._stream_inference_stride = int(stride)
        self._stream_predicted_frame_indices = predicted_frame_indices
        self._stream_anchor_reset_count = 0
        return detections

    def _stream_detections(
        self,
        video_path: str,
        total_frames: int,
        max_objects: int,
        anchor_coords: np.ndarray | None = None,
        groups: list[list[int]] | None = None,
        object_boxes: np.ndarray | None = None,
        inference_stride: int = 1,
    ) -> list[list[dict]]:
        stride = max(1, int(inference_stride or 1))
        if self._should_use_offline_fast_inference(
            anchor_coords=anchor_coords,
            groups=groups,
        ):
            return self._stream_detections_offline_fast(
                video_path,
                total_frames,
                max_objects,
                inference_stride=stride,
            )
        self._stream_offline_fast_diag = {
            "enabled": False,
            "reason": "disabled_or_incompatible",
        }
        detections: list[list[dict]] = [[] for _ in range(total_frames)]
        with video_capture(video_path) as cap:
            if not cap.isOpened():
                return detections
            try:
                from tqdm import tqdm as _tqdm
            except Exception:
                _tqdm = None
            iterator = range(total_frames)
            if _tqdm is not None:
                iterator = _tqdm(
                    iterator,
                    desc="[BehaveAgentPoseTracker] inference",
                    unit="frame",
                    leave=False,
                    disable=not tracking_diagnostics_enabled(),
                )
            predicted_frame_indices: list[int] = []
            proposal_centers = np.full((max_objects, 2), np.nan, dtype=np.float32)
            proposal_velocity = np.zeros((max_objects, 2), dtype=np.float32)
            proposal_active = np.zeros(max_objects, dtype=bool)
            proposal_gap = np.zeros(max_objects, dtype=np.int32)
            fallback_used = 0
            anchor_resets = 0
            anchor_groups = groups or []
            progress_every = max(1, int(total_frames) // 100)
            last_progress_emit = -1
            for frame_idx in iterator:
                raise_if_tracking_interrupted(os.path.basename(video_path))
                if (
                    frame_idx == 0
                    or frame_idx == total_frames - 1
                    or frame_idx - last_progress_emit >= progress_every
                ):
                    emit = getattr(self, "_emit_ui_progress", None)
                    if callable(emit):
                        emit(
                            "inference",
                            video=os.path.basename(video_path),
                            current=int(frame_idx + 1),
                            total=int(total_frames),
                            skippable=True,
                        )
                    last_progress_emit = int(frame_idx)
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if frame_idx % stride != 0:
                    continue
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                predicted_frame_indices.append(int(frame_idx))
                frame_anchor_centers: list[np.ndarray] = []
                if anchor_coords is not None and anchor_groups and frame_idx < anchor_coords.shape[0]:
                    box_frame = (
                        object_boxes[frame_idx]
                        if object_boxes is not None and frame_idx < object_boxes.shape[0]
                        else None
                    )
                    frame_anchor_centers = self._anchor_centers_for_frame(
                        anchor_coords[frame_idx], anchor_groups, box_frame
                    )
                    anchor_resets += self._apply_anchor_centers_to_proposals(
                        frame_anchor_centers,
                        proposal_centers,
                        proposal_velocity,
                        proposal_active,
                        proposal_gap,
                    )
                hints: list[np.ndarray] = []
                for slot in range(max_objects):
                    if not proposal_active[slot]:
                        continue
                    pred = self._predict_track_center(proposal_centers[slot], proposal_velocity[slot], 1)
                    if not np.isnan(pred).any():
                        hints.append(pred.astype(np.float32))
                frame_dets = self._predict_frame(
                    frame_rgb,
                    max_objects=max_objects,
                    proposal_hints=hints,
                    frame_idx=frame_idx,
                )
                det_used = np.zeros(len(frame_dets), dtype=bool)

                if frame_dets and np.any(proposal_active):
                    active_idxs = np.where(proposal_active)[0]
                    gate_px = float(self._match_gate_px())
                    # Keypoint quality per detection: a real animal's crop yields a
                    # confident keypoint; a confident-center-but-keypointless blob
                    # (e.g. a white shoe that looks like a moving mouse) does not.
                    det_kp_quality = np.zeros(len(frame_dets), dtype=np.float64)
                    for col, det in enumerate(frame_dets):
                        c = det.get("confidence")
                        if c is not None and np.size(c):
                            finite = np.asarray(c, dtype=np.float32)
                            finite = finite[np.isfinite(finite)]
                            if finite.size:
                                det_kp_quality[col] = float(np.clip(finite.max(), 0.0, 1.0))
                    cost = np.full((len(active_idxs), len(frame_dets)), 1e9, dtype=np.float64)
                    raw_dist = np.full_like(cost, 1e9)
                    for row, slot in enumerate(active_idxs):
                        # Clamp the velocity step (data-derived max) so a momentary
                        # overshoot can't push the prediction into the other instance's
                        # basin and flip the Hungarian assignment for a few frames.
                        pred = self._predict_track_center(proposal_centers[slot], proposal_velocity[slot], 1)
                        if np.isnan(pred).any():
                            pred = proposal_centers[slot]
                        for col, det in enumerate(frame_dets):
                            dist = float(np.linalg.norm(pred - det["center"]))
                            raw_dist[row, col] = dist
                            # Penalise binding to a keypointless blob so a slot prefers
                            # the real animal over a same-looking distractor.
                            cost[row, col] = dist + gate_px * (1.0 - det_kp_quality[col])
                    for row, col in sorted(
                        self._linear_assignment(cost), key=lambda rc: float(cost[int(rc[0]), int(rc[1])])
                    ):
                        # Gate on real distance (not the keypoint-penalised cost) so a
                        # real but hard-pose animal still binds; but never bind a slot
                        # to a keypointless detection (the distractor) — let it coast
                        # toward its predicted position instead of tracking the blob.
                        if raw_dist[row, col] > gate_px:
                            continue
                        if det_kp_quality[col] <= 0.0:
                            self._multiobject_stat("detection_keypointless_skipped")
                            continue
                        slot = int(active_idxs[row])
                        old = proposal_centers[slot].copy()
                        new = frame_dets[col]["center"].astype(np.float32)
                        if not np.isnan(old).any():
                            proposal_velocity[slot] = 0.7 * proposal_velocity[slot] + 0.3 * (new - old)
                        proposal_centers[slot] = new
                        proposal_gap[slot] = 0
                        det_used[col] = True

                for det_idx, det in enumerate(frame_dets):
                    if det_used[det_idx]:
                        continue
                    free = np.where(~proposal_active)[0]
                    if free.size == 0:
                        continue
                    slot = int(free[0])
                    proposal_centers[slot] = det["center"].astype(np.float32)
                    proposal_velocity[slot] = 0.0
                    proposal_gap[slot] = 0
                    proposal_active[slot] = True
                    det_used[det_idx] = True

                augmented = list(frame_dets)
                existing_centers = [det["center"] for det in frame_dets]
                for slot in range(max_objects):
                    if not proposal_active[slot]:
                        continue
                    if proposal_gap[slot] >= self.fallback_max_predict_gap:
                        proposal_active[slot] = False
                        continue
                    pred_center = proposal_centers[slot] + proposal_velocity[slot]
                    if existing_centers:
                        nearest = min(float(np.linalg.norm(pred_center - c)) for c in existing_centers)
                        near_existing_px = max(
                            12.0, self._default_crop_side * 0.25, self._duplicate_track_distance_px()
                        )
                        if nearest < near_existing_px:
                            self._multiobject_stat("fallback_suppressed_near_detection")
                            proposal_gap[slot] += 1
                            proposal_centers[slot] = pred_center.astype(np.float32)
                            continue
                    fallback_det = self._make_fallback_detection(frame_rgb, pred_center, frame_idx=frame_idx)
                    if fallback_det is None:
                        proposal_gap[slot] += 1
                        proposal_centers[slot] = pred_center.astype(np.float32)
                        continue
                    augmented.append(fallback_det)
                    fallback_used += 1
                    old = proposal_centers[slot].copy()
                    new = fallback_det["center"].astype(np.float32)
                    if not np.isnan(old).any():
                        proposal_velocity[slot] = 0.8 * proposal_velocity[slot] + 0.2 * (new - old)
                    proposal_centers[slot] = new
                    proposal_gap[slot] += 1
                if frame_anchor_centers:
                    anchor_resets += self._apply_anchor_centers_to_proposals(
                        frame_anchor_centers,
                        proposal_centers,
                        proposal_velocity,
                        proposal_active,
                        proposal_gap,
                    )
                detections[frame_idx] = augmented
        self._stream_inference_stride = int(stride)
        self._stream_predicted_frame_indices = predicted_frame_indices
        self._stream_anchor_reset_count = int(anchor_resets)
        if fallback_used:
            self._log(
                f"[fallback crops] used motion-predicted crop pose on {fallback_used} frame/object candidates"
            )
        if anchor_resets:
            self._log(f"[anchor proposals] reset streaming proposal state {anchor_resets} time(s)")
        return detections

    def _detections_to_debug_arrays(
        self,
        detections_by_frame: list[list[dict]],
        num_keypoints: int,
        max_detections: int,
    ) -> dict[str, np.ndarray]:
        n_frames = len(detections_by_frame)
        max_dets = max(1, int(max_detections))
        centers = np.full((n_frames, max_dets, 2), np.nan, dtype=np.float32)
        bboxes = np.full((n_frames, max_dets, 4), np.nan, dtype=np.float32)
        velocity = np.full((n_frames, max_dets, 2), np.nan, dtype=np.float32)
        scores = np.zeros((n_frames, max_dets), dtype=np.float32)
        center_scores = np.zeros((n_frames, max_dets), dtype=np.float32)
        fallback = np.zeros((n_frames, max_dets), dtype=np.uint8)
        raw_rank = np.full((n_frames, max_dets), -1, dtype=np.int32)
        hint_distance = np.full((n_frames, max_dets), np.nan, dtype=np.float32)
        hinted = np.zeros((n_frames, max_dets), dtype=np.uint8)
        keypoints = np.full((n_frames, max_dets, num_keypoints, 2), np.nan, dtype=np.float32)
        kp_conf = np.zeros((n_frames, max_dets, num_keypoints), dtype=np.float32)
        counts = np.zeros(n_frames, dtype=np.int32)
        for frame_idx, detections in enumerate(detections_by_frame):
            counts[frame_idx] = int(len(detections))
            for det_idx, det in enumerate(detections[:max_dets]):
                center = np.asarray(det.get("center", [np.nan, np.nan]), dtype=np.float32)
                if center.shape == (2,):
                    centers[frame_idx, det_idx] = center
                bbox = np.asarray(det.get("bbox", [np.nan, np.nan, np.nan, np.nan]), dtype=np.float32)
                if bbox.shape == (4,):
                    bboxes[frame_idx, det_idx] = bbox
                det_velocity = np.asarray(det.get("velocity", [np.nan, np.nan]), dtype=np.float32)
                if det_velocity.shape == (2,):
                    velocity[frame_idx, det_idx] = det_velocity
                scores[frame_idx, det_idx] = float(det.get("score", 0.0))
                center_scores[frame_idx, det_idx] = float(det.get("center_score", det.get("score", 0.0)))
                fallback[frame_idx, det_idx] = 1 if bool(det.get("fallback", False)) else 0
                raw_rank[frame_idx, det_idx] = int(det.get("raw_rank", det_idx))
                if "hint_distance_px" in det:
                    hint_distance[frame_idx, det_idx] = float(det.get("hint_distance_px", np.nan))
                hinted[frame_idx, det_idx] = 1 if bool(det.get("hinted", False)) else 0
                det_kp = np.asarray(det.get("keypoints", []), dtype=np.float32)
                det_conf = np.asarray(det.get("confidence", []), dtype=np.float32)
                n_kp = min(num_keypoints, det_kp.shape[0] if det_kp.ndim == 2 else 0)
                if n_kp > 0:
                    keypoints[frame_idx, det_idx, :n_kp] = det_kp[:n_kp]
                n_conf = min(num_keypoints, det_conf.shape[0] if det_conf.ndim == 1 else 0)
                if n_conf > 0:
                    kp_conf[frame_idx, det_idx, :n_conf] = det_conf[:n_conf]
        return {
            "det_counts": counts,
            "det_centers": centers,
            "det_bboxes": bboxes,
            "det_velocity": velocity,
            "det_scores": scores,
            "det_center_scores": center_scores,
            "det_fallback": fallback,
            "det_raw_rank": raw_rank,
            "det_hint_distance": hint_distance,
            "det_hinted": hinted,
            "det_keypoints": keypoints,
            "det_keypoint_confidence": kp_conf,
        }

    def _target_center_for_anchor_group(
        self, anchor_frame: np.ndarray, group_idx: int, group: list[int]
    ) -> np.ndarray:
        pts = anchor_frame[group, :].astype(np.float32, copy=False)
        valid = ~np.isnan(pts).any(axis=1)
        if not np.any(valid):
            return np.array([np.nan, np.nan], dtype=np.float32)
        center_idx = None
        if 0 <= int(group_idx) < len(getattr(self, "_center_keypoint_local_indices", [])):
            center_idx = self._center_keypoint_local_indices[int(group_idx)]
        return _observation_center(pts, valid, center_idx)

    def _detector_anchor_error_report(
        self,
        det_centers: np.ndarray,
        det_scores: np.ndarray,
        det_fallback: np.ndarray,
        anchor_coords: np.ndarray,
        groups: list[list[int]],
        object_boxes: np.ndarray | None = None,
    ) -> dict:
        n_frames = min(det_centers.shape[0], anchor_coords.shape[0])
        rows: list[float] = []
        matched = 0
        anchor_count = 0
        score_vals: list[float] = []
        for frame_idx in range(n_frames):
            anchor_frame = anchor_coords[frame_idx]
            box_frame = (
                object_boxes[frame_idx]
                if object_boxes is not None and frame_idx < object_boxes.shape[0]
                else None
            )
            for group_idx, group in enumerate(groups):
                target, _ = self._object_box_center_size_for_group(box_frame, group_idx)
                if np.isnan(target).any():
                    target = self._target_center_for_anchor_group(anchor_frame, group_idx, group)
                if np.isnan(target).any():
                    continue
                anchor_count += 1
                valid_det = ~np.isnan(det_centers[frame_idx]).any(axis=1) & (
                    det_fallback[frame_idx].astype(bool) == 0
                )
                if not np.any(valid_det):
                    continue
                det_idx = np.where(valid_det)[0]
                dists = np.linalg.norm(det_centers[frame_idx, det_idx] - target[None, :], axis=1)
                best_i = int(np.argmin(dists))
                rows.append(float(dists[best_i]))
                score_vals.append(float(det_scores[frame_idx, det_idx[best_i]]))
                matched += 1
        out = {
            "anchor_centers": int(anchor_count),
            "matched_anchor_centers": int(matched),
        }
        if rows:
            arr = np.asarray(rows, dtype=np.float32)
            out.update(
                {
                    "mean_px": float(np.mean(arr)),
                    "p50_px": float(np.percentile(arr, 50)),
                    "p95_px": float(np.percentile(arr, 95)),
                    "max_px": float(np.max(arr)),
                    "mean_score": float(np.mean(score_vals)) if score_vals else 0.0,
                }
            )
        return out
