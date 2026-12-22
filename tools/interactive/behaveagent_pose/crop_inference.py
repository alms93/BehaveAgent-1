"""Decode pose crops, retry uncertain detections and calibrate confidence."""

from __future__ import annotations

import math
import os
import time

import cv2
import numpy as np

from core.cancellation import raise_if_cancelled
from tools.interactive.behaveagent_pose.core import (
    _crop_from_center_size,
    _cue_center_xy,
    _make_cue_channel,
    _make_relative_cue_xy,
    _resize_frame,
    torch,
)


class CropInferenceMixin:
    def _sample_object_heads(
        self,
        offsets: torch.Tensor,
        visibility_logits: torch.Tensor,
        centers_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = offsets.shape
        max_objects = centers_input.shape[1]
        scale_x = float(w) / max(float(self.input_size), 1.0)
        scale_y = float(h) / max(float(self.input_size), 1.0)
        px = torch.clamp(torch.round(centers_input[..., 0] * scale_x - 0.5), 0, w - 1).long()
        py = torch.clamp(torch.round(centers_input[..., 1] * scale_y - 0.5), 0, h - 1).long()
        batch_idx = torch.arange(b, device=offsets.device).view(b, 1).expand(b, max_objects)
        off = offsets.permute(0, 2, 3, 1)[batch_idx, py, px].view(b, max_objects, -1, 2)
        vis = visibility_logits.permute(0, 2, 3, 1)[batch_idx, py, px]
        return off, vis

    def _pose_heatmap_candidates_gpu(self, probs, visibility, crop) -> list:
        """Extract per-channel [x, y, confidence] peaks from a [K, h, w] sigmoid heatmap.

        Only the peak indices and scores cross from the GPU to the host.
        """
        if probs.ndim != 3:
            return []
        k, hm_h, hm_w = int(probs.shape[0]), int(probs.shape[1]), int(probs.shape[2])
        x1, y1, x2, y2 = crop
        crop_w = max(float(x2 - x1), 1.0)
        crop_h = max(float(y2 - y1), 1.0)
        per_channel = max(1, int(getattr(self, "unordered_candidate_peaks_per_channel", 2)))
        radii = np.full(k, float(getattr(self, "unordered_candidate_nms_px", 8.0)), dtype=np.float32)
        for group in getattr(self, "_unordered_keypoint_groups", []):
            if min(group) >= 0 and max(group) < k:
                radii[group] = self._unordered_duplicate_distance_px(group)
        radius = torch.as_tensor(radii, device=probs.device).view(k, 1, 1)
        radius_x = torch.round(radius * hm_w / crop_w).clamp_min(1)
        radius_y = torch.round(radius * hm_h / crop_h).clamp_min(1)
        work = probs.detach().float().clone()
        yy = torch.arange(hm_h, device=work.device).view(1, hm_h, 1)
        xx = torch.arange(hm_w, device=work.device).view(1, 1, hm_w)
        idx_cols, val_cols = [], []
        for _ in range(per_channel):
            val, idx = work.reshape(k, -1).max(dim=1)
            val_cols.append(val)
            idx_cols.append(idx)
            py = (idx // hm_w).view(k, 1, 1)
            px = (idx % hm_w).view(k, 1, 1)
            mask = (torch.abs(yy - py) <= radius_y) & (torch.abs(xx - px) <= radius_x)
            work = work.masked_fill(mask, float("-inf"))
        idx_all = torch.stack(idx_cols, dim=1).detach().cpu().numpy()
        val_all = torch.stack(val_cols, dim=1).detach().float().cpu().numpy()
        band = max(1.0, float(self.border_penalty_frac) * float(min(crop_w, crop_h)))
        candidates: list = []
        for kp_idx in range(k):
            rows: list[list[float]] = []
            vis = float(visibility[kp_idx]) if kp_idx < len(visibility) else 1.0
            for p in range(per_channel):
                peak = float(val_all[kp_idx, p])
                if not np.isfinite(peak) or peak < float(self.keypoint_peak_min_confidence):
                    break
                flat_idx = int(idx_all[kp_idx, p])
                py = int(flat_idx // max(hm_w, 1))
                px = int(flat_idx % max(hm_w, 1))
                local_x = (float(px) + 0.5) * float(self.crop_size) / max(float(hm_w), 1.0)
                local_y = (float(py) + 0.5) * float(self.crop_size) / max(float(hm_h), 1.0)
                raw_x = local_x * crop_w / max(float(self.crop_size), 1.0) + float(x1)
                raw_y = local_y * crop_h / max(float(self.crop_size), 1.0) + float(y1)
                edge_dist = min(raw_x - float(x1), float(x2) - raw_x, raw_y - float(y1), float(y2) - raw_y)
                edge_factor = float(np.clip(edge_dist / band, 0.0, 1.0))
                conf = math.sqrt(max(0.0, vis) * max(0.0, peak)) * edge_factor
                if conf >= float(self.keypoint_min_confidence):
                    rows.append([float(raw_x), float(raw_y), float(conf)])
            candidates.append(np.asarray(rows, dtype=np.float32).reshape(-1, 3))
        return candidates

    def _unordered_heatmap_quality(self, candidates: list[np.ndarray]) -> dict:
        groups = getattr(self, "_unordered_keypoint_groups", []) or []
        if not groups or not candidates:
            return {"low_quality": False, "reason": "no_unordered_candidates"}
        worst: dict = {"low_quality": False, "reason": "ok"}
        ratio_threshold = max(0.0, float(getattr(self, "debug_ambiguous_peak_ratio", 0.75)))
        for group_idx, group in enumerate(groups):
            idxs = [int(idx) for idx in group if 0 <= int(idx) < len(candidates)]
            if len(idxs) < 2:
                continue
            supported = self._supported_keypoint_mask(len(candidates))
            if supported.shape[0] > max(idxs, default=-1) and not bool(np.all(supported[idxs])):
                continue
            rows: list[np.ndarray] = []
            for idx in idxs:
                arr = np.asarray(candidates[idx], dtype=np.float32).reshape(-1, 3)
                if arr.size:
                    rows.append(arr)
            if not rows:
                return {
                    "low_quality": True,
                    "reason": "no_candidates",
                    "group_index": int(group_idx),
                    "candidate_count": 0,
                    "needed": int(len(idxs)),
                }
            pooled = self._dedupe_unordered_candidates(
                np.concatenate(rows, axis=0), self._unordered_duplicate_distance_px(idxs)
            )
            needed = int(len(idxs))
            count = int(pooled.shape[0])
            if count < needed:
                return {
                    "low_quality": True,
                    "reason": "missing_candidates",
                    "group_index": int(group_idx),
                    "candidate_count": count,
                    "needed": needed,
                }
            conf = np.sort(pooled[:, 2].astype(np.float32))[::-1]
            if conf.size >= needed + 1:
                boundary = float(conf[needed - 1])
                extra = float(conf[needed])
                ratio = extra / max(boundary, 1e-6)
                if ratio >= ratio_threshold:
                    item = {
                        "low_quality": True,
                        "reason": "ambiguous_extra_candidate",
                        "group_index": int(group_idx),
                        "candidate_count": count,
                        "needed": needed,
                        "boundary_confidence": boundary,
                        "extra_confidence": extra,
                        "ratio": float(ratio),
                        "ratio_threshold": float(ratio_threshold),
                    }
                    if not worst.get("low_quality") or float(item["ratio"]) > float(worst.get("ratio", 0.0)):
                        worst = item
        return worst

    def _pose_crop_quality(
        self,
        points: np.ndarray,
        confidence: np.ndarray,
        crop: tuple[int, int, int, int],
        candidates: list[np.ndarray] | None = None,
    ) -> dict:
        pts = np.asarray(points, dtype=np.float32)
        conf = np.asarray(confidence, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2:
            pts = np.empty((0, 2), dtype=np.float32)
        valid = np.zeros(pts.shape[0], dtype=bool)
        supported = self._supported_keypoint_mask(pts.shape[0])
        if supported.shape[0] != pts.shape[0]:
            supported = np.ones(pts.shape[0], dtype=bool)
        n_conf = min(int(pts.shape[0]), int(conf.shape[0]))
        if n_conf > 0:
            valid[:n_conf] = ~np.isnan(pts[:n_conf]).any(axis=1) & (
                conf[:n_conf] >= float(self.keypoint_min_confidence)
            )
        valid &= supported
        x1, y1, x2, y2 = [float(v) for v in crop]
        crop_w = max(x2 - x1, 1.0)
        crop_h = max(y2 - y1, 1.0)
        band = max(1.0, float(getattr(self, "retry_bad_pose_crop_edge_frac", 0.10)) * min(crop_w, crop_h))
        edge_count = 0
        if np.any(valid):
            vpts = pts[valid]
            edge_dist = np.minimum(
                np.minimum(vpts[:, 0] - x1, x2 - vpts[:, 0]),
                np.minimum(vpts[:, 1] - y1, y2 - vpts[:, 1]),
            )
            edge_count = int(np.sum(edge_dist < band))
        low_quality = self._unordered_heatmap_quality(candidates or [])
        keep_count = int(np.sum(valid))
        expected = (
            int(np.sum(supported))
            if supported.size
            else int(getattr(self, "_active_num_keypoints", pts.shape[0]) or pts.shape[0])
        )
        missing = max(0, expected - keep_count)
        mean_conf = float(np.nanmean(conf[valid])) if np.any(valid) else 0.0
        score = (
            float(keep_count)
            + 0.25 * mean_conf
            - 0.50 * float(edge_count)
            - 0.75 * float(bool(low_quality.get("low_quality")))
        )
        return {
            "score": float(score),
            "keep_count": keep_count,
            "expected": expected,
            "missing": int(missing),
            "edge_count": int(edge_count),
            "mean_confidence": mean_conf,
            "low_quality": bool(low_quality.get("low_quality")),
            "low_quality_reason": str(low_quality.get("reason", "ok")),
        }

    def _pose_crop_retry_center(
        self,
        center_xy: np.ndarray,
        points: np.ndarray,
        confidence: np.ndarray,
        crop: tuple[int, int, int, int],
        frame_h: int,
        frame_w: int,
    ) -> np.ndarray:
        center = np.asarray(center_xy, dtype=np.float32).copy()
        pts = np.asarray(points, dtype=np.float32)
        conf = np.asarray(confidence, dtype=np.float32)
        if center.shape != (2,) or np.isnan(center).any() or pts.ndim != 2 or pts.shape[1] != 2:
            return center.astype(np.float32)
        valid = np.zeros(pts.shape[0], dtype=bool)
        supported = self._supported_keypoint_mask(pts.shape[0])
        if supported.shape[0] != pts.shape[0]:
            supported = np.ones(pts.shape[0], dtype=bool)
        n_conf = min(int(pts.shape[0]), int(conf.shape[0]))
        if n_conf > 0:
            valid[:n_conf] = ~np.isnan(pts[:n_conf]).any(axis=1) & (
                conf[:n_conf] >= float(self.keypoint_min_confidence)
            )
        valid &= supported
        if not np.any(valid):
            return center.astype(np.float32)
        x1, y1, x2, y2 = [float(v) for v in crop]
        crop_w = max(x2 - x1, 1.0)
        crop_h = max(y2 - y1, 1.0)
        band = max(1.0, float(getattr(self, "retry_bad_pose_crop_edge_frac", 0.10)) * min(crop_w, crop_h))
        shift_scale = max(0.0, float(getattr(self, "retry_bad_pose_crop_shift_frac", 0.12)))
        vpts = pts[valid]
        shift = np.zeros(2, dtype=np.float32)
        if float(np.min(vpts[:, 0] - x1)) < band:
            shift[0] -= np.float32(crop_w * shift_scale)
        if float(np.min(x2 - vpts[:, 0])) < band:
            shift[0] += np.float32(crop_w * shift_scale)
        if float(np.min(vpts[:, 1] - y1)) < band:
            shift[1] -= np.float32(crop_h * shift_scale)
        if float(np.min(y2 - vpts[:, 1])) < band:
            shift[1] += np.float32(crop_h * shift_scale)
        out = center + shift
        out[0] = np.float32(np.clip(float(out[0]), 0.0, max(float(frame_w - 1), 0.0)))
        out[1] = np.float32(np.clip(float(out[1]), 0.0, max(float(frame_h - 1), 0.0)))
        return out.astype(np.float32)

    def _allow_pose_crop_retry_probe(self) -> bool:
        attempts = int(getattr(self, "_pose_crop_retry_count", 0))
        probe_attempts = max(0, int(getattr(self, "retry_bad_pose_crop_probe_attempts", 128)))
        if attempts < probe_attempts:
            return True
        accepts = int(getattr(self, "_pose_crop_retry_accept_count", 0))
        accept_rate = float(accepts) / max(float(attempts), 1.0)
        min_accept_rate = max(0.0, float(getattr(self, "retry_bad_pose_crop_min_accept_rate", 0.01)))
        if accept_rate >= min_accept_rate:
            return True
        every = max(1, int(getattr(self, "retry_bad_pose_crop_backoff_every", 150)))
        candidates = int(getattr(self, "_pose_crop_retry_candidate_count", 0))
        return (candidates % every) == 0

    def _fast_crop_input_grids(self, size: int) -> dict[str, np.ndarray | float]:
        cache = getattr(self, "_fast_crop_input_grid_cache", None)
        if cache is None:
            cache = {}
            self._fast_crop_input_grid_cache = cache
        size = int(size)
        entry = cache.get(size)
        if entry is None:
            coords = np.arange(size, dtype=np.float32)
            entry = {
                "coords": coords,
                "x_coords": coords[None, :],
                "y_coords": coords[:, None],
                "denom": max((float(size) - 1.0) * 0.5, 1.0),
            }
            cache[size] = entry
        return entry

    def _build_pose_crop_input_fast(
        self,
        frame_rgb: np.ndarray,
        crop: tuple[int, int, int, int],
        center_xy,
        out: np.ndarray | None = None,
    ):
        """Build one crop input directly in CHW format without HWC concat copies."""
        x1, y1, x2, y2 = crop
        crop_rgb = frame_rgb[y1:y2, x1:x2]
        crop_h, crop_w = crop_rgb.shape[:2]
        if crop_h <= 0 or crop_w <= 0:
            return None
        size = int(self.crop_size)
        channels = self._pose_crop_input_channels()
        shape = (channels, size, size)
        if out is None:
            image = np.empty(shape, dtype=np.float32)
        else:
            image = out
            if image.shape != shape:
                raise ValueError(f"Crop input buffer has shape {image.shape}, expected {shape}.")
        resized = cv2.resize(crop_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        np.multiply(resized.transpose(2, 0, 1), np.float32(1.0 / 255.0), out=image[:3], casting="unsafe")
        if channels > 3:
            cue_local = None
            if center_xy is not None:
                c = np.asarray(center_xy, dtype=np.float32)
                if c.shape == (2,) and np.all(np.isfinite(c)):
                    cue_local = np.array(
                        [
                            (float(c[0]) - float(x1)) * float(size) / max(float(crop_w), 1.0),
                            (float(c[1]) - float(y1)) * float(size) / max(float(crop_h), 1.0),
                        ],
                        dtype=np.float32,
                    )
            cx, cy = _cue_center_xy(size, cue_local)
            sigma = max(2.0, float(size) * 0.08)
            grids = self._fast_crop_input_grids(size)
            coords = grids["coords"]
            gx = np.exp(-((coords - cx) ** 2) / (2.0 * sigma * sigma))
            gy = np.exp(-((coords - cy) ** 2) / (2.0 * sigma * sigma))
            image[3] = np.outer(gy, gx).astype(np.float32)
            if channels == 4:
                return image
            denom = float(grids["denom"])
            np.subtract(grids["x_coords"], cx, out=image[4])
            np.divide(image[4], denom, out=image[4])
            np.clip(image[4], -1.0, 1.0, out=image[4])
            np.subtract(grids["y_coords"], cy, out=image[5])
            np.divide(image[5], denom, out=image[5])
            np.clip(image[5], -1.0, 1.0, out=image[5])
        return image

    def _build_pose_crop_input_into(
        self,
        frame_rgb: np.ndarray,
        crop: tuple[int, int, int, int],
        center_xy,
        out: np.ndarray,
    ) -> bool:
        if bool(getattr(self, "fast_crop_input_enabled", True)):
            return self._build_pose_crop_input_fast(frame_rgb, crop, center_xy, out=out) is not None
        image = self._build_pose_crop_input_legacy(frame_rgb, crop, center_xy)
        if image is None:
            return False
        if out.shape != image.shape:
            raise ValueError(f"Crop input buffer has shape {out.shape}, expected {image.shape}.")
        np.copyto(out, image)
        return True

    def _build_pose_crop_input_legacy(
        self, frame_rgb: np.ndarray, crop: tuple[int, int, int, int], center_xy
    ):
        x1, y1, x2, y2 = crop
        crop_rgb = frame_rgb[y1:y2, x1:x2]
        crop_h, crop_w = crop_rgb.shape[:2]
        if crop_h <= 0 or crop_w <= 0:
            return None
        image = _resize_frame(crop_rgb, self.crop_size)
        channels = self._pose_crop_input_channels()
        if channels > 3:
            cue_local = None
            if center_xy is not None:
                c = np.asarray(center_xy, dtype=np.float32)
                if c.shape == (2,) and np.all(np.isfinite(c)):
                    cue_local = np.array(
                        [
                            (float(c[0]) - float(x1)) * float(self.crop_size) / max(float(crop_w), 1.0),
                            (float(c[1]) - float(y1)) * float(self.crop_size) / max(float(crop_h), 1.0),
                        ],
                        dtype=np.float32,
                    )
            cue = _make_cue_channel(self.crop_size, cue_local, max(2.0, float(self.crop_size) * 0.08))
            parts = [image, cue[:, :, None]]
            if channels == 6:
                parts.append(_make_relative_cue_xy(self.crop_size, cue_local))
            image = np.concatenate(parts, axis=2)
        return image.transpose(2, 0, 1)

    def _build_pose_crop_input(self, frame_rgb: np.ndarray, crop: tuple[int, int, int, int], center_xy):
        """Build the CHW model input for one crop (resize + optional instance cue).
        Shared by single and batched inference so the two paths feed equivalent
        tensors to the pose model."""
        if bool(getattr(self, "fast_crop_input_enabled", True)):
            return self._build_pose_crop_input_fast(frame_rgb, crop, center_xy)
        return self._build_pose_crop_input_legacy(frame_rgb, crop, center_xy)

    def _batch_pose_crop_logits(self, frame_rgb: np.ndarray, crops: list, centers: list) -> list:
        """Run the pose model on all crops in ONE batched forward. Returns a list
        aligned with ``crops`` of (logits[1,K,h,w], visibility[1,K]) per crop, or
        None for an invalid crop. Lossless: each crop's logits equal what a single
        forward would produce (same input builder, same model)."""
        out = [None] * len(crops)
        tensors = []
        index_map = []
        for i, crop in enumerate(crops):
            image = self._build_pose_crop_input(frame_rgb, crop, centers[i] if i < len(centers) else None)
            if image is None:
                continue
            tensors.append(image)
            index_map.append(i)
        if not tensors or self._pose_model is None:
            return out
        batch = torch.from_numpy(np.stack(tensors)).float().to(self.device)
        amp_enabled = str(self.device).startswith("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits, visibility_logits = self._pose_model(batch)
        for b, i in enumerate(index_map):
            out[i] = (logits[b : b + 1], visibility_logits[b : b + 1])
        return out

    def _pose_crop_input_channels(self) -> int:
        if not getattr(self._pose_model, "cue_conditioned", False):
            return 3
        adapter = getattr(self._pose_model, "cue_adapter", None)
        return int(getattr(adapter, "in_channels", 6))

    def _allocate_pose_crop_batch_buffer(self, batch_size: int):
        shape = (
            int(max(1, batch_size)),
            int(self._pose_crop_input_channels()),
            int(self.crop_size),
            int(self.crop_size),
        )
        use_pinned = (
            bool(getattr(self, "pinned_crop_batch_enabled", True))
            and str(getattr(self, "device", "")).startswith("cuda")
            and torch is not None
            and bool(torch.cuda.is_available())
        )
        if use_pinned:
            try:
                cpu_tensor = torch.empty(shape, dtype=torch.float32, pin_memory=True)
                return cpu_tensor, cpu_tensor.numpy(), True
            except Exception:
                pass
        return None, np.empty(shape, dtype=np.float32), False

    def _set_empty_pose_crop_job_result(self, job: dict) -> None:
        empty_points = np.empty((0, 2), dtype=np.float32)
        empty_conf = np.empty((0,), dtype=np.float32)
        job["pose_result"] = (empty_points, empty_conf, [])

    @staticmethod
    def _is_cuda_oom(exc: BaseException) -> bool:
        oom_type = getattr(torch, "OutOfMemoryError", None) if torch is not None else None
        if oom_type is not None and isinstance(exc, oom_type):
            return True
        text = str(exc).lower()
        return isinstance(exc, RuntimeError) and (
            "out of memory" in text or "cublas_status_alloc_failed" in text
        )

    def _free_cuda_cache(self) -> None:
        import gc

        gc.collect()
        if torch is not None and str(getattr(self, "device", "")).startswith("cuda"):
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _run_offline_fast_pose_crop_tensor_batch(
        self,
        jobs: list[dict],
        job_indices: list[int],
        batch_cpu,
        diag: dict,
        *,
        non_blocking: bool = False,
    ) -> None:
        """Run one inference batch; on GPU out-of-memory, free memory and split it in halves.

        The size that fitted is remembered, so later batches of this tracker start there.
        Only a single crop that still does not fit raises.
        """
        if not job_indices:
            return
        cap = getattr(self, "_oom_batch_cap", None)
        if cap and len(job_indices) > int(cap):
            step = max(1, int(cap))
            for start in range(0, len(job_indices), step):
                self._run_offline_fast_pose_crop_tensor_batch(
                    jobs,
                    job_indices[start : start + step],
                    batch_cpu[start : start + step],
                    diag,
                    non_blocking=non_blocking,
                )
            return
        try:
            self._run_offline_fast_pose_crop_tensor_batch_once(
                jobs,
                job_indices,
                batch_cpu,
                diag,
                non_blocking=non_blocking,
            )
            return
        except Exception as exc:  # noqa: BLE001 - only GPU out-of-memory is handled
            if not self._is_cuda_oom(exc) or len(job_indices) <= 1:
                raise
        # Outside the except block, so the failed batch's tensors can be released.
        self._free_cuda_cache()
        half = max(1, len(job_indices) // 2)
        self._oom_batch_cap = half
        diag["oom_splits"] = int(diag.get("oom_splits", 0)) + 1
        diag["batch_size_after_oom"] = int(half)
        logger = getattr(self, "_log", None)
        if callable(logger):
            logger(
                f"[inference] GPU memory full at batch {len(job_indices)}; continuing with batches of {half}"
            )
        self._run_offline_fast_pose_crop_tensor_batch(
            jobs,
            job_indices[:half],
            batch_cpu[:half],
            diag,
            non_blocking=non_blocking,
        )
        self._run_offline_fast_pose_crop_tensor_batch(
            jobs,
            job_indices[half:],
            batch_cpu[half:],
            diag,
            non_blocking=non_blocking,
        )

    def _run_offline_fast_pose_crop_tensor_batch_once(
        self,
        jobs: list[dict],
        job_indices: list[int],
        batch_cpu,
        diag: dict,
        *,
        non_blocking: bool = False,
    ) -> None:
        if not job_indices:
            return
        if isinstance(batch_cpu, torch.Tensor):
            tensor = batch_cpu.to(self.device, non_blocking=bool(non_blocking))
        else:
            tensor = torch.from_numpy(batch_cpu).float().to(self.device)
        if str(getattr(self, "device", "")).startswith("cuda"):
            tensor = tensor.to(memory_format=torch.channels_last)
        amp_enabled = str(self.device).startswith("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            logits, visibility_logits = self._pose_model(tensor)
            points_local = self._pose_model.logits_to_points_local(logits, self.crop_size).detach().float()
            probs = torch.sigmoid(logits.float())
            peak_scores = probs.flatten(2).amax(dim=2).detach().float()
            visibility = torch.sigmoid(visibility_logits.float()).detach().float()
        points_local_np = points_local.cpu().numpy().astype(np.float32)
        peak_scores_np = peak_scores.cpu().numpy().astype(np.float32)
        visibility_np = visibility.cpu().numpy().astype(np.float32)
        diag["batches"] = int(diag["batches"]) + 1
        decode_candidates = bool(getattr(self, "offline_fast_candidate_decode_enabled", False))
        for local_idx, job_idx in enumerate(job_indices):
            job = jobs[job_idx]
            x1, y1, x2, y2 = tuple(int(v) for v in job["crop"])
            crop_w = max(float(x2 - x1), 1.0)
            crop_h = max(float(y2 - y1), 1.0)
            self._pose_crop_predict_count = int(getattr(self, "_pose_crop_predict_count", 0)) + 1
            points_raw = np.full_like(points_local_np[local_idx], np.nan, dtype=np.float32)
            points_raw[:, 0] = points_local_np[local_idx, :, 0] * crop_w / max(
                float(self.crop_size), 1.0
            ) + float(x1)
            points_raw[:, 1] = points_local_np[local_idx, :, 1] * crop_h / max(
                float(self.crop_size), 1.0
            ) + float(y1)
            confidence = np.sqrt(
                np.clip(visibility_np[local_idx], 0.0, 1.0) * np.clip(peak_scores_np[local_idx], 0.0, 1.0)
            ).astype(np.float32)
            band = max(1.0, float(self.border_penalty_frac) * float(min(crop_w, crop_h)))
            dx_left = points_raw[:, 0] - float(x1)
            dx_right = float(x2) - points_raw[:, 0]
            dy_top = points_raw[:, 1] - float(y1)
            dy_bottom = float(y2) - points_raw[:, 1]
            edge_dist = np.minimum(np.minimum(dx_left, dx_right), np.minimum(dy_top, dy_bottom))
            edge_factor = np.clip(edge_dist / band, 0.0, 1.0).astype(np.float32)
            confidence = (confidence * edge_factor).astype(np.float32)
            peak_keep = peak_scores_np[local_idx] >= float(self.keypoint_peak_min_confidence)
            if np.any(~peak_keep):
                self._keypoint_peak_reject_count = int(getattr(self, "_keypoint_peak_reject_count", 0)) + int(
                    (~peak_keep).sum()
                )
                confidence = confidence.copy()
                confidence[~peak_keep] = 0.0
            candidates = (
                self._pose_heatmap_candidates_gpu(
                    probs[local_idx],
                    visibility_np[local_idx],
                    (x1, y1, x2, y2),
                )
                if decode_candidates
                else []
            )
            if candidates:
                self._pose_crop_candidate_count = int(getattr(self, "_pose_crop_candidate_count", 0)) + 1
            points_raw[(confidence < self.min_confidence) | (~peak_keep)] = np.nan
            job["pose_result"] = (points_raw.astype(np.float32), confidence, candidates)

    def _run_offline_fast_pose_crop_jobs_preallocated(
        self,
        jobs: list[dict],
        batch_size: int,
        diag: dict,
    ) -> dict:
        cpu_tensor, batch_np, pinned = self._allocate_pose_crop_batch_buffer(batch_size)
        diag["input_batch_storage"] = "preallocated_pinned" if pinned else "preallocated_numpy"
        diag["pinned_crop_batch"] = bool(pinned)
        job_indices: list[int] = []
        slot = 0

        def flush() -> None:
            nonlocal job_indices, slot
            if slot <= 0:
                return
            raise_if_cancelled()
            batch_cpu = cpu_tensor[:slot] if cpu_tensor is not None else batch_np[:slot]
            self._run_offline_fast_pose_crop_tensor_batch(
                jobs,
                job_indices,
                batch_cpu,
                diag,
                non_blocking=bool(pinned),
            )
            job_indices = []
            slot = 0

        for job_idx, job in enumerate(jobs):
            if job_idx % batch_size == 0:
                raise_if_cancelled()
            ok = self._build_pose_crop_input_into(
                job["frame_rgb"],
                tuple(int(v) for v in job["crop"]),
                job.get("center_xy"),
                batch_np[slot],
            )
            if not ok:
                self._set_empty_pose_crop_job_result(job)
                continue
            job_indices.append(job_idx)
            slot += 1
            diag["valid_jobs"] = int(diag["valid_jobs"]) + 1
            if slot >= batch_size:
                flush()
        flush()
        return diag

    def _run_offline_fast_pose_crop_jobs_stacked(
        self,
        jobs: list[dict],
        batch_size: int,
        diag: dict,
    ) -> dict:
        diag["input_batch_storage"] = "stacked_numpy"
        diag["pinned_crop_batch"] = False
        pending: list[tuple[int, np.ndarray]] = []
        for job_idx, job in enumerate(jobs):
            if job_idx % batch_size == 0:
                raise_if_cancelled()
            image = self._build_pose_crop_input(
                job["frame_rgb"],
                tuple(int(v) for v in job["crop"]),
                job.get("center_xy"),
            )
            if image is None:
                self._set_empty_pose_crop_job_result(job)
                continue
            pending.append((job_idx, image))
        diag["valid_jobs"] = int(len(pending))
        for start in range(0, len(pending), batch_size):
            raise_if_cancelled()
            chunk = pending[start : start + batch_size]
            if not chunk:
                continue
            self._run_offline_fast_pose_crop_tensor_batch(
                jobs,
                [job_idx for job_idx, _image in chunk],
                np.stack([image for _job_idx, image in chunk]),
                diag,
            )
        return diag

    def _run_offline_fast_pose_crop_jobs(self, jobs: list[dict], batch_size: int) -> dict:
        """Run crop-pose forwards for crop jobs from many frames in large batches."""
        diag = {
            "jobs": int(len(jobs)),
            "valid_jobs": 0,
            "batches": 0,
            "batch_size": int(max(1, batch_size)),
            "decode": "batched",
            "candidate_decode": (
                "gpu_topk_per_crop"
                if bool(getattr(self, "offline_fast_candidate_decode_enabled", False))
                else "disabled"
            ),
        }
        if self._pose_model is None or torch is None or not jobs:
            return diag
        batch_size = max(1, int(batch_size or 1))
        cap = getattr(self, "_oom_batch_cap", None)
        if cap:
            batch_size = min(batch_size, max(1, int(cap)))
            diag["batch_size"] = int(batch_size)
        if not getattr(self, "_inference_cache_freed", False):
            # Memory cached by grounding, training or the code runner is returned first.
            self._free_cuda_cache()
            self._inference_cache_freed = True
        if bool(getattr(self, "prealloc_crop_batch_enabled", True)):
            return self._run_offline_fast_pose_crop_jobs_preallocated(jobs, batch_size, diag)
        return self._run_offline_fast_pose_crop_jobs_stacked(jobs, batch_size, diag)

    def _predict_pose_crop(
        self,
        frame_rgb: np.ndarray,
        crop: tuple[int, int, int, int],
        *,
        debug_stage: str = "infer",
        frame_idx: int = -1,
        center_xy: np.ndarray | None = None,
        details: str = "",
        return_candidates: bool = False,
        precomputed_logits=None,
        precomputed_visibility_logits=None,
    ):
        if self._pose_model is None:
            empty_points = np.empty((0, 2), dtype=np.float32)
            empty_conf = np.empty((0,), dtype=np.float32)
            return (empty_points, empty_conf, []) if return_candidates else (empty_points, empty_conf)
        x1, y1, x2, y2 = crop
        crop_rgb = frame_rgb[y1:y2, x1:x2]
        crop_h, crop_w = crop_rgb.shape[:2]
        if crop_h <= 0 or crop_w <= 0:
            empty_points = np.empty((0, 2), dtype=np.float32)
            empty_conf = np.empty((0,), dtype=np.float32)
            return (empty_points, empty_conf, []) if return_candidates else (empty_points, empty_conf)
        self._pose_crop_predict_count = int(getattr(self, "_pose_crop_predict_count", 0)) + 1
        amp_enabled = str(self.device).startswith("cuda")
        need_candidates = bool(return_candidates)
        need_debug_crop = self._debug_should_save_crop(debug_stage, int(frame_idx))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            if precomputed_logits is not None:
                logits, visibility_logits = precomputed_logits, precomputed_visibility_logits
            else:
                image = self._build_pose_crop_input(frame_rgb, crop, center_xy)
                tensor = torch.from_numpy(image[None]).float().to(self.device)
                logits, visibility_logits = self._pose_model(tensor)
            points_local = (
                self._pose_model.logits_to_points_local(logits, self.crop_size)[0]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            probs = torch.sigmoid(logits)
            peak_scores = probs.flatten(2).amax(dim=2)[0].detach().float().cpu().numpy().astype(np.float32)
            visibility = torch.sigmoid(visibility_logits)[0].detach().float().cpu().numpy().astype(np.float32)
            # Candidates come straight off the GPU (top-K peaks) — only the few
            # peak coords/scores are transferred, not the full heatmap. The full
            # heatmap is pulled to CPU only when a debug image needs it.
            candidates = (
                self._pose_heatmap_candidates_gpu(probs[0], visibility, crop) if need_candidates else []
            )
            heatmaps_np = (
                probs[0].detach().float().cpu().numpy().astype(np.float32) if need_debug_crop else None
            )
        if heatmaps_np is not None:
            self._pose_crop_heatmap_cpu_count = int(getattr(self, "_pose_crop_heatmap_cpu_count", 0)) + 1
        if candidates:
            self._pose_crop_candidate_count = int(getattr(self, "_pose_crop_candidate_count", 0)) + 1
        points_raw = np.full_like(points_local, np.nan, dtype=np.float32)
        points_raw[:, 0] = points_local[:, 0] * float(crop_w) / max(float(self.crop_size), 1.0) + float(x1)
        points_raw[:, 1] = points_local[:, 1] * float(crop_h) / max(float(self.crop_size), 1.0) + float(y1)
        confidence = np.sqrt(np.clip(visibility, 0.0, 1.0) * np.clip(peak_scores, 0.0, 1.0)).astype(
            np.float32
        )
        band = max(1.0, float(self.border_penalty_frac) * float(min(crop_w, crop_h)))
        dx_left = points_raw[:, 0] - float(x1)
        dx_right = float(x2) - points_raw[:, 0]
        dy_top = points_raw[:, 1] - float(y1)
        dy_bottom = float(y2) - points_raw[:, 1]
        edge_dist = np.minimum(np.minimum(dx_left, dx_right), np.minimum(dy_top, dy_bottom))
        edge_factor = np.clip(edge_dist / band, 0.0, 1.0).astype(np.float32)
        confidence = (confidence * edge_factor).astype(np.float32)
        peak_keep = peak_scores >= float(self.keypoint_peak_min_confidence)
        self._save_debug_crop_image(
            debug_stage,
            frame_rgb,
            crop,
            int(frame_idx),
            pred_points=points_raw,
            pred_confidence=confidence,
            pred_keep=(confidence >= float(self.keypoint_min_confidence)) & peak_keep,
            center=center_xy,
            heatmaps=heatmaps_np,
            heatmap_points_local=points_local,
            heatmap_peak_scores=peak_scores,
            details=details or f"pose input={self.crop_size} heatmap={self.crop_heatmap_size}",
        )
        if candidates and debug_stage == "infer":
            quality = self._unordered_heatmap_quality(candidates)
            if quality.get("low_quality"):
                quality_details = (
                    f"{details} low_quality={quality.get('reason')} "
                    f"group={quality.get('group_index')} candidates={quality.get('candidate_count')}"
                ).strip()
                self._save_debug_crop_image(
                    "infer_low_quality",
                    frame_rgb,
                    crop,
                    int(frame_idx),
                    pred_points=points_raw,
                    pred_confidence=confidence,
                    pred_keep=(confidence >= float(self.keypoint_min_confidence)) & peak_keep,
                    center=center_xy,
                    heatmaps=heatmaps_np,
                    heatmap_points_local=points_local,
                    heatmap_peak_scores=peak_scores,
                    details=quality_details[:220],
                )
        if np.any(~peak_keep):
            self._keypoint_peak_reject_count = int(getattr(self, "_keypoint_peak_reject_count", 0)) + int(
                (~peak_keep).sum()
            )
            confidence = confidence.copy()
            confidence[~peak_keep] = 0.0
        points_raw[(confidence < self.min_confidence) | (~peak_keep)] = np.nan
        points_raw = points_raw.astype(np.float32)
        if return_candidates:
            return points_raw, confidence, candidates
        return points_raw, confidence

    def _make_fallback_detection(
        self,
        frame_rgb: np.ndarray,
        center_xy: np.ndarray,
        frame_idx: int = -1,
    ) -> dict | None:
        if np.isnan(center_xy).any():
            return None
        if (
            bool(
                getattr(
                    self, "_single_keypoint_detector_center_active", self.single_keypoint_uses_detector_center
                )
            )
            and int(getattr(self, "_active_num_keypoints", 0)) == 1
        ):
            return {
                "keypoints": center_xy.reshape(1, 2).astype(np.float32),
                "confidence": np.array([self.fallback_keypoint_min_confidence], dtype=np.float32),
                "center": center_xy.astype(np.float32),
                "score": float(self.fallback_keypoint_min_confidence),
                "fallback": True,
            }
        center_keypoint_idx = self._unique_center_keypoint_index()
        if self._pose_model is None:
            if center_keypoint_idx is not None:
                num_keypoints = max(int(getattr(self, "_active_num_keypoints", 0)), center_keypoint_idx + 1)
                keypoints = np.full((num_keypoints, 2), np.nan, dtype=np.float32)
                confidence = np.zeros(num_keypoints, dtype=np.float32)
                keypoints[center_keypoint_idx] = center_xy.astype(np.float32)
                confidence[center_keypoint_idx] = max(
                    float(self.center_min_confidence),
                    float(self.fallback_keypoint_min_confidence),
                )
                return {
                    "keypoints": keypoints,
                    "confidence": confidence,
                    "center": center_xy.astype(np.float32),
                    "score": float(confidence[center_keypoint_idx]),
                    "fallback": True,
                }
            return None
        frame_h, frame_w = frame_rgb.shape[:2]
        center_xy = center_xy.astype(np.float32)
        crop = _crop_from_center_size(center_xy, self._default_crop_side, frame_h, frame_w)
        pose_result = self._predict_pose_crop(
            frame_rgb,
            crop,
            debug_stage="fallback",
            frame_idx=frame_idx,
            center_xy=center_xy,
            details=(f"motion fallback crop_side={float(self._default_crop_side):.1f}"),
            return_candidates=True,
        )
        if len(pose_result) == 3:
            keypoints, confidence, candidates = pose_result
        else:
            keypoints, confidence = pose_result
            candidates = []
        if keypoints.size == 0 or confidence.size == 0:
            if center_keypoint_idx is not None:
                num_keypoints = max(int(getattr(self, "_active_num_keypoints", 0)), center_keypoint_idx + 1)
                keypoints = np.full((num_keypoints, 2), np.nan, dtype=np.float32)
                confidence = np.zeros(num_keypoints, dtype=np.float32)
                keypoints[center_keypoint_idx] = center_xy.astype(np.float32)
                confidence[center_keypoint_idx] = max(
                    float(self.center_min_confidence),
                    float(self.fallback_keypoint_min_confidence),
                )
                return {
                    "keypoints": keypoints,
                    "confidence": confidence,
                    "center": center_xy.astype(np.float32),
                    "score": float(confidence[center_keypoint_idx]),
                    "fallback": True,
                }
            return None
        valid = confidence >= self.fallback_keypoint_min_confidence
        if center_keypoint_idx is not None and center_keypoint_idx < keypoints.shape[0]:
            keypoints = keypoints.astype(np.float32, copy=True)
            confidence = confidence.astype(np.float32, copy=True)
            keypoints[center_keypoint_idx] = center_xy.astype(np.float32)
            confidence[center_keypoint_idx] = max(
                float(confidence[center_keypoint_idx]),
                float(self.center_min_confidence),
                float(self.fallback_keypoint_min_confidence),
            )
            valid[center_keypoint_idx] = True
        if not np.any(valid):
            return None
        keypoints = keypoints.astype(np.float32, copy=True)
        valid &= ~np.isnan(keypoints).any(axis=1)
        if not np.any(valid):
            return None
        keypoints[~valid] = np.nan
        det = {
            "keypoints": keypoints,
            "confidence": confidence.astype(np.float32),
            "center": center_xy.astype(np.float32),
            "score": float(np.nanmean(confidence[valid])),
            "fallback": True,
        }
        if candidates:
            det["keypoint_candidates"] = candidates
        return det

    def _calibrate_detections(
        self,
        detections_by_frame: list[list[dict]],
        coords: np.ndarray,
        groups: list[list[int]],
        label_order: list[str],
        object_boxes: np.ndarray | None,
        *,
        num_keypoints: int,
        max_objects: int,
    ) -> tuple[dict, dict[str, np.ndarray]]:
        """Calibrate in place, keeping optional observations on either side of thresholding."""
        debug_arrays: dict[str, np.ndarray] = {}

        def snapshot(prefix: str = "") -> None:
            if not self.debug_enabled:
                return
            arrays = self._detections_to_debug_arrays(
                detections_by_frame,
                num_keypoints=num_keypoints,
                max_detections=max(2, self._raw_detection_limit(max_objects)),
            )
            debug_arrays.update({f"{prefix}{key}": value for key, value in arrays.items()})

        snapshot("raw_")
        timing_calibration_start = time.time()
        keypoint_thresholds, calibration_diag = self._calibrate_keypoint_confidence_thresholds(
            detections_by_frame,
            coords,
            groups,
            label_order,
            num_keypoints,
            object_boxes=object_boxes,
        )
        rejected_by_calibration = self._apply_keypoint_confidence_thresholds(
            detections_by_frame, keypoint_thresholds
        )
        self._timing_diag["calibration_sec"] = float(time.time() - timing_calibration_start)
        calibration_diag["thresholds"] = [float(v) for v in keypoint_thresholds.tolist()]
        calibration_diag["rejected_points"] = int(rejected_by_calibration)
        if calibration_diag.get("raised"):
            raised_msg = ", ".join(
                f"{label} {item['from']:.2f}->{item['to']:.2f}"
                for label, item in calibration_diag["raised"].items()
            )
            self._log(
                f"[keypoint calibration] raised confidence thresholds from anchor self-check: "
                f"{raised_msg}; rejected {rejected_by_calibration} low-confidence point(s)"
            )
        snapshot()
        return calibration_diag, debug_arrays

    def _anchor_confidence_samples(self, detections_by_frame, anchors, groups, size, boxes):
        """Match instances once per frame, then pool errors within unordered landmark sets."""
        family = {index: index for index in range(size)}
        for members in getattr(self, "_unordered_keypoint_groups", []):
            family.update(dict.fromkeys(members, min(members)))
        observations = [[] for _ in range(size)]
        total = np.zeros(size, dtype=np.int64)
        annotated = np.flatnonzero(np.isfinite(anchors).all(axis=2).any(axis=1))
        for frame_idx in annotated:
            frame = anchors[frame_idx]
            box = boxes[frame_idx] if boxes is not None and frame_idx < len(boxes) else None
            centers, targets = [], []
            for group_idx, group in enumerate(groups):
                target = frame[group]
                valid = np.isfinite(target).all(axis=1)
                if not valid.any():
                    continue
                for idx in np.flatnonzero(valid):
                    total[family[idx]] += 1
                center, _ = self._object_box_center_size_for_group(box, group_idx)
                if not np.isfinite(center).all():
                    center = self._target_center_for_anchor_group(frame, group_idx, group)
                if np.isfinite(center).all():
                    centers.append(center)
                    targets.append((target, valid))
            detections = [
                d
                for d in detections_by_frame[frame_idx]
                if not d.get("fallback", False) and np.isfinite(d.get("center", np.nan)).all()
            ]
            if not centers or not detections:
                continue
            predicted = np.asarray([d["center"] for d in detections])
            cost = np.linalg.norm(np.asarray(centers)[:, None] - predicted[None, :], axis=2)
            for i, j in self._linear_assignment(cost):
                target, valid = targets[i]
                detection = detections[j]
                points = np.asarray(detection.get("keypoints"), dtype=np.float32)
                scores = np.asarray(detection.get("confidence"), dtype=np.float32)
                if points.shape != target.shape or scores.shape != (len(target),):
                    continue
                for channel, label in self._overwrite_pairs_with_unordered_groups(points, target, valid):
                    error = float(np.linalg.norm(points[channel] - target[label]))
                    score = float(scores[channel])
                    if np.isfinite(error) and np.isfinite(score):
                        observations[family[channel]].append((error, score))
        return [(observations[family[i]], int(total[family[i]])) for i in range(size)]

    def _calibrate_keypoint_confidence_thresholds(
        self,
        detections_by_frame: list[list[dict]],
        anchor_coords: np.ndarray,
        groups: list[list[int]],
        label_order: list[str],
        num_keypoints: int,
        object_boxes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        base_threshold = float(self.keypoint_min_confidence)
        thresholds = np.full(int(num_keypoints), base_threshold, dtype=np.float32)
        target_px = float(
            os.environ.get(
                "BEHAVEAGENT_POSE_CALIBRATION_TARGET_PX",
                str(max(40.0, self._match_gate_px() * 2.0)),
            )
        )
        max_px = float(os.environ.get("BEHAVEAGENT_POSE_CALIBRATION_MAX_PX", str(target_px * 2.0)))
        min_samples = int(os.environ.get("BEHAVEAGENT_POSE_CALIBRATION_MIN_SAMPLES", "6"))
        min_keep_frac = float(os.environ.get("BEHAVEAGENT_POSE_CALIBRATION_MIN_KEEP_FRAC", "0.15"))
        candidates = np.asarray(
            sorted({base_threshold, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90}),
            dtype=np.float32,
        )
        center_indices = {
            int(idx) for idx in getattr(self, "_center_keypoint_local_indices", []) if idx is not None
        }
        report: dict = {
            "enabled": True,
            "base_threshold": base_threshold,
            "target_px": target_px,
            "max_px": max_px,
            "min_samples": min_samples,
            "min_keep_frac": min_keep_frac,
            "per_keypoint": {},
            "raised": {},
        }

        n_frames = min(len(detections_by_frame), anchor_coords.shape[0])
        samples = self._anchor_confidence_samples(
            detections_by_frame, anchor_coords[:n_frames], groups, num_keypoints, object_boxes
        )
        for local_idx, (rows, total) in enumerate(samples):
            label = self._local_keypoint_label(local_idx, groups, label_order)
            missing = total - len(rows)
            errors = [err for err, _ in rows]
            item: dict = {
                "label": label,
                "samples": int(len(rows)),
                "missing_samples": int(missing),
                "selected_threshold": base_threshold,
                "base_error": self._error_stats(errors),
                "reason": "ok",
            }
            if local_idx in center_indices and bool(
                getattr(self, "_single_keypoint_detector_center_active", False)
            ):
                item["reason"] = "center_keypoint_uses_detector_center"
                report["per_keypoint"][label] = item
                continue
            if len(rows) < min_samples:
                item["reason"] = "insufficient_samples"
                report["per_keypoint"][label] = item
                continue
            base_p95 = float(item["base_error"].get("p95_px", 0.0))
            base_max = float(item["base_error"].get("max_px", 0.0))
            if base_p95 <= target_px and base_max <= max_px:
                item["reason"] = "base_within_target"
                report["per_keypoint"][label] = item
                continue

            min_keep = min(len(rows), max(3, int(math.ceil(float(len(rows)) * min_keep_frac))))
            candidate_items: list[dict] = []
            for threshold in candidates:
                kept = [err for err, conf in rows if conf >= float(threshold)]
                candidate_items.append(
                    {
                        "threshold": float(threshold),
                        "kept": int(len(kept)),
                        "error": self._error_stats(kept),
                    }
                )
            item["candidates"] = candidate_items
            viable = [
                cand
                for cand in candidate_items
                if cand["kept"] >= min_keep
                and cand["error"].get("p95_px", float("inf")) <= target_px
                and cand["error"].get("max_px", float("inf")) <= max_px
            ]
            if viable:
                selected = min(viable, key=lambda cand: cand["threshold"])
            else:
                enough = [
                    cand
                    for cand in candidate_items
                    if cand["kept"] >= min_keep and cand["error"].get("n", 0) > 0
                ]
                selected = (
                    min(
                        enough,
                        key=lambda cand: (
                            cand["error"].get("p95_px", float("inf")),
                            cand["error"].get("max_px", float("inf")),
                        ),
                    )
                    if enough
                    else None
                )
            if selected is not None and float(selected["threshold"]) > base_threshold + 1e-6:
                thresholds[local_idx] = float(selected["threshold"])
                item["selected_threshold"] = float(selected["threshold"])
                item["selected_error"] = selected["error"]
                item["selected_kept"] = int(selected["kept"])
                item["reason"] = "raised_threshold"
                report["raised"][label] = {
                    "from": base_threshold,
                    "to": float(selected["threshold"]),
                    "base_p95_px": base_p95,
                    "base_max_px": base_max,
                    "selected_p95_px": float(selected["error"].get("p95_px", float("nan"))),
                    "selected_max_px": float(selected["error"].get("max_px", float("nan"))),
                    "kept": int(selected["kept"]),
                    "samples": int(len(rows)),
                }
            report["per_keypoint"][label] = item
        return thresholds, report

    @staticmethod
    def _apply_keypoint_confidence_thresholds(
        detections_by_frame: list[list[dict]],
        thresholds: np.ndarray,
    ) -> int:
        thresholds = np.asarray(thresholds, dtype=np.float32)
        rejected = 0
        for detections in detections_by_frame:
            for det in detections:
                keypoints = np.asarray(det.get("keypoints"), dtype=np.float32)
                confidence = np.asarray(det.get("confidence"), dtype=np.float32)
                if keypoints.ndim != 2 or confidence.ndim != 1:
                    continue
                n = min(keypoints.shape[0], confidence.shape[0], thresholds.shape[0])
                if n <= 0:
                    continue
                keypoints = keypoints.copy()
                confidence = confidence.copy()
                low = confidence[:n] < thresholds[:n]
                low &= ~np.isnan(keypoints[:n]).any(axis=1)
                if np.any(low):
                    keypoints[:n][low] = np.nan
                    confidence[:n][low] = 0.0
                    rejected += int(np.count_nonzero(low))
                    det["keypoints"] = keypoints
                    det["confidence"] = confidence.astype(np.float32)
        return rejected
