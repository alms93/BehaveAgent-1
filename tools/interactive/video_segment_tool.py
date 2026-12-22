"""Segment video from seed points and save masks, overlays and cropped output."""

import base64
import json
import math
import os
import re
import time
import warnings
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from core.file_store import atomic_save_array, atomic_write_json
from core.mask_store import save_mask_h5d
from core.tracking_progress import (
    emit_tracking_progress,
    tracking_diagnostic,
    tracking_diagnostics_enabled,
)
from core.video_io import video_capture
from neurosam.checkpoint import checkpoint_path
from tools.interactive.grounding_common import normalized_999_to_pixel as _normalized_999_to_pixel
from tools.interactive.segmentation_rendering import (
    build_roi_videos,
    inclusive_bounds,
    normalized_mask,
    render_mask_track,
    render_roi,
)


def _get_neurosam_session_class():
    """Lazy import to avoid loading hydra/torch at app startup."""
    from neurosam.session import NeuroSamSession

    return NeuroSamSession


class VideoSegmenter:
    """
    Segments objects in videos using SEED-VL API or local Molmo to seed prompt
    points, then NeuroSAM for mask propagation.
    Points are seeded once on the first frame, then NeuroSAM propagates masks across all frames
    without chunking.

    PaintPoint segmentation is intentionally handled outside this class by the
    native PaintPoint hybrid mask-plus-point or object-bbox paths.
    """

    def __init__(
        self,
        checkpoint=None,
        debug=None,
        grounding_backend: str | None = None,
        use_superresolution_for_grounding: bool = False,
        grounding_superresolution_scale: int = 4,
    ):
        self.checkpoint = str(checkpoint_path(checkpoint))
        if debug is None:
            env_val = os.environ.get("VIDEO_SEGMENT_DEBUG", "0").strip().lower()
            self.debug = env_val in {"1", "true", "yes", "on"} or tracking_diagnostics_enabled()
        else:
            self.debug = bool(debug)

        gb = str(grounding_backend or os.environ.get("TRACKING_GROUNDING_BACKEND", "gemini")).strip().lower()
        if gb == "molmo_video":
            gb = "molmo"
        self.grounding_backend = gb
        self.use_superresolution_for_grounding = bool(use_superresolution_for_grounding)
        self.grounding_superresolution_scale = 2 if int(grounding_superresolution_scale) == 2 else 4

        self.seed_vl_api_url = os.environ.get(
            "SEED_VL_API_URL",
            "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
        )
        self.seed_vl_api_key = os.environ.get("SEED_VL_API_KEY")
        self.seed_vl_model = os.environ.get("SEED_VL_VERSION", "doubao-1-5-thinking-vision-pro-250428")
        self._session = None
        self._grounding_helper = None
        self._printed_seed_prompt = False
        self._printed_molmo_seed_prompt = False

        if self.debug:
            tracking_diagnostic(
                f"[DEBUG] VideoSegmenter initialized (NeuroSAM backend, "
                f"seed grounding={self.grounding_backend})"
            )

    def _uses_molmo_for_seeds(self) -> bool:
        return self.grounding_backend == "molmo"

    def _uses_gemini_for_seeds(self) -> bool:
        return self.grounding_backend == "gemini"

    def _get_gemini_pointer(self):
        """Lazily create the Gemini JSON client used for NeuroSAM seed clicks."""
        pointer = getattr(self, "_gemini_pointer", None)
        if pointer is None:
            from tools.interactive.gemini_pointing import GeminiJsonPointer

            pointer = GeminiJsonPointer()
            pointer._ensure_loaded()
            self._gemini_pointer = pointer
        return pointer

    def _get_grounding_helper(self):
        """Lazily create and cache a GroundingTracking instance for Molmo seeds."""
        if self._grounding_helper is None:
            from tools.interactive.grounding_tool import GroundingTracking

            self._grounding_helper = GroundingTracking(
                grounding_backend="molmo",
                use_superresolution_for_grounding=self.use_superresolution_for_grounding,
                grounding_superresolution_scale=self.grounding_superresolution_scale,
            )
            self._grounding_helper._ensure_backend_ready()
        return self._grounding_helper

    def _debug_print(self, msg: str):
        if self.debug:
            tracking_diagnostic(msg)

    def _print_seed_prompt_once(self, prompt: str):
        if self._printed_seed_prompt:
            return
        tracking_diagnostic(f"[Seed VL] First segmentation prompt:\n{prompt}")
        self._printed_seed_prompt = True

    def _print_molmo_seed_prompt_once(self, prompt: str):
        if self._printed_molmo_seed_prompt:
            return
        tracking_diagnostic(f"[Molmo] First segmentation prompt:\n{prompt}")
        self._printed_molmo_seed_prompt = True

    def _reject_paintpoint_neurosam_segmentation(self):
        if self.grounding_backend == "paintpoint":
            raise RuntimeError(
                "PaintPoint segmentation uses the native PaintPoint hybrid mask/bbox path, "
                "not VideoSegmenter/NeuroSAM seed segmentation."
            )

    @staticmethod
    def map_roi_point_to_raw(point: List[float] | Tuple[float, float], frame_transform: dict | None):
        """Map a point from ROI-video coordinates back into raw-video coordinates."""
        if frame_transform is None or frame_transform.get("missing") or point is None or len(point) != 2:
            return [math.nan, math.nan]
        try:
            x = float(point[0])
            y = float(point[1])
        except Exception:
            return [math.nan, math.nan]
        return [
            x - float(frame_transform.get("roi_offset_x", 0)) + float(frame_transform["crop_x1"]),
            y - float(frame_transform.get("roi_offset_y", 0)) + float(frame_transform["crop_y1"]),
        ]

    @classmethod
    def map_roi_points_array_to_raw(cls, points_by_frame, frame_transforms: List[dict]):
        """Map a sequence of ROI points back to raw-video coordinates frame-by-frame."""
        remapped = []
        for idx, point in enumerate(points_by_frame):
            transform = frame_transforms[idx] if idx < len(frame_transforms) else None
            remapped.append(cls.map_roi_point_to_raw(point, transform))
        return np.asarray(remapped, dtype=np.float32)

    _build_roi_videos = staticmethod(build_roi_videos)

    @property
    def session(self):
        if self._session is None:
            with warnings.catch_warnings():
                if not tracking_diagnostics_enabled():
                    warnings.filterwarnings(
                        "ignore",
                        message=r"cannot import name '_C' from 'sam2'.*",
                        category=UserWarning,
                    )
                NeuroSamSession = _get_neurosam_session_class()
                session = NeuroSamSession()
                session.load_model(self.checkpoint)
                self._session = session
            self._debug_print(f"[DEBUG] NeuroSAM loaded from {self.checkpoint}")
            self._debug_print(f"[DEBUG] Device: {self._session.device}")
        return self._session

    # Seed VL — obtain prompt points from a frame + text description

    def get_first_frame(self, video_path: str) -> np.ndarray:
        with video_capture(video_path) as cap:
            ret, frame = cap.read()
        if not ret:
            raise RuntimeError(f"Could not read first frame from {video_path}")
        return frame

    def call_seed_vl(
        self,
        frame: np.ndarray,
        user_description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ):
        """Return (pos_points, neg_point, raw_message) from Seed VL."""
        from PIL import Image

        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        buf = BytesIO()
        img_pil.save(buf, format="JPEG")
        data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

        prompt = self._seed_vl_build_prompt(
            user_description,
            expected_count=expected_count,
            seeds_per_object=seeds_per_object,
        )
        self._print_seed_prompt_once(prompt)
        self._debug_print(f"[DEBUG] Seed VL prompt: {prompt}")

        payload = {
            "model": self.seed_vl_model,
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
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.seed_vl_api_key}",
        }
        resp = requests.post(self.seed_vl_api_url, headers=headers, json=payload)
        if resp.status_code != 200:
            raise RuntimeError(f"Seed VL API error: {resp.status_code} {resp.text}")

        message = resp.json()["choices"][0]["message"]["content"]
        h, w = frame.shape[:2]
        pos_points, neg_point = self._parse_seed_vl_message(message, w, h)

        if not pos_points:
            raise RuntimeError(f"Seed VL returned no valid <point> tags in: {message}")
        self._debug_print(f"[DEBUG] Seed VL pos points (px): {pos_points}")
        if neg_point:
            self._debug_print(f"[DEBUG] Seed VL neg point (px): {neg_point}")
        return pos_points, neg_point, message

    def resolve_seed_points(
        self,
        frame: np.ndarray,
        user_description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ) -> tuple[list[list[int]], list[int] | None, str]:
        """NeuroSAM seed clicks: SEED-VL API or local Molmo, matching tracking grounding_backend.

        expected_count: number of distinct instances matching user_description.
        seeds_per_object: positive points to place on each instance (only honored
            when expected_count == 1; multi-instance always uses 1 point each).
        """
        self._reject_paintpoint_neurosam_segmentation()
        if self._uses_gemini_for_seeds():
            return self._get_gemini_pointer().seed_points(
                frame,
                user_description,
                expected_count=expected_count,
                seeds_per_object=seeds_per_object,
            )
        if self._uses_molmo_for_seeds():
            return self._call_molmo_segmentation_seeds(frame, user_description, expected_count=expected_count)
        return self.call_seed_vl(
            frame,
            user_description,
            expected_count=expected_count,
            seeds_per_object=seeds_per_object,
        )

    def resolve_seed_points_batch(
        self,
        frames: list[np.ndarray],
        user_description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ) -> list[tuple[list[list[int]], list[int] | None] | None]:
        """Batch seed grounding for many frames at once.

        SEED-VL: fires all API calls concurrently via aiohttp + asyncio.gather
        (same pattern as the keypoint grounding tool).
        Molmo: sequential with cached model (GPU-bound, can't parallelize).

        Returns a list parallel to ``frames``. Each entry is
        ``(pos_points, neg_point)`` or ``None`` if grounding failed.
        """
        n = len(frames)
        if n == 0:
            return []
        self._reject_paintpoint_neurosam_segmentation()

        if self._uses_gemini_for_seeds():
            return self._get_gemini_pointer().seed_points_batch(
                frames,
                user_description,
                expected_count=expected_count,
                seeds_per_object=seeds_per_object,
            )

        if self._uses_molmo_for_seeds():
            from tqdm import tqdm as _tqdm

            results: list[tuple | None] = []
            for frame in _tqdm(
                frames,
                desc="seed grounding (Molmo)",
                disable=not tracking_diagnostics_enabled(),
            ):
                try:
                    pos, neg, _ = self._call_molmo_segmentation_seeds(
                        frame,
                        user_description,
                        expected_count=expected_count,
                    )
                    results.append((pos, neg) if pos else None)
                except Exception:
                    results.append(None)
            return results

        return self._seed_vl_batch_async(
            frames,
            user_description,
            expected_count=expected_count,
            seeds_per_object=seeds_per_object,
        )

    @staticmethod
    def _seed_prompt_main_subject(target: str) -> str:
        """Use the head noun phrase before ' with ...' for centroid wording (avoids tail in the click line)."""
        t = " ".join(str(target or "").strip().split())
        low = t.lower()
        i = low.find(" with ")
        if i != -1:
            return t[:i].strip() or t
        return t or "target object"

    def _seed_vl_build_prompt(
        self,
        user_description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ) -> str:
        target = " ".join(str(user_description or "target object").strip().split()) or "target object"
        main = self._seed_prompt_main_subject(target)
        n = max(1, int(expected_count))
        # Multiple-seeds-per-object only applies to single-instance prompts.
        # When multiple instances share a phrase we keep 1 point per instance
        # to avoid needing per-instance grouping syntax in the response.
        k = max(1, int(seeds_per_object)) if n == 1 else 1
        if n == 1 and k == 1:
            pos_line = (
                f"Place exactly one positive <point>x y</point> near the visual center of {main}, "
                "on the visible interior/surface of the target and away from ambiguous boundaries, shadows, holes, or neighboring objects."
            )
        elif n == 1 and k > 1:
            pos_line = (
                f"Place exactly {k} positive <point>x y</point> tags spread across the visible surface of {main}. "
                "Use interior points in different regions of the same target; avoid ambiguous boundaries, shadows, holes, and neighboring objects."
            )
        else:
            pos_line = (
                f"There are {n} distinct instances matching this description. Place exactly {n} positive "
                f"<point>x y</point> tags — one per instance — each near the visual center/interior of one {main}. "
                f"Each <point> must point to a different instance."
            )
        return (
            f"Output positive and negative prompt points for segmentation of: {target}\n\n"
            f"Locate the subject: {target}.\n"
            f"{pos_line}\n"
            f"Place exactly one negative point <neg>x y</neg> — prefer a nearby distractor "
            f"(similar object, neighboring {target}, or adjacent non-target region). "
            f"If none exists, use clear background.\n\n"
            f"Use normalized coordinates (0–999)."
        )

    def _parse_seed_vl_message(
        self, message: str, w: int, h: int
    ) -> tuple[list[list[int]], list[int] | None]:
        pos_points: list[list[int]] = []
        for m in re.finditer(r"<point>(\-?\d+(?:\.\d+)?)\s+(\-?\d+(?:\.\d+)?)</point>", message):
            x_px = int(round(_normalized_999_to_pixel(float(m.group(1)), w)))
            y_px = int(round(_normalized_999_to_pixel(float(m.group(2)), h)))
            pos_points.append([x_px, y_px])
        neg_point: list[int] | None = None
        neg_m = re.search(r"<neg>(\-?\d+(?:\.\d+)?)\s+(\-?\d+(?:\.\d+)?)</neg>", message)
        if neg_m:
            neg_point = [
                int(round(_normalized_999_to_pixel(float(neg_m.group(1)), w))),
                int(round(_normalized_999_to_pixel(float(neg_m.group(2)), h))),
            ]
        return pos_points, neg_point

    def _seed_vl_batch_async(
        self,
        frames: list[np.ndarray],
        user_description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ) -> list[tuple[list[list[int]], list[int] | None] | None]:
        import asyncio

        import aiohttp
        from PIL import Image

        prompt = self._seed_vl_build_prompt(
            user_description,
            expected_count=expected_count,
            seeds_per_object=seeds_per_object,
        )
        self._print_seed_prompt_once(prompt)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.seed_vl_api_key}",
        }

        def _encode(frame: np.ndarray) -> tuple[str, int, int]:
            h, w = frame.shape[:2]
            img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            buf = BytesIO()
            img_pil.save(buf, format="JPEG")
            data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
            return data_url, w, h

        encoded = [_encode(f) for f in frames]

        async def _call_one(session: aiohttp.ClientSession, idx: int):
            data_url, w, h = encoded[idx]
            payload = {
                "model": self.seed_vl_model,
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
            try:
                async with session.post(self.seed_vl_api_url, headers=headers, json=payload) as resp:
                    if resp.status != 200:
                        return None
                    data = await resp.json()
                    message = data["choices"][0]["message"]["content"]
                    pos, neg = self._parse_seed_vl_message(message, w, h)
                    if not pos:
                        return None
                    self._debug_print(f"[DEBUG] Seed VL [{idx}] pos={pos}" + (f" neg={neg}" if neg else ""))
                    return (pos, neg)
            except Exception:
                return None

        async def _run_all():
            timeout = aiohttp.ClientTimeout(total=300)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                tasks = [_call_one(session, i) for i in range(len(frames))]
                return await asyncio.gather(*tasks)

        tracking_diagnostic(f"[Seed VL] Firing {len(frames)} concurrent API calls …")
        loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(loop)
            results = loop.run_until_complete(_run_all())
        finally:
            loop.close()
        ok = sum(1 for r in results if r is not None)
        tracking_diagnostic(f"[Seed VL] {ok}/{len(frames)} frames grounded successfully.")
        return list(results)

    def _call_molmo_segmentation_seeds(
        self,
        frame: np.ndarray,
        user_description: str,
        expected_count: int = 1,
    ) -> tuple[list[list[int]], list[int] | None, str]:
        gt = self._get_grounding_helper()
        prepared, sr_meta = gt._prepare_grounding_frames([frame])
        f = prepared[0]
        max_pts = int(os.environ.get("NEUROSAM_MOLMO_SEED_MAX_POINTS", "16"))
        target = " ".join(str(user_description or "target object").strip().split()) or "target object"
        main = VideoSegmenter._seed_prompt_main_subject(target)
        n = max(1, int(expected_count))
        if n == 1:
            pos_count_clause = (
                f"Output exactly one point near the visual center/interior of {main}, "
                "away from ambiguous boundaries, shadows, holes, and neighboring objects."
            )
        else:
            pos_count_clause = (
                f"There are {n} distinct instances. Output exactly {n} points — one per instance — "
                f"each near the visual center/interior of one {main}."
            )
        pos_prompt = (
            f"Target object class/description: {target}. "
            f"{pos_count_clause} "
            "Also choose one negative point on a nearby distractor when possible: a similar-looking non-target object, "
            "another animal/object close to the target, or adjacent non-target region."
        )
        self._print_molmo_seed_prompt_once(pos_prompt)
        self._debug_print(f"[DEBUG] Molmo segmentation seed prompt: {pos_prompt}")
        raw_pos = gt.molmo_grounder.ground_frame(f, pos_prompt, max_points=max_pts)
        if not raw_pos:
            raise RuntimeError(f"Molmo returned no seed points for segmentation: {user_description!r}")
        mapped_pos = gt._map_detections_to_source_resolution([raw_pos], sr_meta)
        h, w = frame.shape[:2]
        pos_points: list[list[int]] = []
        for p in mapped_pos[0]:
            if p is None or len(p) < 2:
                continue
            x = int(round(float(np.asarray(p).reshape(-1)[0])))
            y = int(round(float(np.asarray(p).reshape(-1)[1])))
            x = int(np.clip(x, 0, max(0, w - 1)))
            y = int(np.clip(y, 0, max(0, h - 1)))
            pos_points.append([x, y])
        if not pos_points:
            raise RuntimeError(f"Molmo seed mapping produced no valid points for: {user_description!r}")
        neg_prompt = (
            "Point to exactly one pixel on obvious background or a clear non-target region "
            f"that is clearly not part of: {user_description}."
        )
        neg_point: list[int] | None = None
        try:
            raw_neg = gt.molmo_grounder.ground_frame(f, neg_prompt, max_points=1)
            if raw_neg:
                mapped_neg = gt._map_detections_to_source_resolution([raw_neg], sr_meta)
                if mapped_neg and mapped_neg[0]:
                    p = mapped_neg[0][0]
                    nx = int(round(float(np.asarray(p).reshape(-1)[0])))
                    ny = int(round(float(np.asarray(p).reshape(-1)[1])))
                    nx = int(np.clip(nx, 0, max(0, w - 1)))
                    ny = int(np.clip(ny, 0, max(0, h - 1)))
                    neg_point = [nx, ny]
        except Exception:
            neg_point = None
        self._debug_print(f"[DEBUG] Molmo pos points (px): {pos_points}")
        if neg_point:
            self._debug_print(f"[DEBUG] Molmo neg point (px): {neg_point}")
        return pos_points, neg_point, ""

    # Main segmentation pipeline

    @staticmethod
    def _coerce_seed_point_groups(points, seed_pos_groups=None) -> list[list[list[int]]]:
        """Normalize prompt points into object groups.

        In the public segmentation path, multiple positive points describe one
        target object unless the caller explicitly supplies grouped seeds.
        """

        def _as_point(value) -> list[int] | None:
            try:
                arr = np.asarray(value, dtype=float).reshape(-1)
            except Exception:
                return None
            if arr.size < 2 or not np.isfinite(arr[:2]).all():
                return None
            return [int(round(float(arr[0]))), int(round(float(arr[1])))]

        if seed_pos_groups is not None:
            groups: list[list[list[int]]] = []
            for group in seed_pos_groups:
                pts = [_as_point(pt) for pt in (group or [])]
                pts = [pt for pt in pts if pt is not None]
                if pts:
                    groups.append(pts)
            return groups

        if points is None:
            return []
        if isinstance(points, np.ndarray):
            if points.ndim == 1:
                points = [points.tolist()]
            else:
                points = points.tolist()
        if (
            isinstance(points, (tuple, list))
            and len(points) == 2
            and all(isinstance(v, (int, float, np.integer, np.floating)) for v in points)
        ):
            points = [points]

        pts = [_as_point(pt) for pt in (points or [])]
        pts = [pt for pt in pts if pt is not None]
        return [pts] if pts else []

    @staticmethod
    def _anchor_mask_mode() -> str:
        """How anchor-frame masks are made: ``clip_memory`` (default) or ``prompt``.

        ``prompt`` reads the mask NeuroSAM draws from the seed points alone. ``clip_memory`` prompts at the anchor,
        propagates to the end of the clip, then carries the last mask back to the anchor through the reversed clip,
        so the anchor mask comes from video memory. Thin dark structures that touch the animal in one frame
        (neighbours' tails, robot legs, arena edges) are then far less often pulled into its mask.
        """
        mode = str(os.environ.get("NEUROSAM_ANCHOR_MASK_MODE", "clip_memory")).strip().lower()
        return mode if mode in {"clip_memory", "prompt"} else "clip_memory"

    @staticmethod
    def _anchor_mask_cleanup_enabled() -> bool:
        """Drop mask pieces that lie away from the animal's main piece (default on)."""
        return str(os.environ.get("NEUROSAM_ANCHOR_MASK_CLEANUP", "1")).strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    @staticmethod
    def _carry_masks_back_to_anchor(
        session, frames_bgr, anchor_idx: int, end_idx: int, end_masks: dict
    ) -> dict:
        """Prompt the reversed clip (end -> anchor) with the propagated end masks; return the masks at the anchor."""
        reversed_clip = list(frames_bgr[int(anchor_idx) : int(end_idx) + 1])[::-1]
        if len(reversed_clip) < 2:
            return {}
        session.load_frames(reversed_clip)
        added = 0
        for obj_id, mask in (end_masks or {}).items():
            m = np.asarray(mask) > 0
            if not m.any():
                continue
            session.add_mask(0, obj_id=int(obj_id), mask=m)
            added += 1
        if not added:
            return {}
        last = len(reversed_clip) - 1
        out: dict = {}
        for frame_idx, mask_dict in session.iter_tracking(
            start_frame_idx=0, reverse=False, show_progress=False
        ):
            if int(frame_idx) == last:
                out = mask_dict
        return out

    @staticmethod
    def _seed_points_with_cross_negatives(seed_groups, group_index, shared_negative):
        """Positive seeds for one object plus negatives from the OTHER objects.

        Using each other instance's positive seeds as negative prompt points tells
        NeuroSAM those regions belong to a different object, so visually-identical
        instances get separated instead of both collapsing onto one. A coincidence
        guard skips any cross-negative that sits on top of this object's own
        positives — that would be a contradictory seed, which is exactly the
        failure mode when grounding placed two instances' seeds on one animal.
        """
        group = seed_groups[group_index]
        points = [list(p) for p in group]
        labels = [1] * len(group)
        if shared_negative is not None:
            points.append(list(shared_negative))
            labels.append(0)
        min_sep_sq = float(os.environ.get("SPARSE_SEG_CROSS_NEG_MIN_DIST_PX", "12")) ** 2
        for j, other in enumerate(seed_groups):
            if j == group_index:
                continue
            for pt in other:
                if all(
                    (float(pt[0]) - float(p[0])) ** 2 + (float(pt[1]) - float(p[1])) ** 2 >= min_sep_sq
                    for p in group
                ):
                    points.append(list(pt))
                    labels.append(0)
        return points, labels

    @contextmanager
    def _seeded_session(self, groups, negative, anchor, *, video_path=None, frames=None):
        """Keep the model loaded but release frame buffers even if propagation fails."""
        session = self.session
        try:
            if video_path is None:
                session.load_frames(frames)
            else:
                session.load_video(video_path)
            for index, group in enumerate(groups):
                points, labels = self._seed_points_with_cross_negatives(groups, index, negative)
                session.add_points(anchor, obj_id=index, points=points, labels=labels)
                if video_path is not None:
                    self._debug_print(f"[DEBUG] Object {index}: pos={group}  negatives={labels.count(0)}")
            yield session
        finally:
            session.close_video()

    def _propagate_video(self, session, video_path: str, total_frames: int) -> dict[int, dict]:
        self._debug_print(f"[DEBUG] Propagating through {total_frames} frames...")
        mask_store: Dict[int, dict] = {}
        emit_tracking_progress(
            "initial_grounding",
            grounding_stage="segmenting_video",
            video=os.path.basename(video_path),
            current=0,
            total=total_frames,
            skippable=False,
        )
        for frame_idx, mask_dict in session.iter_tracking(start_frame_idx=0, reverse=False):
            mask_store[frame_idx] = mask_dict
            if frame_idx % 50 == 0 or frame_idx == total_frames - 1:
                emit_tracking_progress(
                    "initial_grounding",
                    grounding_stage="segmenting_video",
                    video=os.path.basename(video_path),
                    current=frame_idx + 1,
                    total=total_frames,
                    skippable=False,
                )
        emit_tracking_progress("done")
        return mask_store

    def segment_video(
        self,
        video_path: str,
        points: Optional[List[List[int]]] = None,
        user_description: Optional[str] = None,
        negative_point: Optional[List[int]] = None,
        per_frame_points=None,
        output_dir: str = "segmented_videos",
        mask_output_dir: Optional[str] = None,
        generate_roi_videos: bool = True,
        roi_render_mode: str = "masked_white",
        seed_pos_groups: list[list[list[int]]] | None = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Segment a video using NeuroSAM.

        Seed points are added on frame 0, then masks propagate across all frames
        in a single forward pass — no chunking needed.

        Returns a dict matching the legacy output contract so downstream tools
        (browse_mask_data, python_repl, etc.) keep working unchanged.
        """
        video_path = str(Path(video_path).expanduser().resolve())
        self._debug_print(f"[DEBUG] Segmenting: {video_path}")

        with video_capture(video_path) as cap:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(width, height, total_frames) <= 0:
            raise RuntimeError(f"Could not read video dimensions or frame count for {video_path}")

        video_name = Path(video_path).stem
        output_path = str((Path(video_path).parent / f"{video_name}_segmented.mp4").resolve())

        if mask_output_dir:
            video_dir = Path(mask_output_dir).expanduser().resolve()
        else:
            video_dir = (Path(video_path).expanduser().resolve().parent / f"{video_name}_masks").resolve()
        video_dir.mkdir(parents=True, exist_ok=True)

        if per_frame_points is not None and len(per_frame_points):
            first = per_frame_points[0]
            if isinstance(first, np.ndarray):
                first = first.tolist()
            if isinstance(first, list):
                if len(first) == 2 and all(isinstance(v, (int, float)) for v in first):
                    first = [first]
                points = first
        if isinstance(points, np.ndarray):
            points = points.tolist()
        if seed_pos_groups is None and not points and user_description:
            frame = self.get_first_frame(video_path)
            points, neg, _ = self.resolve_seed_points(frame, user_description)
            if negative_point is None:
                negative_point = neg

        if not points and seed_pos_groups is None:
            raise RuntimeError("No seed points. Provide points, per_frame_points, or a user_description.")
        seed_groups = self._coerce_seed_point_groups(points, seed_pos_groups=seed_pos_groups)
        if not seed_groups:
            raise RuntimeError("No valid positive seed points were available for segmentation.")
        points_used = list(points) if points else [point for group in seed_groups for point in group]
        with self._seeded_session(seed_groups, negative_point, 0, video_path=video_path) as session:
            mask_store = self._propagate_video(session, video_path, total_frames)

        areas_arr, cents_arr, bboxes_arr, masks_arr = render_mask_track(
            video_path,
            output_path,
            mask_store,
            total_frames=total_frames,
            object_count=len(seed_groups),
            width=width,
            height=height,
            fps=fps,
        )
        num_frames, max_m = areas_arr.shape

        areas_path = video_dir / "segmentation_areas.npy"
        cents_path = video_dir / "segmentation_centroids.npy"
        bboxes_path = video_dir / "segmentation_bboxes.npy"
        masks_path = video_dir / "segmentation_masks.h5d"

        atomic_save_array(areas_path, areas_arr)
        atomic_save_array(cents_path, cents_arr)
        atomic_save_array(bboxes_path, bboxes_arr)
        masks_path = Path(
            save_mask_h5d(
                masks_path,
                masks=masks_arr,
                areas=areas_arr,
                centroids=cents_arr,
                bboxes=bboxes_arr,
                attrs={
                    "video_name": video_name,
                    "total_frames": int(num_frames),
                    "height": int(height),
                    "width": int(width),
                    "max_masks": int(max_m),
                },
            )
        )

        roi_video_paths = {}
        roi_transforms = {}
        roi_transforms_path = None
        if generate_roi_videos and masks_arr.size > 0:
            try:
                roi_video_paths, roi_transforms = self._build_roi_videos(
                    video_path=video_path,
                    masks_arr=masks_arr,
                    bboxes_arr=bboxes_arr,
                    fps=fps,
                    margin=int(os.environ.get("ROI_VIDEO_MARGIN_PX", "20")),
                    roi_render_mode=roi_render_mode,
                )
                target = video_dir / "roi_transforms.json"
                atomic_write_json(target, roi_transforms, newline=False)
                roi_transforms_path = target
            except Exception as e:
                self._debug_print(f"[DEBUG] ROI video generation failed: {e}")

        # Metadata
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        metadata_path = video_dir / "metadata.json"
        metadata = {}
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

        metadata["segmentation"] = {
            "timestamp": timestamp,
            "model": "neurosam",
            "checkpoint": os.path.basename(self.checkpoint),
            "user_description": user_description,
            "negative_point": negative_point,
            "seed_frame": 0,
            "points_used": points_used,
            "files": {
                "areas": str(areas_path),
                "centroids": str(cents_path),
                "bboxes": str(bboxes_path),
                "masks": str(masks_path),
            },
            "roi_videos": roi_video_paths,
            "roi_transforms": str(roi_transforms_path) if roi_transforms_path else None,
            "data_shapes": {
                "areas": str(areas_arr.shape),
                "centroids": str(cents_arr.shape),
                "bboxes": str(bboxes_arr.shape),
                "masks": str(masks_arr.shape),
            },
        }
        atomic_write_json(metadata_path, metadata, newline=False)

        tracking_diagnostic(f"Segmentation complete. {num_frames} frames. Saved to: {output_path}")

        return {
            "success": True,
            "segmented_video": output_path,
            "frames_processed": num_frames,
            "model_used": "neurosam",
            "user_description": user_description,
            "negative_point": negative_point,
            "points_used": points_used,
            "mask_data": {
                "areas": str(areas_path),
                "centroids": str(cents_path),
                "bboxes": str(bboxes_path),
                "masks": str(masks_path),
            },
            "roi_data": {
                "videos": roi_video_paths,
                "transforms": str(roi_transforms_path) if roi_transforms_path else None,
            },
            "state_memory": {
                "video_name": video_name,
                "mask_data_path": str(video_dir),
            },
        }

    def _propagate_clip(self, session, frames_bgr, anchor_frame_idx, return_masks_by_frame):
        mask_store = {}
        if return_masks_by_frame:
            for frame_idx, mask_dict in session.iter_tracking(
                start_frame_idx=anchor_frame_idx, reverse=False, show_progress=False
            ):
                mask_store[int(frame_idx)] = mask_dict
            if anchor_frame_idx > 0:
                for frame_idx, mask_dict in session.iter_tracking(
                    start_frame_idx=anchor_frame_idx, reverse=True, show_progress=False
                ):
                    mask_store[int(frame_idx)] = mask_dict
        else:
            use_clip_memory = self._anchor_mask_mode() == "clip_memory"
            prompt_masks: dict = {}
            last_idx, last_masks = int(anchor_frame_idx), {}
            for frame_idx, mask_dict in session.iter_tracking(
                start_frame_idx=anchor_frame_idx, reverse=False, show_progress=False
            ):
                if int(frame_idx) == int(anchor_frame_idx):
                    prompt_masks = mask_dict
                    if not use_clip_memory:
                        break
                last_idx, last_masks = int(frame_idx), mask_dict
            anchor_out = dict(prompt_masks)
            if use_clip_memory and last_idx > int(anchor_frame_idx) and last_masks:
                memory_masks = self._carry_masks_back_to_anchor(
                    session, frames_bgr, int(anchor_frame_idx), last_idx, last_masks
                )
                for obj_id, mask in memory_masks.items():
                    if np.any(np.asarray(mask) > 0):
                        anchor_out[int(obj_id)] = mask
            mask_store[int(anchor_frame_idx)] = anchor_out
        return mask_store

    def segment_frames(
        self,
        frames_bgr: list,
        user_description: str = "",
        anchor_frame_idx: int | None = None,
        margin: int = 20,
        roi_render_mode: str = "masked_white",
        seed_pos_groups: list[list[list[int]]] | None = None,
        seed_neg_point: list[int] | None = None,
        return_masks_by_frame: bool = False,
    ) -> dict:
        """Segment a short list of BGR frames and return per-object crops for the anchor frame.

        seed_pos_groups: outer list = one entry per object, inner list = positive
            seed points for that object (any K >= 1). Each object gets its own
            obj_id; the shared ``seed_neg_point`` (if given) is added as a
            label-0 hint to every object.
        """
        if not frames_bgr:
            return {"success": False, "error": "No frames provided."}

        if anchor_frame_idx is None:
            anchor_frame_idx = len(frames_bgr) // 2

        if not 0 <= anchor_frame_idx < len(frames_bgr):
            return {"success": False, "error": f"Anchor frame {anchor_frame_idx} is outside the clip."}

        if seed_pos_groups is None:
            pos_points, neg_point, _ = self.resolve_seed_points(frames_bgr[0], user_description)
            seed_pos_groups = [[pt] for pt in pos_points]
            seed_neg_point = neg_point
        if not seed_pos_groups or not any(seed_pos_groups):
            return {"success": False, "error": "Grounding returned no seed points for the description."}

        with self._seeded_session(
            seed_pos_groups, seed_neg_point, anchor_frame_idx, frames=frames_bgr
        ) as session:
            mask_store = self._propagate_clip(session, frames_bgr, anchor_frame_idx, return_masks_by_frame)

        anchor_masks = mask_store.get(anchor_frame_idx, {})
        if not anchor_masks:
            return {"success": False, "error": f"No masks produced for anchor frame {anchor_frame_idx}."}

        anchor_frame = frames_bgr[anchor_frame_idx]
        height, width = anchor_frame.shape[:2]

        mode = str(roi_render_mode or "").strip().lower()
        objects = {}
        for obj_id in sorted(anchor_masks):
            mask = normalized_mask(anchor_masks[obj_id], width, height)
            if not mask.any():
                continue
            if self._anchor_mask_cleanup_enabled():
                from tools.interactive.gemini_pointing import main_mask_piece

                mask = main_mask_piece(mask).astype(np.uint8)
            roi_frame, transform = render_roi(
                anchor_frame,
                mask,
                inclusive_bounds(mask),
                frame_index=anchor_frame_idx,
                margin=margin,
                render_mode=mode,
            )
            objects[obj_id] = {
                "crop": roi_frame,
                "mask": mask,
                "transform": transform,
            }

        if not objects:
            return {"success": False, "error": "All masks were empty for the anchor frame."}

        result = {
            "success": True,
            "num_objects": len(objects),
            "anchor_frame_idx": anchor_frame_idx,
            "objects": objects,
        }
        if return_masks_by_frame:
            result["masks_by_frame"] = {
                int(frame_idx): {
                    int(obj_id): mask.astype(np.uint8, copy=False) for obj_id, mask in mask_dict.items()
                }
                for frame_idx, mask_dict in mask_store.items()
            }
        return result

    # Convenience entry point: description → grounding (SEED-VL or Molmo) → NeuroSAM

    def __call__(self, video_path, user_description=None):
        if not user_description:
            return {
                "error": "What do you want to segment? (e.g., 'the black object', 'the left human')",
                "success": False,
            }
        try:
            frame = self.get_first_frame(video_path)
            pos_points, neg_point, seed_message = self.resolve_seed_points(frame, user_description)
            results = self.segment_video(
                video_path,
                pos_points,
                user_description=user_description,
                negative_point=neg_point,
            )
            results["seed_vl_message"] = seed_message
            return results
        except Exception as e:
            return {"error": str(e), "success": False}
