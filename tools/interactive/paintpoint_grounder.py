"""Ground landmarks and regions with a Gemini image model.

Tracking refines paired mask and point estimates in crops from the source
frames. Static pointing uses the full image. Subject localization can use
bounding boxes or white silhouettes.

Configure the image model with GEMINI_IMAGE_MODEL and supply credentials
through GOOGLE_API_KEY or GEMINI_API_KEY.
"""

from __future__ import annotations

import io
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from core.tracking_progress import tracking_diagnostic
from tools.interactive._paintpoint.batch import HybridBatch
from tools.interactive._paintpoint.decoding import DecodingMixin
from tools.interactive._paintpoint.markers import ColorBlob as ColorBlob
from tools.interactive._paintpoint.markers import (
    _match_feature_colors_to_blobs as _match_feature_colors_to_blobs,
)
from tools.interactive._paintpoint.markers import (
    detect_color_blobs as detect_color_blobs,
)
from tools.interactive._paintpoint.montage import MontageMixin
from tools.interactive._paintpoint.prompts import (
    VISUAL_LANDMARK_PROMPT_PREFIX as VISUAL_LANDMARK_PROMPT_PREFIX,
)
from tools.interactive._paintpoint.prompts import PromptMixin
from tools.interactive._paintpoint.stages import StageOutputMixin

DEFAULT_IMAGE_MODEL = "gemini-3.1-flash-image-preview"
DEFAULT_IMAGE_SIZE = "auto"

_SUPPORTED_ASPECTS = [
    (1, 1),
    (1, 4),
    (1, 8),
    (2, 3),
    (3, 2),
    (3, 4),
    (4, 1),
    (4, 3),
    (4, 5),
    (5, 4),
    (8, 1),
    (9, 16),
    (16, 9),
    (21, 9),
]


def _pick_aspect_ratio(h: int, w: int) -> str:
    if h <= 0 or w <= 0:
        return "1:1"
    target = w / h
    best = min(_SUPPORTED_ASPECTS, key=lambda ar: abs(ar[0] / ar[1] - target))
    return f"{best[0]}:{best[1]}"


def _parse_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = int(default)
    return max(int(minimum), value)


def _parse_float_env(name: str, default: float, *, minimum: float | None = None) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        value = float(default)
    if not math.isfinite(value):
        value = float(default)
    if minimum is not None:
        value = max(float(minimum), value)
    return value


class PaintPointGrounder(StageOutputMixin, MontageMixin, PromptMixin, DecodingMixin):
    """Coordinate coarse predictions and refinement across batches of frames."""

    def __init__(
        self,
        model: Optional[str] = None,
        image_size: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        seed: int = 12,
    ):
        self.model = (model or os.environ.get("GEMINI_IMAGE_MODEL", DEFAULT_IMAGE_MODEL)).strip()
        self.bbox_model = (os.environ.get("GEMINI_BBOX_MODEL") or self.model).strip()
        size = (
            image_size if image_size is not None else os.environ.get("GEMINI_IMAGE_SIZE", DEFAULT_IMAGE_SIZE)
        ).strip()
        self.image_size = None if size.lower() in {"", "auto"} else size
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.temperature = float(temperature)
        self.seed = int(os.environ.get("GEMINI_IMAGE_SEED", str(seed)))
        self.batch_concurrency = self._parse_batch_concurrency()
        stage_output_dir = os.environ.get("PAINTPOINT_STAGE_OUTPUT_DIR") or os.environ.get(
            "PAINTPOINT_STAGE_DIR"
        )
        stage_save_flag = os.environ.get("PAINTPOINT_SAVE_STAGE_OUTPUTS")
        self.save_stage_outputs = self._parse_bool(stage_save_flag, default=bool(stage_output_dir))
        self.stage_output_dir = Path(stage_output_dir).expanduser() if stage_output_dir else None
        self.montage_chunk_size = _parse_int_env("PAINTPOINT_MONTAGE_CHUNK_SIZE", 16)
        self.refinement_montage_chunk_size = _parse_int_env(
            "PAINTPOINT_REFINEMENT_MONTAGE_CHUNK_SIZE",
            9,
        )
        self.montage_cols = _parse_int_env("PAINTPOINT_MONTAGE_COLS", 4)
        self.montage_tile_size = _parse_int_env("PAINTPOINT_MONTAGE_TILE_SIZE", 180, minimum=32)
        self.refinement_montage_cols = _parse_int_env(
            "PAINTPOINT_REFINEMENT_MONTAGE_COLS",
            3,
        )
        self.refinement_montage_tile_size = _parse_int_env(
            "PAINTPOINT_REFINEMENT_MONTAGE_TILE_SIZE",
            320,
            minimum=32,
        )
        self.refinement_pad_fraction = _parse_float_env(
            "PAINTPOINT_REFINEMENT_PAD_FRACTION", 0.075, minimum=1e-6
        )
        self._client = None

    @staticmethod
    def _parse_batch_concurrency(default: int = 20) -> int:
        raw = os.environ.get("PAINTPOINT_BATCH_CONCURRENCY") or os.environ.get(
            "GEMINI_IMAGE_BATCH_CONCURRENCY"
        )
        try:
            value = int(raw) if raw is not None else int(default)
        except (TypeError, ValueError):
            value = int(default)
        return max(2, value)

    def _batch_worker_count(self, item_count: int) -> int:
        # Re-read the env var here so users can tune bounded concurrency without
        # rebuilding the grounder. Multi-request batches never fall back to a
        # serial execution mode.
        configured = self._parse_batch_concurrency(self.batch_concurrency)
        return max(1, min(int(item_count), configured))

    def _run_api_jobs(self, jobs: list[dict], worker) -> list[tuple[object | None, Exception | None]]:
        """Execute independent Gemini calls concurrently and preserve job order."""
        if not jobs:
            return []
        completed: list[tuple[object | None, Exception | None] | None] = [None] * len(jobs)
        with ThreadPoolExecutor(
            max_workers=self._batch_worker_count(len(jobs)),
            thread_name_prefix="paintpoint-api",
        ) as executor:
            future_to_index = {executor.submit(worker, job): index for index, job in enumerate(jobs)}
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    completed[index] = (future.result(), None)
                except Exception as exc:
                    completed[index] = (None, exc)
        return [
            item if item is not None else (None, RuntimeError("PaintPoint API job did not complete"))
            for item in completed
        ]

    @staticmethod
    def _parse_bool(raw: Optional[str], default: bool = False) -> bool:
        if raw is None:
            return bool(default)
        text = str(raw).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        return bool(default)

    def _ensure_loaded(self):
        if self._client is not None:
            return
        if not self.api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY (or GEMINI_API_KEY) not set; required for the Gemini grounding backend."
            )
        try:
            from google import genai
            from google.genai import types as gtypes
        except ImportError as exc:
            raise RuntimeError("pip install google-genai to use the Gemini grounding backend.") from exc
        self._gtypes = gtypes
        http_opts = {"timeout": 90_000}
        base_url = os.environ.get("GEMINI_BASE_URL")
        if base_url:
            http_opts["base_url"] = base_url.rstrip("/")
        self._client = genai.Client(
            api_key=self.api_key,
            http_options=gtypes.HttpOptions(**http_opts),
        )

    def _edit(self, img: Image.Image, prompt: str, image_size: Optional[str]) -> Image.Image:
        gtypes = self._gtypes
        original_size = img.size
        img = self._generation_canvas(img)
        # Output resolution belongs to the API, not the visual task prompt.
        # Numerical input dimensions can make the model draw input-sized
        # content into its larger output canvas instead of preserving position.
        request_prompt = prompt
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        part = gtypes.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
        w, h = img.size
        cfg_kwargs: dict = {
            "response_modalities": ["IMAGE", "TEXT"],
            "temperature": self.temperature,
            "seed": self.seed,
        }
        if image_size:
            try:
                cfg_kwargs["image_config"] = gtypes.ImageConfig(
                    image_size=image_size,
                    aspect_ratio=_pick_aspect_ratio(h, w),
                )
            except Exception as exc:
                tracking_diagnostic(f"[PaintPoint] ImageConfig({image_size}) failed: {exc}")
        config = gtypes.GenerateContentConfig(**cfg_kwargs)
        resp = self._client.models.generate_content(
            model=self.model,
            contents=[request_prompt, part],
            config=config,
        )
        text_parts: list[str] = []
        image_bytes = None
        for cand in resp.candidates or []:
            for p in cand.content.parts or []:
                text = getattr(p, "text", None)
                if text:
                    text_parts.append(str(text))
                inline = getattr(p, "inline_data", None)
                if image_bytes is None and inline and inline.data:
                    image_bytes = inline.data
        if image_bytes:
            gemini_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            # Allow only the rounding imposed by raster dimensions, not a
            # different aspect ratio that would silently warp the source.
            if abs(gemini_img.width - gemini_img.height * w / h) > max(2, 0.01 * gemini_img.width):
                raise RuntimeError("PaintPoint output aspect ratio differs from the request canvas")
            gemini_img.info["paintpoint_geometry"] = {
                "canvas_size": list(img.size),
                "source_size": list(original_size),
                "request_prompt": request_prompt,
            }
            return gemini_img
        raise RuntimeError(f"no image in Gemini response (image_size={image_size})")

    @staticmethod
    def _generation_canvas(img: Image.Image) -> Image.Image:
        """Pad to an exact supported aspect ratio without resampling content."""
        aw, ah = map(int, _pick_aspect_ratio(img.height, img.width).split(":"))
        unit = math.ceil(max(img.width / aw, img.height / ah))
        canvas = Image.new("RGB", (unit * aw, unit * ah), (242, 242, 242))
        canvas.paste(img, (0, 0))
        return canvas

    def _edit_with_fallback(self, img: Image.Image, prompt: str) -> Image.Image:
        try:
            return self._edit(img, prompt, self.image_size)
        except RuntimeError as exc:
            tracking_diagnostic(f"[PaintPoint] {exc} — retrying with automatic output sizing")
            return self._edit(img, prompt, None)

    def _generate_text(self, img: Image.Image, prompt: str) -> str:
        self._ensure_loaded()
        gtypes = self._gtypes
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        part = gtypes.Part.from_bytes(data=buf.getvalue(), mime_type="image/png")
        config = gtypes.GenerateContentConfig(
            temperature=self.temperature,
            seed=self.seed,
            response_mime_type="application/json",
        )
        resp = self._client.models.generate_content(
            model=self.bbox_model,
            contents=[prompt, part],
            config=config,
        )
        direct_text = getattr(resp, "text", None)
        if direct_text:
            return str(direct_text)
        text_parts: list[str] = []
        for cand in resp.candidates or []:
            for p in cand.content.parts or []:
                text = getattr(p, "text", None)
                if text:
                    text_parts.append(str(text))
        if text_parts:
            return "\n".join(text_parts)
        raise RuntimeError("no text in Gemini bbox response")

    def segment_objects_batch(
        self,
        frames_bgr: list[np.ndarray],
        target: str,
        expected_count: int = 1,
    ) -> list[list[dict]]:
        """Segment matching objects directly with PaintPoint white-silhouette montages."""
        if not frames_bgr:
            return []
        self._ensure_loaded()
        clean = self._clean_target(target)
        count = max(1, int(expected_count))
        results: list[list[dict]] = [[] for _ in frames_bgr]
        chunk_size = max(1, int(self.montage_chunk_size))
        jobs: list[dict] = []
        for chunk_idx, start in enumerate(range(0, len(frames_bgr), chunk_size), start=1):
            frame_indices = list(range(start, min(start + chunk_size, len(frames_bgr))))
            items = [
                {
                    "image_bgr": frames_bgr[idx],
                    "source_origin_xy": [0.0, 0.0],
                    "frame_index": idx,
                }
                for idx in frame_indices
            ]
            montage, records = self._build_montage(items)
            prompt = self._build_segmentation_prompt(clean, len(records), count)
            jobs.append(
                {
                    "chunk_idx": chunk_idx,
                    "frame_indices": frame_indices,
                    "montage": montage,
                    "records": records,
                    "prompt": prompt,
                }
            )

        completed = self._run_api_jobs(
            jobs,
            lambda job: self._edit_with_fallback(job["montage"], job["prompt"]),
        )
        errors: list[Exception] = []
        for job, (gem, error) in zip(jobs, completed):
            if error is not None:
                errors.append(error)
                tracking_diagnostic(
                    f"[PaintPoint] silhouette segmentation failed: {type(error).__name__}: {error}"
                )
                continue
            montage = job["montage"]
            records = job["records"]
            per_panel = self._extract_montage_objects(gem, montage, records, count)
            self._save_object_stage_artifacts(
                ["stage1_object_segmentation", f"chunk_{int(job['chunk_idx']):02d}"],
                "segmentation",
                montage=montage,
                prompt=job["prompt"],
                gemini_output=gem,
                records=records,
                objects_by_panel=per_panel,
                summary_extra={"stage": "object_segmentation", "target": clean, "expected_count": count},
            )
            for local_idx, objects in enumerate(per_panel):
                global_idx = job["frame_indices"][local_idx]
                results[global_idx] = list(objects[:count])
        if jobs and len(errors) == len(jobs):
            first = errors[0]
            raise RuntimeError(
                f"PaintPoint object-segmentation API calls all failed: {type(first).__name__}: {first}"
            ) from first
        return results

    def detect_object_bboxes_batch(
        self,
        frames_bgr: list[np.ndarray],
        target: str,
        expected_count: int = 1,
    ) -> list[list[dict]]:
        """Locate matching objects by asking Gemini for direct JSON bboxes."""
        if not frames_bgr:
            return []
        self._ensure_loaded()
        clean = self._clean_target(target)
        count = max(1, int(expected_count))
        results: list[list[dict]] = [[] for _ in frames_bgr]
        chunk_size = max(1, int(self.montage_chunk_size))
        jobs: list[dict] = []
        for chunk_idx, start in enumerate(range(0, len(frames_bgr), chunk_size), start=1):
            frame_indices = list(range(start, min(start + chunk_size, len(frames_bgr))))
            items = [
                {
                    "image_bgr": frames_bgr[idx],
                    "source_origin_xy": [0.0, 0.0],
                    "frame_index": idx,
                }
                for idx in frame_indices
            ]
            montage, records = self._build_montage(items, numbered_panels=True)
            prompt = self._build_bbox_prompt(clean, len(records), count)
            jobs.append(
                {
                    "chunk_idx": chunk_idx,
                    "frame_indices": frame_indices,
                    "montage": montage,
                    "records": records,
                    "prompt": prompt,
                }
            )

        completed = self._run_api_jobs(
            jobs,
            lambda job: self._generate_text(job["montage"], job["prompt"]),
        )
        errors: list[Exception] = []
        for job, (text, error) in zip(jobs, completed):
            if error is not None:
                errors.append(error)
                tracking_diagnostic(
                    f"[PaintPoint] direct bbox localization failed: {type(error).__name__}: {error}"
                )
                continue
            montage = job["montage"]
            records = job["records"]
            try:
                per_panel = self._extract_montage_bbox_objects(text, montage, records, count)
            except (RuntimeError, ValueError, TypeError) as exc:
                # A malformed reply for one chunk is treated like a failed API
                # call for that chunk: the other chunks are kept, and the call
                # still fails below if every chunk failed.
                errors.append(exc)
                reply = str(text or "")
                tracking_diagnostic(
                    "[PaintPoint] direct bbox reply for chunk "
                    f"{int(job['chunk_idx'])} could not be parsed ({len(reply)} chars, "
                    f"ends {reply[-120:]!r}); skipping this chunk"
                )
                continue
            bbox_output = self._bbox_output_visualization(montage, records, per_panel)
            self._save_object_stage_artifacts(
                ["stage1_object_bboxes", f"chunk_{int(job['chunk_idx']):02d}"],
                "bbox",
                montage=montage,
                prompt=job["prompt"],
                gemini_output=bbox_output,
                records=records,
                objects_by_panel=per_panel,
                summary_extra={
                    "stage": "object_bbox",
                    "target": clean,
                    "expected_count": count,
                    "source": "paintpoint_direct_bbox",
                    "bbox_model": self.bbox_model,
                    "gemini_text": text,
                },
            )
            for local_idx, objects in enumerate(per_panel):
                global_idx = job["frame_indices"][local_idx]
                results[global_idx] = list(objects[:count])
        if jobs and len(errors) == len(jobs):
            first = errors[0]
            raise RuntimeError(
                f"PaintPoint direct-bbox API calls all failed: {type(first).__name__}: {first}"
            ) from first
        return results

    def ground_features(self, frame_bgr: np.ndarray, targets: list[str]) -> list[np.ndarray | None]:
        """Compatibility wrapper around advanced batched feature grounding."""
        batch = self.ground_features_batch([frame_bgr], targets)
        return batch[0] if batch else [None] * len(targets)

    @classmethod
    def _hybrid_grounding_units(
        cls,
        targets: list[str],
        region_targets: list[str],
        stage_labels: list[str],
        region_modes: list[str],
        unordered_groups: list[dict] | None,
    ) -> list[dict]:
        """Build disjoint single-target and explicit unordered grounding units."""
        group_by_first: dict[int, dict] = {}
        grouped_indices: set[int] = set()
        for group_index, raw_group in enumerate(unordered_groups or []):
            if not isinstance(raw_group, dict):
                continue
            indices = sorted(
                {
                    int(index)
                    for index in (raw_group.get("indices") or [])
                    if str(index).strip().lstrip("-").isdigit() and 0 <= int(index) < len(targets)
                }
            )
            if len(indices) < 2 or grouped_indices.intersection(indices):
                continue
            grouped_indices.update(indices)
            group_name = cls._safe_stage_part(
                raw_group.get("name") or f"unordered_group_{group_index + 1}",
                fallback=f"unordered_group_{group_index + 1}",
            )
            group_by_first[indices[0]] = {
                "indices": indices,
                "unordered_group": {
                    "name": group_name,
                    "indices": indices,
                    "labels": [stage_labels[index] for index in indices],
                    "cardinality": len(indices),
                    "assignment": "unordered_distinct",
                },
                "target": "; ".join(targets[index] for index in indices),
                "region_target": "; ".join(region_targets[index] for index in indices),
                "targets": [targets[index] for index in indices],
                "target_label": group_name,
                "region_mode": "landmark",
            }

        units: list[dict] = []
        for target_index, target in enumerate(targets):
            if target_index in group_by_first:
                units.append(group_by_first[target_index])
                continue
            if target_index in grouped_indices:
                continue
            units.append(
                {
                    "indices": [target_index],
                    "unordered_group": None,
                    "target": target,
                    "region_target": region_targets[target_index],
                    "targets": [target],
                    "target_label": stage_labels[target_index],
                    "region_mode": region_modes[target_index],
                }
            )
        return units

    def _ground_hybrid_annotations_batch(
        self,
        frames_bgr: list[np.ndarray],
        targets: list[str],
        region_targets: list[str],
        stage_labels: list[str],
        *,
        region_modes: list[str],
        input_layout: str,
        unordered_groups: list[dict] | None,
        refinement_frames_bgr: list[np.ndarray | None] | None,
        refinement_origins_xy: list[list[float] | tuple[float, float] | None] | None,
    ) -> list[list[dict | None]]:
        """Ground targets and retain both masks and points from the hybrid path."""
        units = self._hybrid_grounding_units(
            targets, region_targets, stage_labels, region_modes, unordered_groups
        )
        batch = HybridBatch(self, frames_bgr, units, targets, stage_labels, region_modes, input_layout)
        return batch.run(refinement_frames_bgr, refinement_origins_xy)

    def ground_hybrid_annotations_batch(
        self,
        frames_bgr: list[np.ndarray],
        targets: list[str],
        target_names: list[str] | None = None,
        region_modes: list[str] | None = None,
        region_targets: list[str] | None = None,
        examples: list[dict] | None = None,
        unordered_groups: list[dict] | None = None,
        refinement_frames_bgr: list[np.ndarray | None] | None = None,
        refinement_origins_xy: list[list[float] | tuple[float, float] | None] | None = None,
        input_layout: str = "montage",
    ) -> list[list[dict | None]]:
        """Return paired PaintPoint mask/point annotations."""
        if not frames_bgr:
            return []
        self._ensure_loaded()
        cleaned = [self._clean_target(target) for target in targets]
        if not cleaned:
            return [[] for _ in frames_bgr]
        stage_labels = [
            self._stage_label_for_target(
                target_names[idx] if target_names and idx < len(target_names) else cleaned[idx],
                fallback=f"target_{idx + 1}",
            )
            for idx in range(len(cleaned))
        ]
        modes = list(region_modes or [])
        modes = [
            "full_target" if idx < len(modes) and modes[idx] == "full_target" else "landmark"
            for idx in range(len(cleaned))
        ]
        cleaned_region_targets = [
            self._clean_target(
                region_targets[idx] if region_targets and idx < len(region_targets) else cleaned[idx]
            )
            for idx in range(len(cleaned))
        ]
        layout = str(input_layout or "montage").strip().lower()
        if layout not in {"montage", "single_image"}:
            raise ValueError("input_layout must be 'montage' or 'single_image'")
        if layout == "single_image" and len(frames_bgr) != 1:
            raise ValueError("single_image layout requires exactly one source frame")
        if examples:
            tracking_diagnostic(
                "[PaintPoint] point-only manual reference panels are not used by "
                "the hybrid mask-plus-point grounder."
            )
        return self._ground_hybrid_annotations_batch(
            frames_bgr,
            cleaned,
            cleaned_region_targets,
            stage_labels,
            region_modes=modes,
            input_layout=layout,
            unordered_groups=unordered_groups,
            refinement_frames_bgr=refinement_frames_bgr,
            refinement_origins_xy=refinement_origins_xy,
        )

    def ground_features_batch(
        self,
        frames_bgr: list[np.ndarray],
        targets: list[str],
        target_names: list[str] | None = None,
        examples: list[dict] | None = None,
        unordered_groups: list[dict] | None = None,
        refinement_frames_bgr: list[np.ndarray | None] | None = None,
        refinement_origins_xy: list[list[float] | tuple[float, float] | None] | None = None,
    ) -> list[list[np.ndarray | None]]:
        """Ground targets through the production hybrid mask-plus-point path."""
        annotations = self.ground_hybrid_annotations_batch(
            frames_bgr,
            targets,
            target_names=target_names,
            examples=examples,
            unordered_groups=unordered_groups,
            refinement_frames_bgr=refinement_frames_bgr,
            refinement_origins_xy=refinement_origins_xy,
        )
        return [
            [
                np.asarray(item["point"], dtype=np.float32)
                if isinstance(item, dict) and item.get("point") is not None
                else None
                for item in frame_annotations
            ]
            for frame_annotations in annotations
        ]
