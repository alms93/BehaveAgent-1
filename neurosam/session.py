#!/usr/bin/env python3
"""Manage interactive SAM 2 prompts, mask propagation and saved tracking results."""

import contextlib
import gc
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

from core.file_store import atomic_output_path

try:
    import h5py
except ImportError:
    h5py = None
import cv2
import torch

from neurosam.checkpoint import infer_checkpoint_architecture as infer_checkpoint_architecture
from neurosam.checkpoint import (
    infer_config_path,
    require_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sam2.build_sam import build_sam2_video_predictor  # noqa: E402


def pick_device():
    if torch.cuda.is_available():
        if torch.cuda.get_device_properties(0).major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_image_predictor(checkpoint_path):
    """Load the bundled image predictor through the same SAM 2 setup as video."""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    checkpoint = str(require_checkpoint(checkpoint_path).absolute())
    model = build_sam2(infer_config_path(checkpoint), ckpt_path=checkpoint, device=str(pick_device()))
    return SAM2ImagePredictor(model)


def sanitize_mask(mask, expected_shape=None):
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().float().cpu().numpy()
    arr = np.asarray(mask)
    if arr.dtype == object or arr.size == 0:
        return None
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim < 2:
        return None
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[-2], arr.shape[-1])
    arr = np.ascontiguousarray(arr.astype(bool, copy=False))
    if expected_shape is not None and arr.shape != expected_shape:
        arr = cv2.resize(
            arr.astype(np.uint8),
            (expected_shape[1], expected_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        arr = np.ascontiguousarray(arr)
    return arr


def sanitize_mask_dict(mask_dict, expected_shape=None):
    result = {}
    for obj_id, mask in (mask_dict or {}).items():
        clean_mask = sanitize_mask(mask, expected_shape=expected_shape)
        if clean_mask is not None:
            result[int(obj_id)] = clean_mask
    return result


def capture_memory_enhancement_defaults(predictor):
    return {
        "clear_non_cond_mem_around_input": predictor.clear_non_cond_mem_around_input,
        "non_overlap_masks": predictor.non_overlap_masks,
        "non_overlap_masks_for_mem_enc": getattr(predictor, "non_overlap_masks_for_mem_enc", False),
        "max_cond_frames_in_attn": predictor.max_cond_frames_in_attn,
    }


def set_memory_enhancement_enabled(predictor, defaults, enabled):
    if predictor is None:
        return
    if enabled:
        predictor.clear_non_cond_mem_around_input = True
        predictor.non_overlap_masks = True
        if hasattr(predictor, "non_overlap_masks_for_mem_enc"):
            predictor.non_overlap_masks_for_mem_enc = True
        max_cond = defaults.get("max_cond_frames_in_attn", -1)
        if max_cond != -1:
            predictor.max_cond_frames_in_attn = max(12, max_cond)
        return
    predictor.clear_non_cond_mem_around_input = defaults.get("clear_non_cond_mem_around_input", False)
    predictor.non_overlap_masks = defaults.get("non_overlap_masks", False)
    if hasattr(predictor, "non_overlap_masks_for_mem_enc"):
        predictor.non_overlap_masks_for_mem_enc = defaults.get("non_overlap_masks_for_mem_enc", False)
    predictor.max_cond_frames_in_attn = defaults.get("max_cond_frames_in_attn", -1)


class LazyVideoFrames:
    def __init__(self, video_path, image_size, cache_size=12):
        self.video_path = video_path
        self.image_size = image_size
        self.cache_size = cache_size
        self.cache = OrderedDict()
        self.cap = cv2.VideoCapture(video_path)
        self.last_frame_idx = -1
        try:
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")
            self.num_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.video_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.img_mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
            self.img_std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return self.num_frames

    def __getitem__(self, frame_idx):
        frame_idx = max(0, min(frame_idx, self.num_frames - 1))
        cached = self.cache.get(frame_idx)
        if cached is not None:
            self.cache.move_to_end(frame_idx)
            return cached
        # Avoid expensive seeks during normal forward propagation.
        if frame_idx != self.last_frame_idx + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"Failed to read frame {frame_idx}")
        self.last_frame_idx = frame_idx
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(
            frame,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        tensor = (tensor - self.img_mean) / self.img_std
        self.cache[frame_idx] = tensor
        self.cache.move_to_end(frame_idx)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return tensor

    def close(self):
        self.cache.clear()
        self.last_frame_idx = -1
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class ListVideoFrames:
    """Wraps a list of BGR numpy arrays for the SAM2 video predictor.

    Same interface as LazyVideoFrames but frames are held in memory.
    """

    def __init__(self, frames_bgr: list, image_size: int):
        if not frames_bgr:
            raise ValueError("frames_bgr must be a non-empty list of numpy arrays.")
        self.image_size = image_size
        self.num_frames = len(frames_bgr)
        first = frames_bgr[0]
        self.video_height = int(first.shape[0])
        self.video_width = int(first.shape[1])
        self.img_mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
        self.img_std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
        self._tensors = [self._preprocess(f) for f in frames_bgr]

    def _preprocess(self, frame_bgr: np.ndarray) -> torch.Tensor:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb = cv2.resize(
            frame_rgb,
            (self.image_size, self.image_size),
            interpolation=cv2.INTER_LINEAR,
        )
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
        return (tensor - self.img_mean) / self.img_std

    def __len__(self):
        return self.num_frames

    def __getitem__(self, frame_idx):
        frame_idx = max(0, min(frame_idx, self.num_frames - 1))
        return self._tensors[frame_idx]

    def close(self):
        self._tensors.clear()


class NeuroSamSession:
    def __init__(self):
        self.device = pick_device()
        self.predictor = None
        self.inference_state = None
        self.frame_loader = None
        self.memory_enhancement_enabled = True
        self._predictor_defaults = {}
        self.checkpoint_path = None
        self.config_path = None
        try:
            self.memory_frame_window = max(
                0,
                int(str(os.environ.get("NEUROSAM_MEMORY_FRAME_WINDOW", "400")).strip() or "400"),
            )
        except Exception:
            self.memory_frame_window = 400
        try:
            self.memory_prune_interval = max(
                1, int(str(os.environ.get("NEUROSAM_MEMORY_PRUNE_INTERVAL", "32")).strip() or "32")
            )
        except Exception:
            self.memory_prune_interval = 32

    def autocast_context(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def load_model(self, checkpoint_path, config_path=None):
        checkpoint_path = str(require_checkpoint(checkpoint_path).absolute())
        if config_path is None:
            config_path = infer_config_path(checkpoint_path)
        self.predictor = build_sam2_video_predictor(
            config_path,
            checkpoint_path,
            device=self.device,
        )
        if hasattr(self.predictor, "_clear_non_cond_mem_around_input") and not hasattr(
            self.predictor, "_clear_obj_non_cond_mem_around_input"
        ):
            self.predictor._clear_obj_non_cond_mem_around_input = (
                lambda inference_state, frame_idx, obj_idx=None: (
                    self.predictor._clear_non_cond_mem_around_input(
                        inference_state,
                        frame_idx,
                    )
                )
            )
        self._predictor_defaults = capture_memory_enhancement_defaults(self.predictor)
        self.configure_memory_enhancement(self.memory_enhancement_enabled)
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path

    def configure_memory_enhancement(self, enabled):
        self.memory_enhancement_enabled = bool(enabled)
        set_memory_enhancement_enabled(
            self.predictor,
            self._predictor_defaults or {},
            self.memory_enhancement_enabled,
        )

    def _init_inference_state(self, frame_source):
        """Initialize inference state from any frame source (LazyVideoFrames or ListVideoFrames)."""
        with torch.inference_mode(), self.autocast_context():
            self.inference_state = {
                "images": frame_source,
                "num_frames": len(frame_source),
                "offload_video_to_cpu": True,
                "offload_state_to_cpu": True,
                "video_height": frame_source.video_height,
                "video_width": frame_source.video_width,
                "device": self.device,
                "storage_device": torch.device("cpu"),
                "point_inputs_per_obj": {},
                "mask_inputs_per_obj": {},
                "cached_features": {},
                "constants": {},
                "obj_id_to_idx": OrderedDict(),
                "obj_idx_to_id": OrderedDict(),
                "obj_ids": [],
                "output_dict_per_obj": {},
                "temp_output_dict_per_obj": {},
                "frames_tracked_per_obj": {},
            }
            self.predictor._get_image_feature(self.inference_state, frame_idx=0, batch_size=1)

    def load_video(self, video_path):
        if self.predictor is None:
            raise RuntimeError("Load a checkpoint before opening a video.")
        self.close_video()
        self.frame_loader = LazyVideoFrames(video_path, self.predictor.image_size)
        self._start_inference()

    def load_frames(self, frames_bgr: list):
        """Load a list of BGR numpy arrays as the video source (no file needed)."""
        if self.predictor is None:
            raise RuntimeError("Load a checkpoint before loading frames.")
        self.close_video()
        self.frame_loader = ListVideoFrames(frames_bgr, self.predictor.image_size)
        self._start_inference()

    def _start_inference(self):
        """A failed first frame must release the decoder and any partial GPU state."""
        try:
            self._init_inference_state(self.frame_loader)
        except BaseException:
            self.close_video()
            raise

    def close_video(self):
        if self.frame_loader is not None:
            self.frame_loader.close()
            self.frame_loader = None
        self.inference_state = None

    def add_points(self, frame_idx, obj_id, points, labels):
        if self.inference_state is None:
            raise RuntimeError("Open a video before adding prompts.")
        with torch.inference_mode(), self.autocast_context():
            _, object_ids, masks = self.predictor.add_new_points_or_box(
                inference_state=self.inference_state,
                frame_idx=int(frame_idx),
                obj_id=int(obj_id),
                points=np.asarray(points, dtype=np.float32),
                labels=np.asarray(labels, dtype=np.int32),
                clear_old_points=True,
                normalize_coords=True,
            )
        return self._mask_dict(object_ids, masks)

    def add_mask(self, frame_idx, obj_id, mask):
        """Prompt one object with a full mask on one frame (used to carry a propagated mask into a new pass)."""
        if self.inference_state is None:
            raise RuntimeError("Open a video before adding prompts.")
        with torch.inference_mode(), self.autocast_context():
            _, object_ids, masks = self.predictor.add_new_mask(
                inference_state=self.inference_state,
                frame_idx=int(frame_idx),
                obj_id=int(obj_id),
                mask=np.asarray(mask) > 0,
            )
        return self._mask_dict(object_ids, masks)

    def _prune_inference_history(self, frame_idx):
        if self.inference_state is None or self.memory_frame_window <= 0:
            return
        min_frame_idx = int(frame_idx) - int(self.memory_frame_window)
        if min_frame_idx <= 0:
            return

        pruned_any = False
        output_dict_per_obj = self.inference_state.get("output_dict_per_obj", {})
        temp_output_dict_per_obj = self.inference_state.get("temp_output_dict_per_obj", {})
        frames_tracked_per_obj = self.inference_state.get("frames_tracked_per_obj", {})
        cond_frames_by_obj = {
            obj_idx: set((obj_output_dict.get("cond_frame_outputs") or {}).keys())
            for obj_idx, obj_output_dict in output_dict_per_obj.items()
        }

        for obj_idx, obj_output_dict in output_dict_per_obj.items():
            non_cond = obj_output_dict.get("non_cond_frame_outputs", {})
            stale_non_cond = [t for t in non_cond.keys() if t < min_frame_idx]
            for t in stale_non_cond:
                non_cond.pop(t, None)
                pruned_any = True

            temp_obj = temp_output_dict_per_obj.get(obj_idx, {})
            for storage_key in ("cond_frame_outputs", "non_cond_frame_outputs"):
                temp_store = temp_obj.get(storage_key, {})
                stale_temp = [t for t in temp_store.keys() if t < min_frame_idx]
                for t in stale_temp:
                    temp_store.pop(t, None)
                    pruned_any = True

            tracked = frames_tracked_per_obj.get(obj_idx, {})
            cond_frames = cond_frames_by_obj.get(obj_idx, set())
            stale_tracked = [t for t in tracked.keys() if t < min_frame_idx and t not in cond_frames]
            for t in stale_tracked:
                tracked.pop(t, None)
                pruned_any = True

        if pruned_any:
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def iter_tracking(
        self,
        start_frame_idx,
        reverse=False,
        show_progress=True,
    ):
        if self.inference_state is None:
            raise RuntimeError("Open a video before tracking.")
        with torch.inference_mode(), self.autocast_context():
            for frame_idx, object_ids, masks in self.predictor.propagate_in_video(
                self.inference_state,
                start_frame_idx=int(start_frame_idx),
                reverse=reverse,
                show_progress=show_progress,
            ):
                if self.memory_frame_window > 0 and frame_idx % self.memory_prune_interval == 0:
                    self._prune_inference_history(frame_idx)
                yield int(frame_idx), self._mask_dict(object_ids, masks)

    def get_num_frames(self):
        if self.inference_state is None:
            return 0
        return int(self.inference_state["num_frames"])

    def get_video_shape(self):
        if self.inference_state is None:
            return None
        return (
            int(self.inference_state["video_height"]),
            int(self.inference_state["video_width"]),
        )

    @staticmethod
    def _mask_dict(object_ids, masks):
        masks_np = (masks > 0.0).detach().cpu().numpy()
        return sanitize_mask_dict({int(obj_id): mask for obj_id, mask in zip(object_ids, masks_np)})


def load_prompt_groups(prompt_path):
    with open(prompt_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    grouped = OrderedDict()

    for entry in data.get("points", []):
        frame_idx = int(entry["frame"])
        obj_id = int(entry["object_id"])
        label = int(entry.get("label", 1))
        if label not in (0, 1):
            raise ValueError(f"Prompt label must be 0 or 1, got {label}.")
        key = (frame_idx, obj_id)
        bucket = grouped.setdefault(key, {"points": [], "labels": []})
        bucket["points"].append((float(entry["x"]), float(entry["y"])))
        bucket["labels"].append(label)

    for entry in data.get("prompts", []):
        frame_idx = int(entry["frame"])
        obj_id = int(entry["object_id"])
        points = entry.get("points", [])
        labels = entry.get("labels", [])
        if len(points) != len(labels):
            raise ValueError(
                f"Prompt group for frame {frame_idx}, object {obj_id} has mismatched points and labels."
            )
        key = (frame_idx, obj_id)
        bucket = grouped.setdefault(key, {"points": [], "labels": []})
        for point, label in zip(points, labels):
            label = int(label)
            if label not in (0, 1):
                raise ValueError(f"Prompt label must be 0 or 1, got {label}.")
            bucket["points"].append((float(point[0]), float(point[1])))
            bucket["labels"].append(label)

    if not grouped:
        raise ValueError("No prompts found. Use 'points' or 'prompts' in the JSON file.")
    return grouped


def run_prompt_tracking(
    video_path,
    checkpoint_path,
    prompt_path,
    output_path,
    config_path=None,
    memory_enhancement=True,
    bidirectional=False,
    start_frame_idx=None,
):
    prompt_groups = load_prompt_groups(prompt_path)
    session = NeuroSamSession()
    try:
        session.load_model(checkpoint_path, config_path=config_path)
        session.configure_memory_enhancement(memory_enhancement)
        session.load_video(video_path)

        frame_count = session.get_num_frames()
        for (frame_idx, obj_id), prompt_data in prompt_groups.items():
            if frame_idx < 0 or frame_idx >= frame_count:
                raise ValueError(f"Prompt frame {frame_idx} is outside the video range 0..{frame_count - 1}.")
            session.add_points(
                frame_idx,
                obj_id,
                prompt_data["points"],
                prompt_data["labels"],
            )

        if start_frame_idx is None:
            start_frame_idx = min(frame_idx for frame_idx, _ in prompt_groups)
        start_frame_idx = int(start_frame_idx)

        mask_store = OrderedDict()
        seen_frames = set()
        passes = [(False, "forward")]
        if bidirectional and start_frame_idx > 0:
            passes.append((True, "backward"))

        for reverse, _ in passes:
            for frame_idx, mask_dict in session.iter_tracking(
                start_frame_idx,
                reverse=reverse,
            ):
                if frame_idx in seen_frames:
                    continue
                seen_frames.add(frame_idx)
                mask_store[frame_idx] = mask_dict

        save_tracking_results(
            output_path=output_path,
            video_path=video_path,
            checkpoint_path=session.checkpoint_path,
            config_path=session.config_path,
            frame_shape=session.get_video_shape(),
            frame_count=frame_count,
            mask_store=mask_store,
            prompt_groups=prompt_groups,
            start_frame_idx=start_frame_idx,
            memory_enhancement=memory_enhancement,
            bidirectional=bidirectional,
        )
        return {
            "output_path": str(Path(output_path).resolve()),
            "frame_count": frame_count,
            "tracked_frames": len(mask_store),
            "object_ids": sorted({obj_id for _, obj_id in prompt_groups}),
            "start_frame_idx": start_frame_idx,
        }
    finally:
        session.close_video()


def save_tracking_results(
    output_path,
    video_path,
    checkpoint_path,
    config_path,
    frame_shape,
    frame_count,
    mask_store,
    prompt_groups,
    start_frame_idx,
    memory_enhancement,
    bidirectional,
):
    output_path = Path(output_path)
    height, width = frame_shape

    if h5py is None:
        raise RuntimeError("Install h5py to save NeuroSAM results.")
    with atomic_output_path(output_path) as staged, h5py.File(staged, "w") as h5f:
        h5f.attrs["format"] = "neurosam_cli_masks"
        h5f.attrs["version"] = 1
        h5f.attrs["video_path"] = str(Path(video_path).resolve())
        h5f.attrs["checkpoint_path"] = str(Path(checkpoint_path).resolve())
        h5f.attrs["config_path"] = str(config_path)
        h5f.attrs["frame_count"] = int(frame_count)
        h5f.attrs["video_height"] = int(height)
        h5f.attrs["video_width"] = int(width)
        h5f.attrs["start_frame_idx"] = int(start_frame_idx)
        h5f.attrs["memory_enhancement"] = int(bool(memory_enhancement))
        h5f.attrs["bidirectional"] = int(bool(bidirectional))

        prompt_entries = []
        for (frame_idx, obj_id), prompt_data in prompt_groups.items():
            for point, label in zip(prompt_data["points"], prompt_data["labels"]):
                prompt_entries.append(
                    (
                        int(frame_idx),
                        int(obj_id),
                        float(point[0]),
                        float(point[1]),
                        int(label),
                    )
                )
        prompt_dtype = np.dtype(
            [
                ("frame_idx", np.int32),
                ("obj_id", np.int32),
                ("x", np.float32),
                ("y", np.float32),
                ("label", np.int32),
            ]
        )
        h5f.create_dataset(
            "prompt_entries",
            data=np.asarray(prompt_entries, dtype=prompt_dtype),
        )

        frames_group = h5f.create_group("frames")
        for frame_idx, frame_masks in mask_store.items():
            if not frame_masks:
                continue
            object_ids = sorted(frame_masks)
            masks = np.stack(
                [frame_masks[obj_id].astype(np.uint8) for obj_id in object_ids],
                axis=0,
            )
            frame_group = frames_group.create_group(str(int(frame_idx)))
            frame_group.create_dataset("object_ids", data=np.asarray(object_ids, dtype=np.int32))
            frame_group.create_dataset(
                "masks",
                data=masks,
                compression="gzip",
                compression_opts=4,
            )
