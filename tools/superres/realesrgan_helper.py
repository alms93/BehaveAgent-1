"""Apply Real-ESRGAN to grounding inputs and record the image scale."""

from __future__ import annotations

import contextlib
import io
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.model_weights import download_weights

MODEL_SPECS = {
    "RealESRGAN_x4plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
        "scale": 4,
        "num_block": 23,
    },
    "RealESRGAN_x2plus": {
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb",
        "scale": 2,
        "num_block": 23,
    },
}


@dataclass(frozen=True)
class GroundingSuperResolutionResult:
    image_bgr: np.ndarray
    source_size: tuple[int, int]
    output_size: tuple[int, int]
    scale_x: float
    scale_y: float
    device: str
    model_name: str


class RealESRGANGrounderSR:
    """Lazy Real-ESRGAN wrapper for sparse grounding frames."""

    def __init__(
        self,
        model_name: str = "RealESRGAN_x4plus",
        model_path: str | Path | None = None,
        tile: int | None = None,
        outscale: float | None = None,
    ):
        model_name = str(model_name or "RealESRGAN_x4plus").strip()
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unsupported Real-ESRGAN model: {model_name}")
        base_dir = Path(__file__).resolve().parent
        self.model_name = model_name
        self.model_spec = MODEL_SPECS[model_name]
        self.model_scale = int(self.model_spec["scale"])
        self.default_outscale = float(outscale if outscale is not None else self.model_scale)
        self.model_path = Path(model_path or (base_dir / "weights" / f"{self.model_name}.pth"))
        self._custom_path = bool(model_path)
        self.tile = max(
            0, int(tile if tile is not None else os.environ.get("GROUNDING_SUPERRES_TILE", "256"))
        )
        self.tile_pad = max(0, int(os.environ.get("GROUNDING_SUPERRES_TILE_PAD", "10")))
        self.pre_pad = max(0, int(os.environ.get("GROUNDING_SUPERRES_PRE_PAD", "0")))
        self.prefer_half = str(os.environ.get("GROUNDING_SUPERRES_HALF", "1")).strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        self._rrdb_cls = None
        self._upsampler = None
        self._torch = None
        self._device = None

    def _ensure_weights(self) -> None:
        if self._custom_path and self.model_path.is_file():
            return
        download_weights(self.model_spec["url"], self.model_path, self.model_spec["sha256"])

    def _build_upsampler(self, device_name: str):
        self._install_torchvision_compat()
        if self._rrdb_cls is None:
            from basicsr.archs.rrdbnet_arch import RRDBNet

            self._rrdb_cls = RRDBNet
        if self._torch is None:
            import torch

            self._torch = torch
        from realesrgan import RealESRGANer

        torch = self._torch
        model = self._rrdb_cls(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=int(self.model_spec["num_block"]),
            num_grow_ch=32,
            scale=self.model_scale,
        )
        device = torch.device(device_name)
        return RealESRGANer(
            scale=self.model_scale,
            model_path=str(self.model_path),
            model=model,
            tile=self.tile,
            tile_pad=self.tile_pad,
            pre_pad=self.pre_pad,
            half=bool(device.type == "cuda" and self.prefer_half),
            device=device,
        )

    @staticmethod
    def _install_torchvision_compat() -> None:
        if "torchvision.transforms.functional_tensor" in sys.modules:
            return
        try:
            from torchvision.transforms.functional import rgb_to_grayscale
        except Exception:
            return
        compat_module = types.ModuleType("functional_tensor")
        compat_module.rgb_to_grayscale = rgb_to_grayscale
        sys.modules.setdefault("torchvision.transforms.functional_tensor", compat_module)

    def _ensure_upsampler(self, force_device: str | None = None):
        if self._torch is None:
            import torch

            self._torch = torch
        torch = self._torch
        desired_device = force_device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self._upsampler is not None and self._device == desired_device:
            return self._upsampler
        self._ensure_weights()
        self._upsampler = self._build_upsampler(desired_device)
        self._device = desired_device
        return self._upsampler

    def enhance_frame(
        self, frame_bgr: np.ndarray, outscale: float | None = None
    ) -> GroundingSuperResolutionResult:
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Cannot super-resolve an empty frame.")
        src_h, src_w = frame_bgr.shape[:2]
        upsampler = self._ensure_upsampler()
        target_outscale = float(outscale if outscale is not None else self.default_outscale)
        try:
            output, _ = self._run_silenced(upsampler, frame_bgr, target_outscale)
        except Exception as exc:
            message = str(exc).lower()
            is_cuda_oom = "cuda out of memory" in message or "cudnn error" in message
            if not is_cuda_oom:
                raise
            assert self._torch is not None
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
            upsampler = self._ensure_upsampler(force_device="cpu")
            output, _ = self._run_silenced(upsampler, frame_bgr, target_outscale)
        out_h, out_w = output.shape[:2]
        scale_x = float(out_w / max(src_w, 1))
        scale_y = float(out_h / max(src_h, 1))
        return GroundingSuperResolutionResult(
            image_bgr=output,
            source_size=(int(src_w), int(src_h)),
            output_size=(int(out_w), int(out_h)),
            scale_x=scale_x,
            scale_y=scale_y,
            device=str(self._device or "cpu"),
            model_name=self.model_name,
        )

    @staticmethod
    def _run_silenced(upsampler, frame_bgr: np.ndarray, outscale: float):
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            return upsampler.enhance(frame_bgr, outscale=outscale)

    @staticmethod
    def map_point_to_source(
        point_xy: np.ndarray | list[float] | tuple[float, float],
        source_size: tuple[int, int],
        output_size: tuple[int, int],
    ) -> np.ndarray:
        point = np.asarray(point_xy, dtype=np.float32).reshape(-1)
        if point.size < 2 or not np.isfinite(point[:2]).all():
            return np.array([np.nan, np.nan], dtype=np.float32)
        src_w, src_h = max(int(source_size[0]), 1), max(int(source_size[1]), 1)
        out_w, out_h = max(int(output_size[0]), 1), max(int(output_size[1]), 1)
        x = float(point[0]) if out_w <= 1 else float(point[0]) / float(out_w - 1) * float(src_w - 1)
        y = float(point[1]) if out_h <= 1 else float(point[1]) / float(out_h - 1) * float(src_h - 1)
        x = float(np.clip(x, 0.0, max(src_w - 1, 0)))
        y = float(np.clip(y, 0.0, max(src_h - 1, 0)))
        return np.array([x, y], dtype=np.float32)

    @staticmethod
    def resize_preview(frame_bgr: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
        width, height = int(target_size[0]), int(target_size[1])
        return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)
