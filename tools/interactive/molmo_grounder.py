"""Locate points on video frames with a locally loaded Molmo model."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np
from PIL import Image


class MolmoPointLocalGrounder:
    def __init__(
        self,
        model_id: str | None = None,
        load_in_4bit: bool | None = None,
        max_new_tokens: int | None = None,
    ):
        self.model_id = model_id or os.environ.get("MOLMO_MODEL_ID", "allenai/MolmoPoint-Vid-4B")
        env_4bit = os.environ.get("MOLMO_LOAD_IN_4BIT", "1").strip().lower()
        self.load_in_4bit = (
            (env_4bit not in ("0", "false", "no", "off")) if load_in_4bit is None else bool(load_in_4bit)
        )
        self.max_new_tokens = int(os.environ.get("MOLMO_MAX_NEW_TOKENS", str(max_new_tokens or 128)))
        self.image_batch_size = 1
        self._model = None
        self._processor = None
        self._torch = None
        self._device = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() != "" else None

    def _ensure_loaded(self):
        if self._model is not None and self._processor is not None:
            return

        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except Exception as exc:  # pragma: no cover - depends on optional deps
            raise RuntimeError(
                "Molmo dependencies are missing. Install transformers>=4.57.1, accelerate, "
                f"einops, decord2, and torch. Underlying import error: {type(exc).__name__}: {exc}"
            ) from exc

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": "auto" if self._device == "cuda" else None,
        }
        if self._device == "cuda":
            load_kwargs["torch_dtype"] = torch.bfloat16
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if self._device == "cuda" else torch.float32,
                )
            except Exception:
                pass

        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            **load_kwargs,
        )
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            padding_side="left",
        )

    def _frame_to_pil(self, frame_bgr: np.ndarray) -> Image.Image:
        return Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    def _move_inputs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if self._device != "cuda":
            return inputs
        moved = {}
        for key, value in inputs.items():
            moved[key] = value.to("cuda") if hasattr(value, "to") else value
        return moved

    @staticmethod
    def _as_sequence(value):
        if value is None:
            return []
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            value = value.detach().cpu()
        if hasattr(value, "tolist"):
            try:
                value = value.tolist()
            except Exception:
                pass
        if isinstance(value, (list, tuple)):
            return value
        return []

    def _generate_and_decode(
        self, messages: list[dict], max_new_tokens: int | None = None
    ) -> tuple[str, dict]:
        """Run generate on prepared messages and return (generated_text, metadata)."""
        self._ensure_loaded()
        assert self._processor is not None and self._model is not None and self._torch is not None

        tokens = max_new_tokens or self.max_new_tokens
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            padding=True,
            return_pointing_metadata=True,
        )
        metadata = inputs.pop("metadata")
        inputs = self._move_inputs(inputs)

        autocast_enabled = self._device == "cuda"
        autocast_dtype = self._torch.bfloat16 if autocast_enabled else self._torch.float32
        with (
            self._torch.inference_mode(),
            self._torch.autocast(
                device_type="cuda" if autocast_enabled else "cpu",
                dtype=autocast_dtype,
                enabled=autocast_enabled,
            ),
        ):
            output = self._model.generate(
                **inputs,
                logits_processor=self._model.build_logit_processor_from_inputs(inputs),
                max_new_tokens=tokens,
            )

        generated_tokens = output[:, inputs["input_ids"].size(1) :]
        generated_text = self._processor.post_process_image_text_to_text(
            generated_tokens,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )[0]
        return generated_text, metadata

    def _parse_image_points(
        self,
        generated_text: str,
        metadata: dict[str, Any],
        image_idx: int | None = None,
        max_points: int | None = None,
    ) -> list[np.ndarray]:
        assert self._model is not None
        mappings = metadata["subpatch_mapping"]
        image_sizes = metadata["image_sizes"]
        if image_idx is None:
            raw_points = self._model.extract_image_points(
                generated_text,
                metadata["token_pooling"],
                mappings,
                image_sizes,
            )
        else:
            raw_points = self._model.extract_image_points(
                generated_text,
                metadata["token_pooling"],
                [mappings[image_idx]],
                [image_sizes[image_idx]],
            )

        points: list[np.ndarray] = []
        for item in self._as_sequence(raw_points):
            if not isinstance(item, (list, tuple)) or len(item) < 4:
                continue
            x = float(item[-2])
            y = float(item[-1])
            points.append(np.array([x, y], dtype=np.float32))
        if max_points is not None:
            points = points[: max(0, int(max_points))]
        return points

    # Per-frame image grounding

    def ground_frame(
        self, frame_bgr: np.ndarray, prompt: str, max_points: int | None = None
    ) -> list[np.ndarray]:
        image = self._frame_to_pil(frame_bgr)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": image},
                ],
            }
        ]

        generated_text, metadata = self._generate_and_decode(messages)
        return self._parse_image_points(generated_text, metadata, max_points=max_points)

    def ground_frames_batch(
        self,
        frames_bgr: list[np.ndarray],
        prompt: str,
        max_points: int | None = None,
        batch_size: int | None = None,
    ) -> list[list[np.ndarray]]:
        """Ground multiple frames sequentially for Molmo image mode stability."""
        if not frames_bgr:
            return []
        self._ensure_loaded()
        return [self.ground_frame(frame, prompt, max_points=max_points) for frame in frames_bgr]
