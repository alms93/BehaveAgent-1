"""Locate points with Gemini on full frames or segmented crops.

Each image request returns labeled [y, x] pairs in the range 0–1000.
The same client can supply positive and negative seed clicks for NeuroSAM.
Leave the seed unset so retries can recover from malformed responses.

GEMINI_POINTING_CROP_MODE defaults to "context". It preserves detail
around a mask by enlarging a padded crop of the original image. "white"
uses the isolated animal on white at native resolution.

The client checks GEMINI_POINTING_API_KEY, GOOGLE_API_KEY and GEMINI_API_KEY
in that order. The first and last can use their respective base URL settings.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence

import cv2
import numpy as np

DEFAULT_MODEL = "gemini-3.8-flash"
MIN_CROP_SIDE_PX = 128
CROP_MODES = ("context", "white")
DEFAULT_CROP_MODE = "context"
CONTEXT_CROP_SIDE_PX = 512
CONTEXT_MARGIN_FRACTION = 0.2
CONTEXT_MIN_MARGIN_PX = 20
_RETRYABLE_MARKERS = (
    "429",
    "RESOURCE_EXHAUSTED",
    "500",
    "502",
    "503",
    "504",
    "UNAVAILABLE",
    "DEADLINE",
    "INTERNAL",
    "timed out",
    "Timeout",
    "timeout",
    "Connection",
    "connection",
)


# A batch in which at least this fraction of requests failed is a service
# failure (quota, outage, key or model problem), not a scene without targets.
SERVICE_FAILURE_FRACTION = 0.5


class GeminiServiceError(RuntimeError):
    """Most Gemini requests of one batch failed after retries."""


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.environ.get(name, "")).strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(str(os.environ.get(name, "")).strip() or default)
    except ValueError:
        return default


def resolve_gemini_pointing_credentials(
    api_key: str | None = None,
    base_url: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(api_key, base_url)`` for the pointing client without logging either."""
    if api_key:
        return api_key.strip(), (base_url or None)
    key = os.environ.get("GEMINI_POINTING_API_KEY")
    if key and key.strip():
        return key.strip(), (base_url or os.environ.get("GEMINI_POINTING_BASE_URL") or None)
    key = os.environ.get("GOOGLE_API_KEY")
    if key and key.strip():
        return key.strip(), (base_url or None)
    key = os.environ.get("GEMINI_API_KEY")
    if key and key.strip():
        return key.strip(), (base_url or os.environ.get("GEMINI_BASE_URL") or None)
    return None, None


def _label_key(text: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower()).strip("_")


def extract_json(text: str) -> Any:
    """Parse a JSON reply, tolerating a Markdown code fence around it."""
    body = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", body, re.S)
    if fenced:
        body = fenced.group(1).strip()
    return json.loads(body)


def pad_to_square(
    image_bgr: np.ndarray, min_side: int = MIN_CROP_SIDE_PX, color: tuple[int, int, int] = (255, 255, 255)
) -> tuple[np.ndarray, int, int]:
    """Centre ``image_bgr`` on a square canvas; return ``(canvas, offset_x, offset_y)``."""
    h, w = image_bgr.shape[:2]
    side = max(int(min_side), int(h), int(w))
    if side == h == w:
        return image_bgr, 0, 0
    canvas = np.empty((side, side, 3), dtype=np.uint8)
    canvas[:, :] = np.asarray(color, dtype=np.uint8)
    ox = (side - w) // 2
    oy = (side - h) // 2
    canvas[oy : oy + h, ox : ox + w] = image_bgr
    return canvas, ox, oy


def gemini_crop_mode(value: str | None = None) -> str:
    """Crop handed to the keypoint call for segmented animals: ``context`` (default) or ``white``."""
    mode = str(value or os.environ.get("GEMINI_POINTING_CROP_MODE") or DEFAULT_CROP_MODE).strip().lower()
    return mode if mode in CROP_MODES else DEFAULT_CROP_MODE


def main_mask_piece(mask: np.ndarray) -> np.ndarray:
    """Keep the largest mask piece and pieces whose centre lies near it; drop stray pieces elsewhere.

    A piece is kept when its centre lies inside the largest piece's box grown by half its size (plus 5 px),
    so a tail or a leg separated from the body by a thin gap stays with the animal.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(m, 8)
    if n <= 2:
        return m > 0
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = (int(v) for v in stats[big, :4])
    gx, gy = 0.5 * w + 5, 0.5 * h + 5
    keep = np.zeros(n, dtype=bool)
    keep[big] = True
    for k in range(1, n):
        cx, cy = centres[k]
        if x - gx <= cx <= x + w + gx and y - gy <= cy <= y + h + gy:
            keep[k] = True
    return keep[labels] & (labels > 0)


def context_crop_from_mask(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    margin_fraction: float = CONTEXT_MARGIN_FRACTION,
    min_margin_px: int = CONTEXT_MIN_MARGIN_PX,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Original-image crop around an animal mask: ``(crop, (x1, y1, x2, y2))`` in frame pixels, or None.

    The box is that of the main mask piece (stray pieces left out), grown by ``margin_fraction`` of its
    longer side (at least ``min_margin_px``) and clipped to the frame. The crop keeps the original pixels.
    """
    frame = np.asarray(frame_bgr)
    if frame.ndim != 3:
        return None
    height, width = frame.shape[:2]
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.ndim != 2 or not m.any():
        return None
    if m.shape != (height, width):
        m = cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
        if not m.any():
            return None
    ys, xs = np.where(main_mask_piece(m))
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    size = max(x2 - x1, y2 - y1) + 1
    margin = max(int(min_margin_px), int(float(margin_fraction) * size))
    cx1, cy1 = max(0, x1 - margin), max(0, y1 - margin)
    cx2, cy2 = min(width, x2 + margin + 1), min(height, y2 + margin + 1)
    return frame[cy1:cy2, cx1:cx2].copy(), (int(cx1), int(cy1), int(cx2), int(cy2))


def _with_article(subject: str) -> str:
    low = subject.lower()
    return subject if low.startswith(("a ", "an ", "the ")) else f"the {subject}"


def _target_lines(targets: Sequence[tuple[str, str]]) -> str:
    lines = []
    for name, description in targets:
        name = str(name).strip()
        desc = str(description or "").strip()
        if desc and desc.lower() not in {name.lower(), name.lower().replace("_", " ")}:
            lines.append(f"- {name}: {desc}")
        else:
            lines.append(f"- {name}")
    return "\n".join(lines)


_JSON_INSTRUCTION = (
    'Answer with JSON only: a list like [{"label": "<name>", "point": [y, x]}, ...] '
    "using exactly the names above as labels. Coordinates are [y, x] normalized to "
    "0-1000 relative to this image. Leave a location out only if it is not visible."
)


def build_point_prompt(
    targets: Sequence[tuple[str, str]],
    *,
    subject: str | None = None,
    segmented: bool = False,
    context: bool = False,
) -> str:
    subject_text = " ".join(str(subject or "").split())
    if segmented and context:
        who = _with_article(subject_text) if subject_text else "the subject"
        head = (
            f"This image is a crop from a video frame, centred on {who}. "
            f"Point to these locations on {who} in the centre:"
        )
    elif segmented:
        who = subject_text or "the subject"
        head = (
            f"This image shows {who} cut out from a video frame and placed on a white "
            f"background. Point to these locations on {who}:"
        )
    elif subject_text:
        head = f"Point to these locations on {subject_text} in this image:"
    else:
        head = "Point to these locations in this image:"
    return f"{head}\n{_target_lines(targets)}\n{_JSON_INSTRUCTION}"


def build_seed_prompt(description: str, expected_count: int = 1, seeds_per_object: int = 2) -> str:
    target = " ".join(str(description or "target object").split()) or "target object"
    low = target.lower()
    main = target[: low.find(" with ")].strip() if " with " in low else target
    n = max(1, int(expected_count))
    k = max(1, int(seeds_per_object)) if n == 1 else 1
    if n == 1:
        positive = (
            f"exactly {k} positive point(s) spread over the visible interior of {main}, "
            "away from its edges, shadows and neighbouring objects"
        )
    else:
        positive = (
            f"exactly {n} positive points, one inside each of the {n} instances of {main}, "
            "each near the centre of its instance"
        )
    # Targets that come and go (a robot, a second animal, a tool) must be able
    # to be absent; otherwise the model points to the most similar object.
    absent = (
        f"If {_with_article(main)} is not visible in this image, return an empty positive "
        "list; never point to a different object instead."
        if n == 1
        else f"If fewer than {n} instances are visible, return points only for the visible "
        "ones; never point to a different object instead."
    )
    return (
        f"Prompt points for segmenting: {target}.\n"
        f"Return {positive}, and one negative point on nearby background or on a similar "
        "object that is not the target.\n"
        f"{absent}\n"
        'Answer with JSON only: {"positive": [[y, x], ...], "negative": [y, x]}. '
        "Coordinates are [y, x] normalized to 0-1000 relative to this image."
    )


def _normalized_yx(value: Any) -> tuple[float, float] | None:
    """Validate a single Gemini coordinate before transforming it to pixels."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if any(isinstance(v, bool) for v in value):
        return None
    try:
        y, x = map(float, value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= y <= 1000 and 0 <= x <= 1000):
        return None
    return y, x


def parse_point_reply(
    payload: Any, width: int, height: int, offset_x: float = 0.0, offset_y: float = 0.0
) -> list[tuple[str, list[float]]]:
    """Convert ``[{"label", "point": [y, x]}]`` (0-1000) into ``(label, [x_px, y_px])``."""
    items = payload
    if isinstance(payload, dict):
        items = payload.get("points") or payload.get("results") or []
    out: list[tuple[str, list[float]]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        point = _normalized_yx(item.get("point") or item.get("point_2d"))
        if point is None:
            continue
        yn, xn = point
        x = min(width - 1, xn / 1000.0 * width) - float(offset_x)
        y = min(height - 1, yn / 1000.0 * height) - float(offset_y)
        out.append((str(item.get("label", "")), [x, y]))
    return out


def match_requested_labels(
    returned: Sequence[tuple[str, list[float]]],
    requested: Sequence[str],
) -> list[tuple[str, list[float]]]:
    """Order returned points like ``requested``; unmatched requests get NaN."""
    # Substring matches can silently transfer a location between different body parts.
    by_name: dict[str, list[float]] = {}
    for label, xy in returned:
        if key := _label_key(label):
            by_name.setdefault(key, xy)
    result: list[tuple[str, list[float]]] = []
    for name in requested:
        xy = by_name.pop(_label_key(name), [float("nan"), float("nan")])
        result.append((name, [float(v) for v in xy]))
    return result


class GeminiJsonPointer:
    """Thread-safe Gemini JSON pointing client with retries and usage counters."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        max_workers: int | None = None,
        timeout_s: float | None = None,
        max_attempts: int | None = None,
        crop_mode: str | None = None,
    ):
        self.model = model or os.environ.get("GEMINI_POINTING_MODEL") or DEFAULT_MODEL
        self.crop_mode = gemini_crop_mode(crop_mode)
        self._api_key, self._base_url = resolve_gemini_pointing_credentials(api_key, base_url)
        self.max_workers = max(1, int(max_workers or _env_int("GEMINI_POINTING_CONCURRENCY", 20)))
        self.timeout_s = float(timeout_s or _env_float("GEMINI_POINTING_TIMEOUT_S", 60.0))
        self.max_attempts = max(1, int(max_attempts or _env_int("GEMINI_POINTING_MAX_ATTEMPTS", 4)))
        self._local = threading.local()
        self._usage_lock = threading.Lock()
        self.usage = {
            "calls": 0,
            "attempts": 0,
            "failed": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
        }
        self._client_factory: Callable[[], Any] | None = None
        self.last_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._client_factory is not None:
            return
        if not self._api_key:
            raise RuntimeError(
                "No Gemini key for the gemini pointing backend: set GEMINI_POINTING_API_KEY, "
                "GOOGLE_API_KEY or GEMINI_API_KEY in config.env."
            )
        try:
            from google import genai  # noqa: F401
            from google.genai import types  # noqa: F401
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError("pip install google-genai to use the gemini pointing backend.") from exc

        def factory():
            from google import genai
            from google.genai import types

            options: dict[str, Any] = {"timeout": int(self.timeout_s * 1000)}
            if self._base_url:
                options["base_url"] = str(self._base_url).rstrip("/")
            return genai.Client(api_key=self._api_key, http_options=types.HttpOptions(**options))

        self._client_factory = factory

    def _client(self):
        client = getattr(self._local, "client", None)
        if client is None:
            self._ensure_loaded()
            client = self._client_factory()
            self._local.client = client
        return client

    def _record(self, **delta: int) -> None:
        with self._usage_lock:
            for key, value in delta.items():
                self.usage[key] = self.usage.get(key, 0) + int(value or 0)

    def usage_snapshot(self) -> dict[str, int]:
        with self._usage_lock:
            return dict(self.usage)

    def raise_if_service_failed(self, before: dict[str, int], what: str) -> None:
        """Raise ``GeminiServiceError`` when most requests since ``before`` failed.

        A failed request returns no points, which would otherwise read as
        "the target is not in the image"; the error carries the service's own
        message so the agent and the researcher see the real cause.
        """
        after = self.usage_snapshot()
        calls = int(after.get("calls", 0)) - int(before.get("calls", 0))
        failed = int(after.get("failed", 0)) - int(before.get("failed", 0))
        if calls <= 0 or failed <= 0 or failed / calls < SERVICE_FAILURE_FRACTION:
            return
        raise GeminiServiceError(
            f"GROUNDING_SERVICE_ERROR: {failed} of {calls} Gemini requests failed during {what} "
            f"(model {self.model}; last error: {self.last_error or 'unknown'}). Points are missing because the "
            "grounding service failed, not because the targets are absent. Retry once after a pause; if it fails "
            "again, stop this step and report the service error instead of substituting another measurement."
        )

    def generate_json(self, image_bgr: np.ndarray, prompt: str) -> Any | None:
        """Send one image plus prompt; return the parsed JSON reply or ``None``."""
        from google.genai import types

        ok, buf = cv2.imencode(".png", image_bgr)
        if not ok:
            raise RuntimeError("Could not encode image for Gemini pointing.")
        contents = [types.Part.from_bytes(data=buf.tobytes(), mime_type="image/png"), prompt]
        config = types.GenerateContentConfig(response_mime_type="application/json")
        self._record(calls=1)
        last_error = None
        for attempt in range(1, self.max_attempts + 1):
            self._record(attempts=1)
            try:
                reply = self._client().models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:  # network, quota, server errors
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                message = str(exc)
                retryable = any(marker in message for marker in _RETRYABLE_MARKERS)
                if not retryable or attempt == self.max_attempts:
                    break
                time.sleep(min(60.0, 4.0 * 2 ** (attempt - 1)) + random.uniform(0.0, 2.0))
                continue
            usage = getattr(reply, "usage_metadata", None)
            self._record(
                input_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
                thinking_tokens=getattr(usage, "thoughts_token_count", 0) or 0,
            )
            try:
                return extract_json(getattr(reply, "text", "") or "")
            except Exception:
                last_error = "unreadable JSON reply"
                continue
        self._record(failed=1)
        self.last_error = last_error
        return None

    def point(
        self,
        image_bgr: np.ndarray,
        targets: Sequence[tuple[str, str]],
        *,
        subject: str | None = None,
        segmented: bool = False,
    ) -> list[tuple[str, list[float]]]:
        """Return ``(name, [x, y])`` in ``image_bgr`` pixels, ordered like ``targets``."""
        names = [str(name) for name, _ in targets]
        context = bool(segmented) and self.crop_mode == "context"
        sx = sy = 1.0
        if context:
            # Original-image crop: enlarge small crops to CONTEXT_CROP_SIDE_PX on the longer side, then pad.
            h0, w0 = image_bgr.shape[:2]
            image = image_bgr
            if 0 < max(h0, w0) < CONTEXT_CROP_SIDE_PX:
                scale = CONTEXT_CROP_SIDE_PX / float(max(h0, w0))
                new_w, new_h = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
                image = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                sx, sy = new_w / float(w0), new_h / float(h0)
            canvas, ox, oy = pad_to_square(image, min_side=CONTEXT_CROP_SIDE_PX)
        elif segmented:
            canvas, ox, oy = pad_to_square(image_bgr)
        else:
            canvas, ox, oy = image_bgr, 0, 0
        prompt = build_point_prompt(targets, subject=subject, segmented=segmented, context=context)
        payload = self.generate_json(canvas, prompt)
        if payload is None:
            return [(name, [float("nan"), float("nan")]) for name in names]
        h, w = canvas.shape[:2]
        points = parse_point_reply(payload, w, h, ox, oy)
        # Reject padding in crop space before the caller adds the frame offset.
        height, width = image_bgr.shape[:2]
        points = [
            (label, [min(width - 1, x / sx), min(height - 1, y / sy)])
            for label, (x, y) in points
            if 0 <= x < round(width * sx) and 0 <= y < round(height * sy)
        ]
        return match_requested_labels(points, names)

    def point_batch(
        self,
        images_bgr: Sequence[np.ndarray],
        targets: Sequence[tuple[str, str]],
        *,
        subject: str | None = None,
        segmented: bool = False,
    ) -> list[list[tuple[str, list[float]]]]:
        if not images_bgr:
            return []
        self._ensure_loaded()
        before = self.usage_snapshot()
        workers = min(self.max_workers, len(images_bgr))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda image: self.point(image, targets, subject=subject, segmented=segmented),
                    images_bgr,
                )
            )
        self.raise_if_service_failed(before, "keypoint pointing")
        return results

    def seed_points(
        self,
        frame_bgr: np.ndarray,
        description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ) -> tuple[list[list[int]], list[int] | None, str]:
        h, w = frame_bgr.shape[:2]
        before = self.usage_snapshot()
        payload = self.generate_json(
            frame_bgr, build_seed_prompt(description, expected_count, seeds_per_object)
        )
        if payload is None:
            self.raise_if_service_failed(before, "seed pointing")
        if not isinstance(payload, dict):
            return [], None, json.dumps(payload) if payload is not None else ""

        def to_px(value) -> list[int] | None:
            point = _normalized_yx(value)
            if point is None:
                return None
            yn, xn = point
            x = int(round(xn / 1000.0 * (w - 1)))
            y = int(round(yn / 1000.0 * (h - 1)))
            return [x, y]

        raw_pos = payload.get("positive") or []
        if not isinstance(raw_pos, (list, tuple)):
            raw_pos = []
        elif raw_pos and not any(isinstance(v, (list, tuple)) for v in raw_pos):
            raw_pos = [raw_pos]
        positives = [p for p in (to_px(v) for v in raw_pos) if p is not None]
        raw_neg = payload.get("negative")
        # Flash may use the same list-of-points form as for positive seeds.
        if isinstance(raw_neg, (list, tuple)) and len(raw_neg) == 1:
            raw_neg = raw_neg[0]
        negative = to_px(raw_neg)
        return positives, negative, json.dumps(payload)

    def seed_points_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
        description: str,
        expected_count: int = 1,
        seeds_per_object: int = 2,
    ) -> list[tuple[list[list[int]], list[int] | None] | None]:
        if not frames_bgr:
            return []
        self._ensure_loaded()
        before = self.usage_snapshot()

        def one(frame):
            try:
                pos, neg, _ = self.seed_points(frame, description, expected_count, seeds_per_object)
            except Exception:
                return None
            return (pos, neg) if pos else None

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(frames_bgr))) as pool:
            results = list(pool.map(one, frames_bgr))
        self.raise_if_service_failed(before, "seed pointing")
        return results
