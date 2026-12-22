"""Result shared by dense trackers, including interpolation and diagnostic data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DenseTrackingResult:
    success: bool
    coordinates: np.ndarray
    diagnostics: dict
    interpolated_mask: np.ndarray | None = None
