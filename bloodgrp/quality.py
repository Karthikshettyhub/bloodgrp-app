"""Whole-image quality gate: reject photos that are too small, blurry, dark or washed out.

The thresholds are defaults that work on the synthetic fixtures. Calibrate them on your own
photos with training/calibrate_quality.py (the data protocol asks for some deliberately bad shots).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QualityThresholds:
    min_short_side: int = 480
    # 99.5th percentile of |Laplacian| on the working-size grey image. Sharp edges (card border,
    # spot rims, printed text) give large values; defocus or motion blur flattens them.
    min_sharpness: float = 40.0
    min_brightness: float = 60.0  # mean grey level, 0-255
    max_brightness: float = 240.0
    max_overexposed_frac: float = 0.30  # pixels at >= 250 in every channel
    max_underexposed_frac: float = 0.40  # pixels at <= 20 grey
    # Applied per spot after detection (specular highlights on the wet drop).
    max_spot_glare_frac: float = 0.08


@dataclass
class QualityReport:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


def sharpness(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return float(np.percentile(np.abs(lap), 99.5))


def assess_quality(
    bgr_work: np.ndarray, original_shape: tuple[int, ...], th: QualityThresholds | None = None
) -> QualityReport:
    """`bgr_work` is the working-size image; `original_shape` is the shape before resizing."""
    th = th or QualityThresholds()
    gray = cv2.cvtColor(bgr_work, cv2.COLOR_BGR2GRAY)

    m = {
        "short_side": float(min(original_shape[:2])),
        "sharpness": sharpness(gray),
        "brightness": float(gray.mean()),
        "overexposed_frac": float((bgr_work.min(axis=2) >= 250).mean()),
        "underexposed_frac": float((gray <= 20).mean()),
    }

    reasons = []
    if m["short_side"] < th.min_short_side:
        reasons.append(f"Image resolution too low ({int(m['short_side'])}px); move closer or use a higher resolution.")
    if m["brightness"] < th.min_brightness or m["underexposed_frac"] > th.max_underexposed_frac:
        reasons.append("Image too dark; add light or move away from shadows.")
    if m["brightness"] > th.max_brightness or m["overexposed_frac"] > th.max_overexposed_frac:
        reasons.append("Image overexposed; avoid direct light or flash on the slide.")
    if m["sharpness"] < th.min_sharpness:
        reasons.append("Image is blurry; hold the phone steady and tap to focus on the slide.")

    return QualityReport(ok=not reasons, reasons=reasons, metrics=m)
