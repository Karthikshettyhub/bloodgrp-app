"""Image in, group out: quality gate -> spot detection -> per-spot classifier -> rules."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import DEFAULT_MIN_CONFIDENCE, DEFAULT_RETEST_BAND, DISCLAIMER, REAGENT_NAMES, REAGENTS
from .logic import interpret
from .quality import QualityThresholds, assess_quality
from .spots import DetectionError, detect_spots, to_working


class Classifier(Protocol):
    retest_band: tuple[float, float]

    def predict_proba(self, crops: list[np.ndarray]) -> np.ndarray: ...
    def info(self) -> dict: ...


def load_classifier(path: str | Path) -> Classifier:
    """`.json` -> texture baseline; `.pt` -> MobileNetV2 (PyTorch); `.onnx` -> MobileNetV2 (onnxruntime)."""
    path = Path(path)
    if path.suffix == ".json":
        from .baseline import ThresholdBaseline

        return ThresholdBaseline.load(path)
    if path.suffix == ".onnx":
        from .onnx_model import ONNXClassifier

        return ONNXClassifier.load(path)
    if path.suffix == ".pt":
        from .cnn import CNNClassifier

        return CNNClassifier.load(path)
    raise ValueError(f"unknown model file type: {path}")


def analyze(
    bgr: np.ndarray,
    classifier: Classifier,
    quality: QualityThresholds | None = None,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> dict:
    """Returns a JSON-ready dict. status: "ok" | "retest" (redo the slide) | "retake" (redo the photo)."""
    quality = quality or QualityThresholds()
    work, scale = to_working(bgr)
    q = assess_quality(work, bgr.shape, quality)
    base = {"disclaimer": DISCLAIMER, "quality": q.metrics, "model": classifier.info()}

    def retake(reasons):
        return {**base, "status": "retake", "group": None, "abo": None, "rh": None,
                "confidence": 0.0, "spots": [], "reasons": reasons, "warnings": []}

    if not q.ok:
        return retake(q.reasons)
    reagents = tuple(classifier.info().get("reagents") or REAGENTS)
    try:
        spots = detect_spots(work, scale, reagents)
    except DetectionError as e:
        return retake([str(e)])

    glare = [s for s in spots if s.glare_frac > quality.max_spot_glare_frac]
    if glare:
        names = ", ".join(REAGENT_NAMES[s.reagent] for s in glare)
        return retake([f"Light reflection on the {names} spot; tilt the phone or move the light."])

    probs = classifier.predict_proba([s.crop for s in spots])
    band = tuple(getattr(classifier, "retest_band", DEFAULT_RETEST_BAND))
    g = interpret({s.reagent: float(p) for s, p in zip(spots, probs)}, band, min_confidence)

    spot_out = [
        {**asdict(c), "name": REAGENT_NAMES[c.reagent], "bbox": list(s.bbox)}
        for c, s in zip(g.spots, spots)
    ]
    return {**base, "status": g.status, "group": g.group, "abo": g.abo, "rh": g.rh,
            "confidence": g.confidence, "spots": spot_out, "reasons": g.reasons, "warnings": g.warnings}
