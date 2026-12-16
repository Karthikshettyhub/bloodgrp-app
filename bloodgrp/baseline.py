"""Texture-threshold baseline: one hand-made texture feature, one learned cut-off.

A clumped spot is patchy (dark clumps in pale fluid); a negative spot is a smooth, even film.
We measure that patchiness with a few classic features, pick the single feature that separates
the classes best on the TRAINING split, and fit a 1-D logistic regression on it, which gives a
threshold (p = 0.5) plus a probability the retest rule can use. Stored as plain JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import CROP_SIZE, DEFAULT_RETEST_BAND
from .spots import central_spot_mask

FEATURES = ("gray_cv", "lap_std", "edge_density")


def texture_features(crop_bgr: np.ndarray) -> dict[str, float]:
    crop = cv2.resize(crop_bgr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (3, 3), 0)

    m = central_spot_mask(crop).astype(np.uint8)
    # Erode so the spot's own rim (spot vs white card) is not counted as texture.
    k = max(3, int(0.06 * CROP_SIZE)) | 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    if m.sum() < 200:  # spot mask failed: fall back to a central disc
        yy, xx = np.mgrid[0:CROP_SIZE, 0:CROP_SIZE]
        m = (xx - CROP_SIZE / 2) ** 2 + (yy - CROP_SIZE / 2) ** 2 < (0.3 * CROP_SIZE) ** 2

    vals = gray[m].astype(np.float64)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    edges = cv2.Canny(gray, 40, 120)
    return {
        "gray_cv": float(vals.std() / (vals.mean() + 1.0)),  # contrast, normalised for lighting
        "lap_std": float(lap[m].std() / (vals.mean() + 1.0)),
        "edge_density": float((edges[m] > 0).mean()),
    }


@dataclass
class ThresholdBaseline:
    feature: str
    mean: float  # feature is standardised before the logistic fit
    std: float
    coef: float
    intercept: float
    threshold: float  # feature value at p = 0.5
    train_auc: float
    retest_low: float = DEFAULT_RETEST_BAND[0]
    retest_high: float = DEFAULT_RETEST_BAND[1]
    synthetic: bool = False
    name: str = "texture-threshold"
    reagents: tuple[str, ...] = ("A", "B", "D")  # slide layout the model was trained on

    @classmethod
    def fit(cls, feats: list[dict[str, float]], labels, synthetic: bool = False, reagents=("A", "B", "D")) -> "ThresholdBaseline":
        y = np.asarray(labels).astype(int)
        if len(set(y)) < 2:
            raise ValueError("Need both clumped and non-clumped training crops.")
        aucs = {f: roc_auc_score(y, [d[f] for d in feats]) for f in FEATURES}
        # A feature that ranks backwards (AUC < 0.5) is as useful flipped; the logistic fit handles sign.
        best = max(FEATURES, key=lambda f: abs(aucs[f] - 0.5))
        raw = np.array([d[best] for d in feats])
        mu, sd = float(raw.mean()), float(raw.std() or 1.0)
        lr = LogisticRegression(class_weight="balanced").fit(((raw - mu) / sd)[:, None], y)
        w, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        threshold = mu - sd * b / w if w else float("nan")  # raw feature value where p = 0.5
        auc = float(max(aucs[best], 1 - aucs[best]))
        return cls(best, mu, sd, w, b, threshold, auc, synthetic=synthetic, reagents=tuple(reagents))

    def proba_from_features(self, feats: list[dict[str, float]]) -> np.ndarray:
        x = (np.array([d[self.feature] for d in feats]) - self.mean) / self.std
        return 1.0 / (1.0 + np.exp(-(self.coef * x + self.intercept)))

    def predict_proba(self, crops: list[np.ndarray]) -> np.ndarray:
        return self.proba_from_features([texture_features(c) for c in crops])

    @property
    def retest_band(self) -> tuple[float, float]:
        return (self.retest_low, self.retest_high)

    def info(self) -> dict:
        return {"type": "baseline", **asdict(self)}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ThresholdBaseline":
        d = json.loads(Path(path).read_text())
        d["reagents"] = tuple(d.get("reagents", ("A", "B", "D")))
        return cls(**d)
