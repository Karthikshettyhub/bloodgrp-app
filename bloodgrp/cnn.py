"""MobileNetV2 crop classifier: clumped (1) vs not clumped (0).

Torch is imported here only, so the API can run the baseline without it.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import v2 as T

from .config import CROP_SIZE, DEFAULT_RETEST_BAND

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def build_model(pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.mobilenet_v2(weights=weights)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, 1))
    return m


def bgr_to_tensor(crop_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()  # uint8 CHW


def train_transform():
    # A spot has no "up": any rotation/flip is a valid augmentation. Colour jitter mimics
    # different phones and lights. Rotation fills corners with white (the card).
    return T.Compose([
        T.RandomResizedCrop(CROP_SIZE, scale=(0.75, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(180, fill=235),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
    ])


def eval_transform():
    return T.Compose([
        T.Resize((CROP_SIZE, CROP_SIZE), antialias=True),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
    ])


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, min_t: float = 1.0) -> float:
    """Temperature scaling on the validation split so probabilities are calibrated.

    Never below `min_t` = 1: calibration may soften an overconfident model but must not sharpen it.
    On a small validation set that the model gets 100% right, the optimum is T -> 0, which would make
    every later prediction look certain (and silence the retest rule exactly when it is needed)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    loss_fn = nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = loss_fn(logits / log_t.exp(), labels.float())
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().clamp(min_t, 20.0))


class CNNClassifier:
    name = "mobilenetv2"

    def __init__(self, model: nn.Module, temperature: float = 1.0, band=DEFAULT_RETEST_BAND, meta: dict | None = None):
        self.model = model.eval()
        self.temperature = temperature
        self.retest_band = tuple(band)
        self.meta = meta or {}
        self.tf = eval_transform()

    @torch.no_grad()
    def logits(self, crops: list[np.ndarray]) -> np.ndarray:
        x = torch.stack([self.tf(bgr_to_tensor(c)) for c in crops])
        return self.model(x).squeeze(1).numpy()

    def predict_proba(self, crops: list[np.ndarray]) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(crops) / self.temperature))

    def info(self) -> dict:
        return {"type": "cnn", "name": self.name, "temperature": self.temperature,
                "retest_band": list(self.retest_band), **self.meta}

    def save(self, path: str | Path) -> None:
        torch.save({"state_dict": self.model.state_dict(), "temperature": self.temperature,
                    "retest_band": list(self.retest_band), "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> "CNNClassifier":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = build_model(pretrained=False)
        model.load_state_dict(ck["state_dict"])
        return cls(model, ck["temperature"], ck["retest_band"], ck.get("meta"))
