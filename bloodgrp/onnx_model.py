"""MobileNetV2 classifier exported to ONNX: same predictions as cnn.CNNClassifier, without PyTorch.

Used for small deployments (e.g. a 512 MB free host). Needs `onnxruntime`, not `torch`.
Export with `python tools/export_onnx.py models/mobilenetv2.pt`, which writes
models/mobilenetv2.onnx plus models/mobilenetv2.onnx.json (temperature, retest band, metadata).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import CROP_SIZE

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(crop_bgr: np.ndarray) -> np.ndarray:
    """Same as cnn.eval_transform: resize to 224x224 (antialiased), scale to [0, 1], ImageNet-normalise."""
    from PIL import Image  # PIL's antialiased bilinear resize is what torchvision's antialias=True matches

    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    rgb = np.asarray(Image.fromarray(rgb).resize((CROP_SIZE, CROP_SIZE), Image.BILINEAR))
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


class ONNXClassifier:
    name = "mobilenetv2"

    def __init__(self, model_path: str | Path):
        import onnxruntime as ort

        meta = json.loads(Path(str(model_path) + ".json").read_text())
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.temperature = float(meta["temperature"])
        self.retest_band = tuple(meta["retest_band"])
        self.meta = meta.get("meta", {})

    def logits(self, crops: list[np.ndarray]) -> np.ndarray:
        x = np.stack([preprocess(c) for c in crops]).astype(np.float32)
        return self.session.run(None, {self.input: x})[0].reshape(-1)

    def predict_proba(self, crops: list[np.ndarray]) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logits(crops) / self.temperature))

    def info(self) -> dict:
        return {"type": "cnn", "name": self.name, "runtime": "onnx", "temperature": self.temperature,
                "retest_band": list(self.retest_band), **self.meta}

    @classmethod
    def load(cls, path: str | Path) -> "ONNXClassifier":
        return cls(path)
