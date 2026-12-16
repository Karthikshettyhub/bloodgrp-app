"""FastAPI service.

    BLOODGRP_MODEL=models/mobilenetv2.pt uvicorn bloodgrp.api:app --host 0.0.0.0 --port 8000

POST /api/analyze  (multipart field "image")  -> per-spot results, group, confidence
GET  /api/health                                -> which model is loaded

If frontend/dist exists (after `npm run build`), it is served at / so one process runs the app.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import DISCLAIMER
from .pipeline import Classifier, analyze, load_classifier

log = logging.getLogger("bloodgrp")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"


def create_app(classifier: Classifier | None = None, model_path: str | None = None) -> FastAPI:
    app = FastAPI(title="Blood group slide reader", version=__version__)
    origins = os.environ.get("BLOODGRP_CORS", "http://localhost:5173,https://localhost:5173").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    model_path = model_path or os.environ.get("BLOODGRP_MODEL")
    if classifier is None and model_path:
        classifier = load_classifier(model_path)
        log.info("loaded model %s", model_path)
    app.state.classifier = classifier

    @app.get("/api/health")
    def health(request: Request):
        clf = request.app.state.classifier
        return {"status": "ok", "version": __version__, "model_loaded": clf is not None,
                "model": clf.info() if clf else None, "disclaimer": DISCLAIMER}

    @app.post("/api/analyze")
    async def analyze_endpoint(request: Request, image: UploadFile = File(...)):
        clf = request.app.state.classifier
        if clf is None:
            raise HTTPException(503, "No model loaded. Set BLOODGRP_MODEL to a trained model file.")
        if image.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, f"Unsupported file type {image.content_type!r}; send JPEG, PNG or WebP.")
        data = await image.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Image larger than 10 MB.")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(400, "Could not decode the image.")
        result = analyze(bgr, clf)
        # Images are processed in memory and not written to disk, unless BLOODGRP_DEBUG_UPLOADS names a
        # folder (for debugging only: it then keeps every uploaded photo with its result).
        debug_dir = os.environ.get("BLOODGRP_DEBUG_UPLOADS")
        if debug_dir:
            import hashlib, json, time
            d = Path(debug_dir)
            d.mkdir(parents=True, exist_ok=True)
            stem = f"{time.strftime('%Y%m%d-%H%M%S')}_{hashlib.md5(data).hexdigest()[:8]}"
            (d / f"{stem}{Path(image.filename or 'x.jpg').suffix or '.jpg'}").write_bytes(data)
            (d / f"{stem}.json").write_text(json.dumps({"filename": image.filename, "bytes": len(data),
                                                        "shape": list(bgr.shape), "result": result}, default=str))
        return result

    if FRONTEND_DIST.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
    return app


app = create_app()
