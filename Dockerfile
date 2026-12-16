# Small CPU image for Render's free plan (512 MB): onnxruntime instead of PyTorch.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt

RUN useradd -m -u 1000 app
WORKDIR /app
COPY --chown=app bloodgrp/ bloodgrp/
COPY --chown=app frontend/dist/ frontend/dist/
COPY --chown=app models/ models/
USER app

ENV BLOODGRP_MODEL=models/mobilenetv2.onnx
EXPOSE 10000
# Render sets PORT; one worker keeps memory low.
CMD ["sh", "-c", "uvicorn bloodgrp.api:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
