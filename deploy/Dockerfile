# CPU image. Build from your INTERNAL mirrors (set PIP_INDEX_URL / base image registry).

# ---------------------------------------------------------------------------------------------------
# Stage 1 - DINOv2 matcher model (facebook/dinov2-small, Apache-2.0) as ONNX.
# Uses models/dinov2/dinov2_vits14.onnx from your folder when it is there. Otherwise this stage downloads
# the weights from Hugging Face and converts them with tools/export_dinov2_onnx.py, so a fresh clone
# builds with plain `docker compose -f deploy/docker-compose.yml up -d --build`.
# Internet is needed only on the machine that BUILDS the image, and only the first time (the result is
# cached by Docker). The running containers never download anything.
# Behind a mirror: --build-arg TORCH_INDEX_URL=... / PIP_INDEX_URL=... / HF_ENDPOINT=...
# ---------------------------------------------------------------------------------------------------
FROM python:3.12-slim AS dinov2
ARG PIP_INDEX_URL
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG HF_ENDPOINT=https://huggingface.co
ARG DINOV2_REPO=facebook/dinov2-small
WORKDIR /build
COPY tools/export_dinov2_onnx.py ./
# "model[s]" is an optional copy: with BuildKit (default in Docker Desktop / Compose v2) it copies
# nothing, without an error, when there is no models/ folder.
COPY model[s] /ctx/models/
RUN mkdir -p /out \
    && found=$(find /ctx -path '*dinov2/dinov2_vits14.onnx' -size +1k 2>/dev/null | head -n 1) \
    && if [ -n "$found" ]; then \
      cp "$found" /out/dinov2_vits14.onnx \
      && echo "DINOv2: using models/dinov2/dinov2_vits14.onnx from the build folder"; \
    else \
      echo "DINOv2: models/dinov2/dinov2_vits14.onnx not found - downloading $DINOV2_REPO and exporting it" \
      && pip install --no-cache-dir --index-url "$TORCH_INDEX_URL" "torch==2.9.1" \
      && pip install --no-cache-dir "transformers>=4.45,<5" "onnx>=1.17" "onnxscript>=0.5" "huggingface_hub>=0.25" \
      && python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ['DINOV2_REPO'], local_dir='/build/dinov2-small', allow_patterns=['*.json', '*.safetensors'])" \
      && python export_dinov2_onnx.py --model-dir /build/dinov2-small --out /out/dinov2_vits14.onnx \
      && test -s /out/dinov2_vits14.onnx; \
    fi

# ---------------------------------------------------------------------------------------------------
# Stage 2 - the card agent
# ---------------------------------------------------------------------------------------------------
FROM python:3.12-slim
ARG PIP_INDEX_URL
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    CARDAGENT_ROOT=/app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends \
      tesseract-ocr tesseract-ocr-ara libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-base.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY config ./config
COPY registry ./registry
COPY tools ./tools
# DINOv2 ONNX model from stage 1 (your file, or the one exported during the build)
COPY --from=dinov2 /out/dinov2_vits14.onnx ./models/dinov2/dinov2_vits14.onnx
# fail the build (not the first request) if the model file is unusable
RUN python -c "import onnxruntime as o; s = o.InferenceSession('models/dinov2/dinov2_vits14.onnx', providers=['CPUExecutionProvider']); print('DINOv2 ONNX ok, output', s.get_outputs()[0].shape)"
# OCR: PaddleOCR models on ONNX Runtime (PP-OCRv6 shipped in the rapidocr package); mount
# models/paddleocr for the Arabic recogniser. Tesseract is installed as an alternative engine.
RUN useradd -r -u 10001 agent && mkdir -p /app/data/reference_store /app/data/run_store /app/data/evaluations /app/data/backups /app/models \
    && chown -R agent /app/data
USER agent
# Fail the image build on an invalid registry. The vectors live in Qdrant and are synced at deploy
# time (registry-sync service in docker-compose.yml / a Kubernetes Job) or managed through the API.
RUN python tools/sync_registry.py --validate-only
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8080/health/ready || exit 1
CMD ["uvicorn", "cardagent.api.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
