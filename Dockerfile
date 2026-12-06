# Stage 1: Build lightweight Vite + React frontend
FROM node:22-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Ultra-lightweight Python FastAPI + ONNX Runtime (MobileNetV3 + TinyRBCUNet, ~140 MB RAM for Render 512 MB Free Tier)
FROM python:3.11-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    HF_HOME=/tmp/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight CPU dependencies (ONNX Runtime replaces PyTorch/timm to stay well under Render 512 MB RAM)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
      fastapi uvicorn[standard] python-multipart pydantic \
      numpy opencv-python-headless pillow scikit-image scipy \
      openpyxl python-docx onnxruntime requests

# Copy backend code, built frontend, trained 1,823-cell Gold model, and PauNami Replicates seed
COPY backend/ ./backend/
COPY --from=frontend-build /app/frontend/dist ./frontend/dist
COPY saved_datasets/ ./saved_datasets/
COPY data/models/ ./data/models/

# Ensure writable data directory for SQLite & uploads (HF Spaces runs as uid 1000)
RUN mkdir -p /app/data/uploads /app/data/training_crops /app/data/exports && \
    chmod -R 777 /app/data

EXPOSE 7860
WORKDIR /app/backend
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
