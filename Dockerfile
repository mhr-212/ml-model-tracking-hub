# ============================================================
# ML Model Performance Tracking — Dockerfile
# ============================================================
# Multi-stage build:
#   base     — shared Python deps
#   mlflow   — MLflow tracking server
#   dashboard — Streamlit dashboard (default)
# ============================================================

# ── Stage 1: Base ──────────────────────────────────────────
FROM python:3.11-slim AS base

LABEL maintainer="Muhammad Haroon Rasheed <mhr@mlops.local>"
LABEL description="ML Model Performance Tracking — MLOps Platform"
LABEL version="1.0.0"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        build-essential \
        libpq-dev \
        git \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python deps
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# ── Stage 2: MLflow Server ─────────────────────────────────
FROM base AS mlflow

COPY . .

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:5000/health || exit 1

CMD ["mlflow", "server", \
     "--backend-store-uri", "sqlite:///mlflow.db", \
     "--default-artifact-root", "/mlflow/artifacts", \
     "--host", "0.0.0.0", \
     "--port", "5000"]

# ── Stage 3: Dashboard ─────────────────────────────────────
FROM base AS dashboard

COPY . .

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "src/monitoring/dashboard.py", \
     "--server.port", "8501", \
     "--server.address", "0.0.0.0", \
     "--server.headless", "true"]
