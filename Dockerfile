# syntax=docker/dockerfile:1

FROM python:3.12-slim AS base

# tesseract-ocr        -> image text extraction
# libgl1/libglib2.0-0  -> Pillow + torch runtime libs
# poppler-utils        -> pdfplumber page rendering helpers
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-eng \
        poppler-utils \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# Dependencies are installed before the source is copied so that editing code
# does not invalidate the (slow) dependency layer.
COPY pyproject.toml README.md LICENSE ./
RUN pip install --upgrade pip && pip install -e .

COPY app ./app
COPY frontend ./frontend
COPY scripts ./scripts

# Run as a non-root user; the model cache and Milvus file must be writable.
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data /home/app/.cache \
    && chown -R app:app /app /home/app
USER app

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
