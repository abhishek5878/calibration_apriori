# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1: builder — install Python dependencies with C extensions
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

COPY requirements.txt .
RUN pip install --prefix=/install --no-cache-dir -r requirements.txt \
 && pip install --prefix=/install --no-cache-dir "gunicorn>=21.2.0"


# ---------------------------------------------------------------------------
# Stage 2: runtime — minimal image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

# libgomp1: required by HDBSCAN/numpy C extensions at runtime
# curl: required by HEALTHCHECK
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Non-root user
RUN groupadd -g 1001 apriori && useradd -u 1001 -g apriori -s /bin/sh -m apriori

WORKDIR /app

# Copy source (data/ and product_flow/ are excluded via .dockerignore — mount at runtime)
COPY --chown=apriori:apriori . .

USER apriori

ENV LOG_FORMAT=json \
    LOG_LEVEL=INFO \
    WEB_CONCURRENCY=4 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# --timeout 120: LLM calls with tenacity retries can take 60-90 s
CMD gunicorn app:app \
    --worker-class uvicorn.workers.UvicornWorker \
    --workers ${WEB_CONCURRENCY} \
    --bind 0.0.0.0:${PORT} \
    --timeout 120 \
    --keep-alive 5 \
    --access-logfile - \
    --error-logfile - \
    --log-level warning
