# BioSymphony v2.0 — Production Dockerfile
# Multi-stage: UV resolver → slim runtime

# ── Stage 1: Dependency resolution with uv ──────────────────────────────
FROM python:3.10-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen --no-dev --no-install-project

# ── Stage 2: Slim runtime image ─────────────────────────────────────────
FROM python:3.10-slim AS runtime

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"

# Copy project source
COPY src/ src/
COPY config/ config/
COPY prototypes/ prototypes/
COPY experiments/ experiments/

# Default: run the toy prototype runner
CMD ["python", "prototypes/run_prototypes.py"]
