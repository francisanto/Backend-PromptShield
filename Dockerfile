FROM python:3.12-slim AS rust-builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CARGO_HOME=/root/.cargo \
    RUSTUP_HOME=/root/.rustup \
    PATH="/root/.cargo/bin:${PATH}"

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
      curl ca-certificates build-essential pkg-config \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable \
    && pip install --no-cache-dir "maturin>=1.7,<2.0" \
    && rm -rf /var/lib/apt/lists/*

COPY native/promptshield-core ./native/promptshield-core

RUN maturin build --release \
      --manifest-path native/promptshield-core/Cargo.toml \
      --out /wheels

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
COPY --from=rust-builder /wheels/*.whl /wheels/

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir /wheels/*.whl \
    && rm -rf /wheels

COPY analyzers ./analyzers
COPY models ./models
COPY main.py cli.py README.md LICENSE pyproject.toml ./

ARG ARTIFACT_SOURCE=""
RUN if [ -n "$ARTIFACT_SOURCE" ]; then \
      python -m analyzers.model_registry install --source "$ARTIFACT_SOURCE" --scope production; \
    fi && \
    if [ -f "models/prompt_security/v3/model.pkl" ]; then \
      python -m analyzers.model_registry verify --production-only; \
    else \
      python -m analyzers.model_registry status --production-only || true; \
    fi && \
    python -c "import fastapi, uvicorn, pydantic, sklearn, joblib, tiktoken, promptshield_core; assert promptshield_core.engine_info()['backend'] == 'rust'" && \
    useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]
