FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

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
    python -c "import fastapi, uvicorn, pydantic, sklearn, joblib, tiktoken" && \
    useradd --create-home --shell /bin/bash appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

