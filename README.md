# PromptShield AI (Guardvane)

Offline prompt security analysis, architectural application risk assessment, implementation scope prediction, deterministic prompt hardening, and multi-criteria AI product comparison (`foundation_model`, `ide_assistant`, `app_builder`).

## Documentation & Quick Start

- Documentation index: [documentation/README.md](./documentation/README.md)
- API server: `.venv/bin/uvicorn main:app --port 8000` (health check: `GET /health`, docs: `/docs`)
- Unified CLI: `.venv/bin/python cli.py` (or `--mode {workflow,analyze,prompt-security,app-security,task,scope,complexity,secrets,compare,optimize,batch}`)
- Offline evaluation harness (read-only): `.venv/bin/python training/evaluate_models.py`
- Verification suite: `.venv/bin/pytest -q -k "not test_6_fastapi_endpoints"`

## Kaggle Datasets

1. https://www.kaggle.com/datasets/francisanto/promptshield-ai-security-dataset
2. https://www.kaggle.com/datasets/francisanto/promptshield-ai-prompt-understanding
