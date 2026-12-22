# PromptShield AI — Technical Roadmap

---

## 1. Active Data & Model Priorities

1. **Prompt Injection V3 Targeted Training ([PROMPT_INJECTION_V3_TRAINING_DATA_SPEC.md](../data/reports/specifications/PROMPT_INJECTION_V3_TRAINING_DATA_SPEC.md)):**
   - Externally generate `2,400` diverse records (`1,600` benign / `800` context-sensitive adversarial across `9` engineering categories) balancing length bands, Markdown formatting, worker/distributed specs, AI/RAG/MCP tools, auth/authz, and defensive security discussions.
   - Pair with repaired `prompt_injection_technical_diagnostic_v2.csv` (`320` rows) and a fresh sealed holdout (`prompt_injection_final_holdout_01.csv`, `360` rows) defined in [INJECTION_BENCHMARK_REPAIR_AND_HOLDOUT_SPEC.md](../data/reports/specifications/INJECTION_BENCHMARK_REPAIR_AND_HOLDOUT_SPEC.md).
2. **Scope Contrast Cleanup (`scope_auth_external_contrast_01.csv`):**
   - Clean `117` repeated README boilerplate padding rows, deduplicate `48` cloned template clusters (`163` rows), repair `21` `"JavaScript Django"` strings, and complete human review before retraining authentication and external-integration heads.
3. **Complexity Benchmark Cleanup (`prompt_complexity_independent_benchmark_01.csv`):**
   - Strip `147` `for module XXX-NN` suffixes, replace cloned template families (`97` rows), complete human review, and add terminology-invariant `low`-complexity prompts.

---

## 2. Repository Consolidation Status (V7)

- **Stages 1–7 (Completed):** Temporary/cache cleanup, canonical documentation consolidation, machine-path portability fixes, unified `training/evaluate_models.py` harness with checksum-bound approval gates, canonical 67-entry `dataset_manifest.json`, external archival of 45 historical research files (`PromptShield-Research-Archive`), dead ranker pruning, SHA-256 artifact installer CLI (`analyzers/model_registry.py`), and Python `3.12` alignment in Docker/CI.
- **Stage 8 (Deferred Low-Risk Boundary):** Repeated model loader validation was deduplicated (`prompt_security_analyzer.py`, `prompt_analyzer.py`), while major interactive menu modularization in `cli.py` remains deferred as an optional refactor so existing CLI contracts remain intact.
- **Stage 9 (Pending Host Execution):** `Dockerfile` and `.github/workflows/ci.yml` (`docker-smoke`) are configured; live `docker build` / container inference verification remains pending on a Docker-enabled host.

