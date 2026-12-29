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

## 2. Repository Consolidation & Release Promotion Status (V7)

- **Stages 1–7 & Final Promotion (Completed):** Repository cleanup, `45`-file external research archive, canonical `67`-entry dataset manifest, unified `evaluate_models.py` harness, SHA-256 artifact packaging under `models/` (`v3`, `v5`, `v1`, hybrid `v4`/`v1` scope, `v4` complexity), and `233/233` passing regression tests.
- **Stage 8 (Deferred Low-Risk Boundary):** Repeated model loader validation and stop-word OOV safeguards were fixed; large interactive menu refactoring inside `cli.py` remains deferred post-submission.
- **Stage 9 (Pending Host Execution):** `Dockerfile` and `.github/workflows/ci.yml` (`docker-smoke`) are configured; live Docker container build & Google Cloud Run deployment remain pending on a Docker-enabled host.

