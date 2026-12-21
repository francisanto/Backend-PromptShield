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

## 2. Repository Consolidation Roadmap (V7 Stages 5–9 Pending Approval)

- **Stage 5 (Evaluation Consolidation):** Consolidate `evaluate_injection_benchmark.py` and `evaluate_complexity_benchmark.py` cleanly behind `training/evaluate_models.py` (`training/metrics_utils.py`, consistent `--benchmark-mode provisional|official`).
- **Stage 6 (Dataset & Archive Hygiene):** Unify all canonical/benchmark/review assets under `data/manifests/dataset_manifest.json`, isolate sealed evaluation files cleanly under `data/benchmarks/`, and archive historical experiment runners/one-off prep scripts.
- **Stage 7 (Dead Code Pruning):** Remove verified obsolete `training/train_ranker.py` and `models/ranker/ranker_weights.json` (plus approved superseded experiment binaries).
- **Stage 8 (Runtime Simplification):** Modularize `cli.py` menu handlers into `analyzers/cli/`, unify model loading/path lookup through `analyzers/model_registry.py`, and eliminate duplicate feature extraction calls in `workflow_orchestrator.py`.
- **Stage 9 (Docker & Env Alignment):** Align `Dockerfile` (`python:3.12-slim`) with CI and `.venv`, excluding research `data/reports/`, `data/staging/`, and `training/` bloat from the runtime image.

