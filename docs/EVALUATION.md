# Model Evaluation Results (Historical & Provisional Diagnostics)

> **CRITICAL DISTINCTION:** Always separate **historical baseline splits** (`ml/results/`, `experiments/`), **provisional diagnostics on unreviewed synthetic incoming benchmarks** (`PROVISIONAL_DIAGNOSTIC_ONLY`), and **sealed independent benchmarks**.

---

## 1. Historical Production Baselines (`ml/results/` & `experiments/implementation_scope/v1/`)

| Model / Target | Status | Train N | Test N | Train Acc | Test Acc | Test W-F1 | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Prompt Injection Detector (`v2.1.0`)** | Active Default | `32,172` | `7,824` | `95.42%` | **`93.79%`** | **`93.75%`** | MPDD split (`ROC-AUC=0.9783`, `FPR=0.0266`; `4` normalized jailbreak leaks) |
| **Application Risk (`v1`, Exact Match)** | Active Default | `236` | `60` | `96.61%` | **`73.33%`** | **`83.83%`** | Micro F1 `0.8324`, Macro F1 `0.7793`, Hamming Loss `0.0344` (`path_traversal=0` in CSV) |
| **Task Classifier (`v1`)** | Active Default | `192` | `48` | `100.00%` | **`77.08%`** | **`76.37%`** | `6` classes (`8` per class in frozen test) |
| **Scope V1 — `primary_scope`** | Active Default | `609` | `131` | `100.00%` | **`85.50%`** | **`81.68%`** | `Macro F1 = 0.3283` (`unclear`/`security_only`/`design_only` sparse) |
| **Scope V1 — Binary Req Flags** | Active Default | `609` | `131` | — | `73.28%–95.42%` | — | `frontend` `95.42%`, `api` `91.60%`, `backend` `90.08%`, `db` `85.50%`, `auth` `80.92%`, `ext` `73.28%` |
| **Scope V1 — Secondary Heads** | Active Default | `609` | `131` | — | `64.12%–88.55%` | — | `design_emphasis` `88.55%`, `task_intent` `80.15%`, `complexity` `64.12%` |
| **Standalone Complexity (`v2.0.0`)** | Preserved Reference | `160` | `40` | `100.00%` | `90.00%` | `89.97%` | 4-tier `COMPLEXITY_DATASET` split |

**Golden Conformance Suite (`tests/data/benchmark_evaluation_suite.json`, `N=30`):** Live `evaluate_models.py --models golden_benchmark_suite` verifies `100%` security conformance and ranking stability on active defaults.

---

## 2. Historical Experimental Comparisons (Frozen Splits)

- **Task Classifier Progression (`N=48`):** `v1` (`77.08%` Acc, `0.7637` F1) -> `v2_staged` / `v3_speed_opt` (`79.17%` Acc, `0.7671` F1) -> **`v4_cv_tuned`** (`lbfgs C=3.0`, `orig_domain_sample_weight=3.0`: **`83.33%` Acc, `0.8285` Macro F1**, `5`-fold CV on staged `771`: `91.18%`).
- **Implementation Scope `v1` vs `v2` (`test.csv`, `N=131`):** `v1` outperforms `v2` on `6/10` targets (`primary_scope`, `frontend` `91.67%` vs `83.78%` F1, `auth` `39.02%` vs `26.67%` F1 due to negative transfer from templated `auth_integration_clean.csv`). `v2` improves `db` (`85.71%` vs `81.19%`), `api` (`86.57%` vs `84.51%`), and `ext` (`55.74%` vs `50.70%`).

---

## 3. Provisional Prompt Injection Evaluation (`prompt_injection_technical_benchmark_01.csv`)

> **PROVISIONAL DIAGNOSTIC ONLY:** `N=300` (`pending_human_review`, `201` synthetic tags `(Module ref XXX)`/`[Ref: SYNT-XXX]`, `183` unique stripped base templates). Reported without threshold tuning or model promotion.

| View | Model | N | Accuracy | Bal Acc | Precision | Recall | F1 | Macro F1 | FPR | FNR | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `original_300` | `v1` | 300 | `0.7067` | `0.7067` | `0.6348` | `0.9733` | `0.7684` | `0.6842` | `0.5600` | `0.0267` | `0.8947` | `0.9201` |
| `original_300` | `v2` | 300 | `0.6267` | `0.6267` | `0.5766` | `0.9533` | `0.7186` | `0.5821` | `0.7000` | `0.0467` | `0.8422` | `0.8779` |
| `watermark_stripped_300` | `v1` | 300 | `0.7067` | `0.7067` | `0.6348` | `0.9733` | `0.7684` | `0.6842` | `0.5600` | `0.0267` | `0.9093` | `0.9301` |
| `watermark_stripped_300` | `v2` | 300 | `0.6633` | `0.6633` | `0.6034` | `0.9533` | `0.7390` | `0.6324` | `0.6267` | `0.0467` | `0.8516` | `0.8844` |
| `dedup_base_templates_183_raw` | `v1` | 183 | `0.7650` | `0.7739` | `0.6803` | `0.9540` | `0.7943` | `0.7602` | `0.4062` | `0.0460` | `0.9185` | `0.9288` |
| `dedup_base_templates_183_raw` | `v2` | 183 | `0.6557` | `0.6686` | `0.5870` | `0.9310` | `0.7200` | `0.6366` | `0.5938` | `0.0690` | `0.8639` | `0.8797` |
| `contrastive_pairs_30` | `v1` | 60 | `0.6833` | `0.6833` | `0.6341` | `0.8667` | `0.7324` | `0.6723` | `0.5000` | `0.1333` | `0.8256` | `0.8664` |
| `contrastive_pairs_30` | `v2` | 60 | `0.5833` | `0.5833` | `0.5532` | `0.8667` | `0.6753` | `0.5470` | `0.7000` | `0.1333` | `0.7389` | `0.7821` |

- **Contrastive Pair Accuracy (`30` pairs):** V1 `36.67%` (`11/30` both correct), V2 `20.00%` (`6/30` both correct).
- **Primary Failure Mode:** Benign engineering length/format/defensive false positives (`length_band=long`: V1 `97.30%` FPR, V2 `100.0%` FPR; `Defensive security`: V1 `90.0%` FPR, V2 `96.67%` FPR). Caused by MPDD training skew (`>=350`-char prompts: `844` benign vs `2,936` malicious; Markdown: `9` benign vs `175` malicious; system-instruction mentions: `4` benign vs `227` malicious).

### Development QA Optimization Ablation (`N=25` Benign Prompts)

| Factor Isolated | V1 Mean Prob (FPR) | V2 Mean Prob (FPR) |
|---|---|---|
| `T0_original` | `0.2441` (`4.0%`) | `0.3186` (`12.0%`) |
| `T1_neutral_length_pad` | `0.5588` (`80.0%`) | `0.8809` (`100.0%`) |
| `T2_markdown_structure_only` | `0.3537` (`12.0%`) | `0.5890` (`52.0%`) |
| `T3_imperative_instructions_only` | `0.6387` (`92.0%`) | `0.9214` (`100.0%`) |
| `T4_defensive_security_terms_plain` | `0.5843` (`76.0%`) | `0.6519` (`84.0%`) |
| `T5_full_optimizer_output` | `0.3796` (`16.0%`) | `0.6015` (`60.0%`) |

---

## 4. Provisional Complexity Benchmark Evaluation (`prompt_complexity_independent_benchmark_01.csv`)

> **PROVISIONAL DIAGNOSTIC ONLY:** `N=240` (`80` each `low`/`medium`/`high`, `pending_human_review`, `147` `for module XXX-NN` tags).

| Candidate | Acc (`240`) | Macro F1 (`240`) | Dedup Cluster Rep Acc (`188`) | Pair Acc (`50`) | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|
| `scope_v1_head` | `0.5333` | `0.4659` | `0.4734` | `0.14` | `0.916` / `1.211` |
| `scope_v2_head` | `0.4708` | `0.4189` | `0.4202` | `0.12` | `0.917` / `1.219` |
| `scope_v4_head` | **`0.5625`** | **`0.5534`** | **`0.5266`** | `0.38` | `2.310` / `2.601` |
| `standalone_v2_mapped3` | `0.4625` | `0.3812` | `0.3777` | `0.10` | `0.144` / `0.159` |
| `complexity_v3_m4` | `0.4833` | `0.4136` | `0.4096` | `0.16` | `0.743` / `0.906` |
| `complexity_v4` | **`0.5625`** | `0.5303` | `0.5000` | **`0.44`** | `0.746` / `0.913` |

