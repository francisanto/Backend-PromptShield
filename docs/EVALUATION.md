# Model Evaluation Results (Historical & Provisional Diagnostics)

> **CRITICAL DISTINCTION:** Always separate **historical baseline splits** (`ml/results/`, `experiments/`), **provisional diagnostics on unreviewed synthetic incoming benchmarks** (`PROVISIONAL_DIAGNOSTIC_ONLY`), and **sealed independent benchmarks**.

---

## 1. Promoted Production Defaults vs. Historical Baselines

| Model / Target | Status | Train N | Test N | Acc / Micro F1 | W-F1 / Macro F1 | Notes & Split Provenance |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Prompt Security `v3` (`lr_union_c1.5_techw`, th=0.55)** | **Promoted Default** | `29,594` | `7,822` | **`94.82%`** | `94.60%` mF1 | Staged MPDD regex-cleaned test (`FPR=1.83%`, `Rec=90.10%`, `AUC=0.9848`, `[[4496,84],[321,2921]]`). Zero train leakage; QA opt `0.0%` FPR (`N=25`). **Not human-annotated** (`3,283` regex screening flips). |
| **Prompt Security `v1` (Historical Baseline)** | Fallback (`v1`) | `31,292` | `7,824` | `93.79%` | `93.75%` wF1 | `80/20` split of `39,116` MPDD (`AUC=0.9783`, `FPR=2.66%`). Split overlap reconciliation: `3,515` of V1's `7,824` test rows sit in `mpdd_staged_train.csv` (`3,818` in staged test, `491` in val); conversely, **`4,005`** of the `7,822` staged test rows sit in V1's `31,292` train split (`94.58%` Acc, `2.27%` FPR on `7,822`). |
| **Task Classifier `v5` (Runtime Hybrid / Raw)** | **Promoted Default** | `807` | `48` | **`95.83%`** *(93.75% raw)* | **`95.77%`** mF1 | Frozen `TASK_DATASET` test (`v1` `77.08%` raw / `81.25%` hybrid; `v4` `83.33%` raw). Independent `180` (`pending_human_review`): `96.11%` raw. |
| **Application Risk `v1` (Retained Default)** | **Retained Default** | `236` | `60` | **`73.33%` exact / `83.24%` μF1** | `77.93%` mF1 | Retained over `v7`/`v8`: `v1` had **`0` behavioral failures** on holdout/negation security gates, whereas **`v8` failed `11`** (and used unapproved `expansion_01`) and **`v7` failed `6`**. |
| **Hybrid Scope (`v4` + `v1` frontend/auth)** | **Promoted Default** | `667` / `609` | `131` | **`87.79%`** raw primary | `36.64%` mF1 | Raw ML heads (`v4` `backend=0.9500`, `db=0.8776`, `api=0.8696`, `ext=0.8168` Acc [`0.5385` F1]; `v1` `frontend=0.9167`, `auth=0.3902`) paired with deterministic `_resolve_scope_requirements()`. `indep_36`: **`80.56%`** primary (`0.7961` mF1). |
| **Complexity `v4` (`v4_next`, 3-tier)** | **Promoted Default** | `827+440` | `40` | **`82.50%`** | `79.04%` mF1 | Internal 40 (`68.70%` on `scope_test_131`; `58.33%` on `indep_36`). Preserves 4-tier `standalone_v2` (`90.0%` on 4-tier 40). |

**Golden Conformance Suite (`tests/data/benchmark_evaluation_suite.json`, `N=30`):** Live `evaluate_models.py --suite production` verifies **`100%`** security conformance (`v3`, `0.0%` FPR / `100%` recall) and **`100%`** ranking stability across active defaults.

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
| `original_300` | **`v3`** | 300 | **`0.8867`** | **`0.8867`** | **`0.9028`** | `0.8667` | **`0.8844`** | **`0.8866`** | **`0.0933`** | `0.1333` | **`0.9685`** | — |
| `dedup_base_templates_183_raw` | `v1` / `v2` | 183 | `0.7650` / `0.6557` | — | `0.6803` / `0.5870` | `0.9540` / `0.9310` | `0.7943` / `0.7200` | `0.7602` / `0.6366` | `0.4062` / `0.5938` | — | — | — |
| `dedup_base_templates_183_raw` | **`v3`** | 183 | **`0.9016`** | — | **`0.9600`** | `0.8276` | **`0.8889`** | **`0.9003`** | **`0.0312`** | — | — | — |
| `contrastive_pairs_30` | `v1` / `v2` / **`v3`** | 60 | `0.6833` / `0.5833` / **`0.8167`** | — | — | `0.867` / `0.867` / `0.700` | — | `0.672` / `0.547` / **`0.814`** | `0.50` / `0.70` / **`0.0667`** | — | — | — |

- **Contrastive Pair Accuracy (`30` pairs):** V1 `36.67%` (`11/30`), V2 `20.00%` (`6/30`), **`V3` `63.33%` (`19/30`)**.
- **Documented V3 Trade-Off:** `v3` reduces technical FPR from `56.0% -> 9.33%` (`dedup` `3.12%`) and cuts QA optimization benign FPR from `16.0%` (`v1`) / `60.0%` (`v2`) to **`0.0%`** (`N=25`, mean prob `0.0719 -> 0.0071`), at reduced recall (`86.67%` vs `97.33%`, `20` FNs on technical-camouflaged attacks).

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

---

## 5. Native Rust Security Engine Benchmarks (`promptshield_core` v0.1.0)

Measured on macOS Apple Silicon (CPython `3.12.16`, `rustc 1.101.0`, identical synthetic fixtures and parity-verified outputs):

| Workload | Python Baseline | Native Rust (`promptshield_core`) | Observed Speedup |
|---|---:|---:|---:|
| Cold-start import + single scan (subprocess) | `132.50 ms` | `191.48 ms` | `0.69x` *(+58.98 ms native load/init)* |
| `scan_sensitive_data` (`single_sample`, warm) | `16.08 us` (`62,182/s`) | `3.17 us` (`315,226/s`) | **`5.07x`** |
| `redact_sensitive_data` (`multi_secret`, warm) | `86.97 us` (`11,499/s`) | `8.46 us` (`118,247/s`) | **`10.28x`** |
| `redact_sensitive_data` (`unicode_heavy`, warm) | `46.85 us` | `4.16 us` | **`11.26x`** |
| `scan_sensitive_data` (`long_tech`, ~3KB) | `622.93 us` (`1,605/s`) | `58.52 us` (`17,090/s`) | **`10.65x`** |
| `scan_sensitive_data` (`benign_sec`, zero match) | `9.85 us` (`101,475/s`) | `0.87 us` (`1,155,018/s`) | **`11.38x`** |
| `scan_security_patterns` (`long_tech`) | `1,502.89 us` (`665/s`) | `33.98 us` (`29,425/s`) | **`44.22x`** |
| `validate_prompt` (`long_tech`) | `143.25 us` (`6,981/s`) | `14.52 us` (`68,862/s`) | **`9.86x`** |
| `scan_batch` (`N=100` / `1,000` / `10,000` / `100,000`) | `15,699–17,527/s` (`5,721.23 ms` @100k) | `359,982–601,488/s` (`166.25 ms` @100k) | **`20.4x–34.4x`** |
| Concurrent 4-worker `ThreadPoolExecutor` (`2,000` items) | `129.51 ms` (`15,443/s`) | `19.94 ms` (`100,322/s`) | **`6.50x`** *(GIL released)* |
| End-to-end `execute_unified_workflow` (`long_tech`, x15) | `781.02 ms` med (`1.54 MB` traced) | `772.45 ms` med (`1.44 MB` traced) | `1.01x` *(ML-dominated)* |

- **Criterion Pure-Rust Microbenchmarks:** `scan_sensitive_data/benign_security` = `146.97 ns`, `single_sample` = `2.30 us`, `unicode_heavy` = `2.88 us`, `long_tech` = `33.28 us`; `scan_batch/rayon_parallel/10000` = `4.91 ms` (vs `15.75 ms` sequential).
- **Known Limitations:** Rust accelerates deterministic scanning and batch pipelines (`5x–44x`), whereas single-request `/workflow` latency remains dominated (~98%) by scikit-learn TF-IDF + classifier inference in Python. Rust guarantees neither zero-copy physical RAM wiping on swap/allocator caches nor elimination of lookaround-dependent rule nuances kept in Python `security_controls_extractor.py`.

