# Experimental Benchmarks

Consolidated Markdown results from `experiments/task_classifier/` (`v2_staged`, `v3_speed_opt`, `v4_cv_tuned`, `v5_dataset_expansion`) and `experiments/implementation_scope/` (`v1` vs `v2`), derived directly from their JSON evaluation artifacts.

---

## 1. Task Classifier Experiments (`v1` -> `v4`, plus gated `v5`)

All `v2–v4` candidates train on `data/clean/staged/task_classifier_staged_train.csv` (`771` rows = `192` original + `579` accepted synthetic) while preserving strict isolation from the frozen `48`-row `TASK_DATASET` held-out test set.

### A. Frozen Test Set Progression (`N=48`)

| Version | Configuration Summary | Opt-In Runtime? | Test Acc | Macro P | Macro/Weighted F1 | Acc Δ vs V1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`v1` (Production Default)** | `192` orig train, `liblinear C=1.5`, `max_features=6000` | Default | `77.08%` | `0.7887` | `0.7637` | — |
| **`v2_staged`** | `771` staged train, matched `liblinear C=1.5` | No | `79.17%` | `0.7832` | `0.7671` | `+2.09%` (`+1` net) |
| **`v3_speed_opt`** | `float32` TF-IDF + `pickle.HIGHEST_PROTOCOL` (same hyperparams as `v2`) | No | `79.17%` | `0.7832` | `0.7671` | `+2.09%` (`+1` net) |
| **`v4_cv_tuned`** | **`771` staged, `lbfgs C=3.0`, `orig_domain_sample_weight=3.0`, `float32`** | **Yes (`task_version="v4"`)** | **`83.33%`** | **`0.8471`** | **`0.8285`** | **`+6.25%` (`+3` net)** |
| `v5_dataset_expansion` | Script prepared; `215` expansion + `180` eval await review | `PENDING_HUMAN_REVIEW` | *(N/A)* | — | — | — |

### B. Statistical Uncertainty on `N=48` (`v1` vs `v2` Audit, `gap_analysis_results.json`)
- Wilson 95% CI on `N=48`: `v1` `77.08%` `[63.46%, 86.69%]` vs. `v2` `79.17%` `[65.74%, 88.27%]`.
- Exact McNemar discordant pairs test (`v1` vs `v2`): fixed `4`, regressed `3`, exact $p = 1.0$. Because each test class has only `8` samples (`±1` item = `±12.5%`), small-sample variance is high.

### C. 5-Fold Stratified Cross-Validation Results

| Protocol | `v1` / `v2` Match CV Acc (Mean ± Std) | `v4_cv_tuned` CV Acc (Mean ± Std) | `v4` Macro F1 (Mean ± Std) |
| :--- | :---: | :---: | :---: |
| **Protocol A:** Original `192` train (5-fold) | `79.18% ± 9.45%` (`Macro F1: 0.7959`) | — | — |
| **Protocol B:** Staged `771` train (5-fold) | `90.80% ± 1.88%` (`Macro F1: 0.9071`) | **`91.18% ± 1.74%`** | **`0.9116 ± 0.0178`** |
| **Protocol C:** Original `192` val folds, trained on fold + `579` synth | `76.06% ± 5.88%` | **`81.27% ± 4.59%`** | **`0.8105 ± 0.0439`** |

*(Domain weighting `orig_domain_sample_weight=3.0` + `lbfgs C=3.0` in `v4` recovered `5.21` percentage points on Protocol C original-distribution validation folds.)*

### D. `v4_cv_tuned` Per-Class Frozen Test Performance (`N=48`) & Matrix

| Class (`N=8` each) | `v4` Precision | `v4` Recall | `v4` F1 | `v1` F1 | `v4` Train (`N=771`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `code_generation` | `1.0000` | `0.8750` | **`0.9333`** | `0.8000` | `1.0000` (`131`) |
| `creative_and_writing` | `0.7273` | `1.0000` | **`0.8421`** | `0.8000` | `1.0000` (`123`) |
| `data_analysis` | `0.6667` | `0.7500` | `0.7059` | `0.7143` | `1.0000` (`130`) |
| `general_instruction` | `0.8000` | `0.5000` | `0.6154` | `0.6154` | `1.0000` (`123`) |
| `reasoning_and_math` | `1.0000` | `0.8750` | **`0.9333`** | `0.8750` | `1.0000` (`132`) |
| `security_analysis` | `0.8889` | `1.0000` | **`0.9412`** | `0.7778` | `1.0000` (`132`) |

`v4` Frozen Test Confusion Matrix (`[code, creative, data, general, reasoning, security]`):
`[[7, 0, 1, 0, 0, 0], [0, 8, 0, 0, 0, 0], [0, 1, 6, 0, 0, 1], [0, 2, 2, 4, 0, 0], [0, 0, 0, 1, 7, 0], [0, 0, 0, 0, 0, 8]]`

### E. Speed Profiling (`25` runs on `771` rows)

| Metric | `v2_staged` | `v3_speed_opt` | `v4_cv_tuned` |
| :--- | :---: | :---: | :---: |
| Median Pipeline Fit | `17.23 ms` | `17.28 ms` | `65.09 ms` (`lbfgs`) |
| Median Serialization | `38.75 ms` (`joblib`) | `4.11 ms` (`HIGHEST_PROTOCOL`) | `4.51 ms` |
| Median Total End-to-End Build | `56.92 ms` | `22.19 ms` | `71.74 ms` |
| Median Artifact Load (`joblib`) | `16.70 ms` | `17.04 ms` | `23.83 ms` |
| Median Single Prompt Inference | `0.3425 ms` | `0.3300 ms` | `0.4267 ms` |
| Artifact Size (SHA-256) | `538,178 B` | `514,065 B` | `514,128 B` (`8a69d024...`) |

---

## 2. Implementation Scope Predictor: `v1` Baseline vs. `v2` Candidate

Both versions are evaluated strictly on the **identical frozen partitions**: `val.csv` (`129` rows) and `test.csv` (`131` rows). `v1` trains on `609` clean rows (`14,628` features); `v2` trains on `Corpus A` (`659`) and `Corpus B` (`1,659`, `15,000` features).

### A. Multiclass & Binary Requirement Comparison (`test.csv`, `N=131`)

| Target Dimension | V1 Config ($\theta$) | V1 Val Metric | V1 Test Acc | V1 Test F1 / M-F1 | V2 Config ($\theta$) | V2 Val Metric | V2 Test Acc | V2 Test F1 / M-F1 | Better on Test F1 |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| **`primary_scope`** (6 cls) | `C=2.0`, balanced | `0.3327` (M-F1) | **`85.50%`** | **`0.3283`** (`W: 0.8168`) | `C=5.0`, balanced | `0.3210` | `83.97%` | `0.3149` (`W: 0.8101`) | **V1** |
| **`frontend_required`** | `C=5.0`, None (`0.35`) | `0.8155` | **`95.42%`** | **`0.9167`** (`TN92 FP3 FN3 TP33`) | `C=5.0`, None (`0.36`) | `0.8317` | `90.84%` | `0.8378` (`TN88 FP7 FN5 TP31`) | **V1** |
| **`backend_required`** | `C=2.0`, None (`0.55`) | `0.9418` | `90.08%` | **`0.9360`** (`TN23 FP10 FN3 TP95`) | `C=1.0`, None (`0.62`) | `0.9412` | `90.08%` | `0.9340` (`TN26 FP7 FN6 TP92`) | **V1** |
| **`database_required`** | `C=1.0`, bal (`0.40`) | `0.8491` | `85.50%` | `0.8119` (`TN71 FP13 FN6 TP41`) | `C=2.0`, None (`0.30`) | `0.8485` | **`89.31%`** | **`0.8571`** (`TN75 FP9 FN5 TP42`) | **V2** |
| **`api_required`** | `C=1.0`, None (`0.30`) | `0.9000` | `91.60%` | `0.8451` (`TN90 FP6 FN5 TP30`) | `C=2.0`, None (`0.34`) | `0.9123` | **`93.13%`** | **`0.8657`** (`TN93 FP3 FN6 TP29`) | **V2** |
| **`authentication_required`** | `C=0.5`, bal (`0.35`) | `0.6154` | **`80.92%`** | **`0.3902`** (`TN98 FP20 FN5 TP8`) | `C=0.5`, bal (`0.22`) | `0.5000` | `74.81%` | `0.2667` (`TN92 FP26 FN7 TP6`) | **V1** |
| **`external_integration_required`** | `C=0.5`, bal (`0.35`) | `0.6667` | `73.28%` | `0.5070` (`TN78 FP32 FN3 TP18`) | `C=5.0`, bal (`0.17`) | `0.6389` | **`79.39%`** | **`0.5574`** (`TN87 FP23 FN4 TP17`) | **V2** |
| **`design_emphasis`** (3 cls) | `C=5.0`, balanced | `0.5169` (M-F1) | **`88.55%`** | **`0.6987`** (`W: 0.8727`) | `C=5.0`, balanced | `0.5166` | `87.02%` | `0.6581` (`W: 0.8551`) | **V1** |
| **`complexity`** (3 cls) | `C=1.0`, balanced | `0.6442` (M-F1) | `64.12%` | `0.5338` (`W: 0.6252`) | `C=1.0`, balanced | `0.6507` | **`64.89%`** | **`0.5679`** (`W: 0.6404`) | **V2** |
| **`task_intent`** (6 cls) | `C=5.0`, balanced | `0.7019` (M-F1) | **`80.15%`** | **`0.6436`** (`W: 0.8028`) | `C=5.0`, balanced | `0.7253` | `79.39%` | `0.6294` (`W: 0.7927`) | **V1** |

### B. Why `v1` Remains Production Default
1. **`v1` outperforms `v2` on `6` of `10` test targets**, including `primary_scope`, `frontend_required` (`+7.89` F1 points), `authentication_required` (`+12.35` F1 points — `v2`'s 1,000 templated `auth_integration_clean.csv` rows raised false positives from `20` to `26` on unseen styles), `design_emphasis`, and `task_intent`.
2. Naive per-target mixing is avoided in production because `v1` and `v2` operate on distinct `FeatureUnion` dimensions (`14,628` vs. `15,000`), preserving clean provenance and fast single-pass inference.

---

## 3. Unverified Experimental Artifact
- `experiments/application_security/v6/model.pkl` (`821,423 B`) exists in the local workspace without an accompanying training script, dataset manifest, or JSON metrics file; **no verified evaluation metrics are available** for this artifact.
