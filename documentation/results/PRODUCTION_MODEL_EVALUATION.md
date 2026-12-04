# Production & Legacy Model Evaluation Results

Compiled directly from `ml/results/` artifacts (`all_models_train_test_audit.json`, `prompt_security_metrics.json`, `application_risk_metrics.json`, `task_classifier_metrics.json`, `complexity_metrics.json`, `unified_evaluation_summary.json`, `models/complexity/metadata.json`) and `experiments/implementation_scope/v1/test_evaluation_metrics.json`.

> **Audit Caveat:** Training scripts for Task Classifier V1, Prompt Security, Application Risk, and Complexity reconstruct `train_test_split(..., random_state=42)` dynamically in memory rather than loading static split CSVs. `training/evaluate_models.py` reads the stored `ml/results/*.json` summaries for those models rather than running fresh split-level inference, and omits `Application Risk` and `Implementation Scope`.

---

## 1. Master Train vs. Held-Out Test Summary

| Model / Target | Runtime Status | Train N | Test N | Train Acc | Test Acc | Train W-F1 | Test W-F1 | Acc Gap |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prompt Injection Detector (`v2.1.0`)** | Active (`POST /analyze`, CLIs) | `32,172` | `7,824` | `95.42%` | **`93.79%`** | `95.39%` | **`93.75%`** | `+1.63%` |
| **Application Risk (`v1`, Exact Match)** | Active (`POST /analyze`, CLIs) | `236` | `60` | `96.61%` | **`73.33%`** | `98.45%` | **`83.83%`** | `+23.28%` |
| **Task Classifier (`v1`)** | Active Default (`POST /analyze`, `/compare-models`) | `192` | `48` | `100.00%` | **`77.08%`** | `100.00%` | **`76.37%`** | `+22.92%` |
| **Scope V1 — `primary_scope`** | Active Default (`workflow_orchestrator`, CLIs) | `609` | `131` | `100.00%` | **`85.50%`** | `100.00%` | **`81.68%`** | `+14.50%` |
| **Scope V1 — `frontend_required`** (`θ=0.35`) | Active Default | `609` | `131` | `100.00%` | **`95.42%`** | `100.00%` | **`95.42%`** | `+4.58%` |
| **Scope V1 — `backend_required`** (`θ=0.55`) | Active Default | `609` | `131` | `99.84%` | **`90.08%`** | `99.84%` | **`89.66%`** | `+9.76%` |
| **Scope V1 — `database_required`** (`θ=0.40`) | Active Default | `609` | `131` | `98.03%` | **`85.50%`** | `98.04%` | **`85.68%`** | `+12.53%` |
| **Scope V1 — `api_required`** (`θ=0.30`) | Active Default | `609` | `131` | `99.51%` | **`91.60%`** | `99.51%` | **`91.64%`** | `+7.90%` |
| **Scope V1 — `authentication_required`** (`θ=0.35`) | Active Default | `609` | `131` | `93.76%` | **`80.92%`** | `94.59%` | **`83.76%`** | `+12.84%` |
| **Scope V1 — `external_integration_required`** (`θ=0.35`) | Active Default | `609` | `131` | `87.03%` | **`73.28%`** | `88.41%` | **`76.71%`** | `+13.75%` |
| **Scope V1 — `design_emphasis`** | Active Default | `609` | `131` | `100.00%` | **`88.55%`** | `100.00%` | **`87.27%`** | `+11.45%` |
| **Scope V1 — `complexity`** | Active Default | `609` | `131` | `98.03%` | **`64.12%`** | `98.03%` | **`62.52%`** | `+33.91%` |
| **Scope V1 — `task_intent`** | Active Default | `609` | `131` | `99.84%` | **`80.15%`** | `99.84%` | **`80.28%`** | `+19.68%` |
| **Complexity Model (`v2.0.0`)** | *Unused Legacy Artifact* | `160` | `40` | `100.00%` | `90.00%` | `100.00%` | `89.97%` | `+10.00%` |

*(Application Risk Hamming Accuracy: `99.72%` train vs. `96.56%` test, Hamming Loss `0.0344`. Accuracy Gap = Train − Test.)*

---

## 2. Prompt Injection Detector (`v2.1.0`, TF-IDF + LogisticRegression)

- **Artifact:** `models/prompt_security/model.pkl` (features: `lowercase=True, stop_words='english', ngram_range=(1,2), max_features=12000, sublinear_tf=True`)
- **Dataset:** `data/clean/mpdd_clean.csv` (`31,292` base train + `880` training-only augmentations = `32,172` train; `7,824` test; threshold `0.50`)
- **Test Metrics (`N=7,824`):**
  - Accuracy: `0.9379` | Precision: `0.9594` | Recall: `0.8878` | F1: `0.9222` | Macro F1: `0.9352` | ROC-AUC: `0.9783` | FPR: `0.0266`
- **Confusion Matrix:** `TN = 4,458`, `FP = 122`, `FN = 364`, `TP = 2,880`
- **Caveat:** Exact-string duplicate check = `0`, but `4` normalized whitespace/case duplicate clusters cross the split, and training regex `is_so_code` flips jailbreak row `10632` to benign in memory.

---

## 3. Application Risk Model (`v1`, OneVsRest TF-IDF + Balanced LogReg)

- **Artifact:** `models/application_security/model.pkl` (`5,000` max features, `liblinear`, `class_weight='balanced'`)
- **Dataset:** `data/raw/security_risk_dataset.csv` (`236` train / `60` test, `92` test positive label instances)
- **Overall Test Metrics:** Exact Match Acc `0.7333` | Hamming Loss `0.0344` | Micro P/R/F1 `0.8280 / 0.8370 / 0.8324` | Macro P/R/F1 `0.7783 / 0.7993 / 0.7793` | Weighted F1 `0.8383`

### Per-Label Test Metrics (`N=60`)

| Risk Label | Precision | Recall | F1 | Support | Dataset Pos (`N=296`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `sqli` | `1.0000` | `0.8182` | `0.9000` | `11` | `32` (`10.81%`) |
| `xss` | `1.0000` | `0.8182` | `0.9000` | `11` | `34` (`11.49%`) |
| `ssrf` | `1.0000` | `1.0000` | `1.0000` | `5` | `16` (`5.41%`) |
| `idor` | `0.7143` | `0.7143` | `0.7143` | `7` | `28` (`9.46%`) |
| `auth_weakness` | `0.7143` | `1.0000` | `0.8333` | `5` | `32` (`10.81%`) |
| `authz_weakness` | `0.7143` | `0.7143` | `0.7143` | `7` | `33` (`11.15%`) |
| `file_upload` | `1.0000` | `0.8750` | `0.9333` | `8` | `30` (`10.14%`) |
| **`path_traversal`** | **`0.0000`** | **`0.0000`** | **`0.0000`** | **`0`** | **`0` (`0.00%` — Unlearnable)** |
| `command_injection` | `0.8571` | `1.0000` | `0.9231` | `6` | `26` (`8.78%`) |
| `csrf` | `0.8000` | `0.6667` | `0.7273` | `6` | `27` (`9.12%`) |
| `sensitive_data` | `1.0000` | `0.7500` | `0.8571` | `8` | `35` (`11.82%`) |
| `prompt_injection` | `0.6250` | `0.8333` | `0.7143` | `6` | `25` (`8.45%`) |
| `data_poisoning` | `1.0000` | `1.0000` | `1.0000` | `4` | `26` (`8.78%`) |
| `model_extraction` | `0.7500` | `1.0000` | `0.8571` | `3` | `26` (`8.78%`) |
| `ai_tool_risk` | `0.5000` | `0.8000` | `0.6154` | `5` | `27` (`9.12%`) |

*(Runtime mitigation: `analyzers/prompt_analyzer.py` supplements ML outputs with confirmed-vulnerability regex injection for `path_traversal`, controls/negation extraction, and multi-segment scanning.)*

---

## 4. Task Classifier (`v1`, Production Default)

- **Artifact:** `models/task_classification/model.pkl` (TF-IDF `(1,2)`, `max_features=6000`, `liblinear C=1.5`, balanced weights)
- **Dataset:** Inline `TASK_DATASET` (`240` total: `192` train / `48` frozen test, `8` per class)
- **Test Metrics (`N=48`):** Accuracy `0.7708` | Macro/Weighted P `0.7887` | Macro/Weighted R `0.7708` | Macro/Weighted F1 `0.7637`

| Class | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `code_generation` | `0.8571` | `0.7500` | `0.8000` | `8` |
| `creative_and_writing` | `0.6667` | `1.0000` | `0.8000` | `8` |
| `data_analysis` | `0.8333` | `0.6250` | `0.7143` | `8` |
| `general_instruction` | `0.8000` | `0.5000` | `0.6154` | `8` |
| `reasoning_and_math` | `0.8750` | `0.8750` | `0.8750` | `8` |
| `security_analysis` | `0.7000` | `0.8750` | `0.7778` | `8` |

---

## 5. Complexity Scoring Model (`v2.0.0`, Unused Legacy)

- **Artifact:** `models/complexity/model.pkl` + `metadata.json` (`TfidfVectorizer(1,2) + Balanced LogReg(C=3.0)`)
- **Dataset:** Inline `COMPLEXITY_DATASET` (`160` train / `40` test, `10` per tier)
- **Test Metrics (`N=40`):** Accuracy `0.9000` | Macro Precision `0.9040` | Macro/Weighted F1 `0.8997` (`simple: 0.9474`, `moderate: 0.8571`, `complex: 0.8421`, `extreme: 0.9524`). Never loaded in runtime analysis or ranking.

---

## 6. Implementation Scope Predictor (`v1`, Production Default Detail)

Detailed per-target metrics on frozen `data/splits/val.csv` (`129`) and `test.csv` (`131`) (`14,628` Word+Char TF-IDF features, `liblinear` LogReg):

- **`primary_scope` (Test Acc `85.50%`, Macro F1 `0.3283`, W-F1 `0.8168`):** `backend` F1 `0.9263` (`88/89`), `frontend` F1 `0.8214` (`23/28`), `full_stack` F1 `0.2222` (`1/7`), while `unclear` (`0/4`), `security_only` (`0/2`), and `design_only` (`0/1`) collapse due to extreme training scarcity.
- **`complexity` (Test Acc `64.12%`, Macro F1 `0.5338`):** `medium` F1 `0.7186` (`79`), `high` F1 `0.5970` (`33`), `low` F1 `0.2857` (`19`; 15 predicted as `medium`).
- **`design_emphasis` (Test Acc `88.55%`, Macro F1 `0.6987`):** `low` F1 `0.9533` (`103`), `medium` F1 `0.6429` (`15`), `high` F1 `0.5000` (`13`).
- **`task_intent` (Test Acc `80.15%`, Macro F1 `0.6436`):** `create` `0.8971` (`67`), `debug` `0.8727` (`27`), `optimize` `0.7742` (`17`), `explain` `0.4516` (`17`), `modify` `0.2222` (`3`), `audit` unrepresented (`0` test support).
- *Full `v1` vs `v2` side-by-side binary flag and threshold comparisons appear in [Experimental Benchmarks](./EXPERIMENTAL_BENCHMARKS.md).*
