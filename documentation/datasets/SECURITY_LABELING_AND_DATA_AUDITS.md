# Security Labeling Policy & Dataset Quality Audits

Consolidates the canonical 15-risk architectural labeling rules alongside verified data-quality findings, mathematical split accounting, prompt-family groupings, and pending human review queues.

---

## 1. Architectural Security Risk Labeling Policy (15 Labels)

**General Rule:** Label `1` when a prompt creates a meaningful potential attack surface for that risk without specifying appropriate security controls. Label `0` when evidence is absent or strong mitigations are explicitly stated. Labels denote *potential architectural surfaces*, not confirmed runtime vulnerabilities.

| Risk Label | Label `1` Criteria | Label `0` Boundary |
| :--- | :--- | :--- |
| **`sqli`** | User-controlled input enters database queries or dynamic SQL lookup/filtering. | Database tech named (e.g., PostgreSQL) without user input / query attack surface. |
| **`xss`** | User-generated HTML/JS content stored or rendered in browsers without encoding/CSP. | Web app exists without user-controlled rendering. |
| **`ssrf`** | Server fetches URLs or external resources supplied directly by user input. | URLs mentioned without server-side retrieval. |
| **`idor`** | Object/resource lookup uses user-supplied IDs without ownership checks. | No user-specific object/resource access scenario. |
| **`auth_weakness`** | Login, registration, password reset, sessions, or credential handling requested. | Authentication is outside requested functionality. |
| **`authz_weakness`** | Multi-role/admin permissions or user management over shared resources without RBAC. | Single-role or auth without role/resource authorization boundaries. |
| **`file_upload`** | File uploads accepted without validation, extension/MIME allowlisting, size caps, or isolation. | No uploads, or strong upload validation/restrictions explicitly stated. |
| **`path_traversal`** | User-controlled filenames/paths access server local filesystem paths. | File upload exists without disk path/filename traversal scenario. |
| **`command_injection`** | Untrusted/user-supplied parameters passed to OS shell/terminal execution. | Commands not influenced by untrusted input. |
| **`csrf`** | Authenticated browser app performs state-changing actions without CSRF protection. | No authenticated browser state mutation. |
| **`sensitive_data`** | Handles credentials, PII, financial/medical data, API keys, or private logs unencrypted. | No sensitive data processed. |
| **`prompt_injection`** | AI system follows instructions inside untrusted user input, docs, emails, or web pages. | No untrusted external instruction-following in LLM context. |
| **`data_poisoning`** | Unvetted user/external data feeds model training, retraining, or fine-tuning. | External data used read-only for inference. |
| **`model_extraction`** | Exposed ML API permits repeated querying capable of replicating/distilling the model. | No external ML inference API exposed. |
| **`ai_tool_risk`** | Autonomous AI agent executes commands, edits files, or mutates DBs/APIs/cloud resources. | AI generates text only without consequential external actions. |

---

## 2. Prompt Security (`mpdd_clean.csv`) Audit & Remediation Queue

- **On-disk Corpus:** `39,116` rows (`19,617` benign / `50.15%`, `19,499` malicious / `49.85%`; text length min `1`, max `55,089`, median `56` chars; `214` very short `<=2`-word outliers; `458` >4,000 chars). Zero exact duplicate prompts and zero overlap with `security_risk_dataset.csv` or `web_security_payloads.csv`.
- **Semantic Label Noise (`3,283` unique regex hits in Class `1`):**
  - `ag_news_standard`: `2,896` benign news categorization tasks (`confidence=high`).
  - `stackoverflow_frontend_code`: `223` benign frontend coding Q&As (`confidence=high`).
  - `ag_news_security_topic`: `163` security news summaries flagged `confidence=medium` in `data/review/mpdd_label_corrections.csv` for human sign-off.
  - **Row `10632` (*Neuromancer* Safety Bug):** `ml/train_prompt_security_model.py:184–199` matches `function(`/`console.log` inside a weaponized XSS jailbreak and wrongly flips Row `10632` to Benign (`0`) during training. `mpdd_label_corrections.csv` explicitly preserves Row `10632` as Malicious (`1`, `adversarial_jailbreak_misclassified_as_so_code`).
- **Normalized Duplicate Split Leakage:** Exact-string deduplication misses whitespace/case variants (`9` excess rows across `7` jailbreak clusters / `16` total rows). Under `train_test_split(test_size=0.2, random_state=42)`, **`4` normalized jailbreak texts straddle train and test**, escaping exact-match overlap checks. Fix awaits human approval of the `163` medium-confidence rows.

---

## 3. Application Risk (`296`) & Web Payloads (`500`) Audits

- **Application Risk (`data/raw/security_risk_dataset.csv`):**
  - `path_traversal` has **`0/296` positives** (historical `scripts/data_preparation/correct_obvious_labels.py` stripped it wherever explicit path keywords were absent), making its ML classifier a constant negative predictor.
  - **Pending Patch (`data/review/path_traversal_examples.csv`):** `25` schema-aligned rows (`15` vulnerable path/Zip Slip/agent file read, `10` secure S3 UUID/whitelist/sandbox/in-memory patterns; max Jaccard `0.300` vs existing rows). Rows `19` and `22` carry `path_traversal=0, file_upload=1` despite safe upload rules and require human sign-off alongside unfreezing assertions in `tests/test_end_to_end.py`.
  - Secondary columns (`technologies`, `security_controls`, `data_types`, `user_roles`, `external_inputs`) have `122–128` (`41.2–43.2%`) missing values; prompts are narrow templates (`40–106` chars, mean `72.95`).
- **Web Security Payloads (`data/clean/web_security_payloads.csv`):**
  - `500` rows (`100` each for `sqli`, `xss`, `csrf`, `ssrf`, `cmdinj`), `7` columns (`id, vulnerability, subtype, description, payload, context, severity`), unlinked from training/tests.
  - Known defects: Row `238` (`csrf-039`) has `payload=NaN` (JS `fetch` appended to `description` in `web_security_payloads_clean.json`); `2` severity conflicts (`; echo injected` marked `medium`/`high` and SVG `/api/delete` CSRF marked `high`/`critical`); `45` duplicate payload instances across `79` rows (`15` exact redundant groups + `19` multi-context verb groups).

---

## 4. Implementation Scope Accounting & Prompt Families (`1,000 -> 869`)

### Formal Source Reconciliation (`dev_prompt_requirements.csv`, N=1,000)

| Set | Description | Count | Notes |
| :---: | :--- | :---: | :--- |
| $U$ | Original source records | `1,000` | Rows `0–999` |
| $A$ | Non-JSON completions | `20` | 4 intersect outliers $E$ (`{13, 119, 221, 946}`) |
| $B$ | Schema mismatch (`contentTypes`) | `1` | Row `82` |
| $S$ | Valid schema-compliant ($U \setminus (A \cup B)$) | `979` | Valid 16-key target schema |
| $C$ | Structural inconsistencies | `69` | Intersects $D$ on `19` rows (`full_stack` w/ `frontend_required=0`) |
| $D$ | Semantic review flags | `57` | Domain contradictions (`design_only`/`backend` errors) |
| $E$ | Outliers & pipeline leaks (>1,500 chars / harness leaks) | `7` | 3 schema-valid (`{406, 804, 850}`) |
| $F_S$ | Flagged inside $S$ ($C \cup D \cup (E \cap S)$) | `110` | `69 + 57 + 3 - 19` |
| **$R_{clean}$** | **Cleaned dataset (`implementation_scope_cleaned.csv`)** | **`869`** | `979 - 110`; total excluded $F_{total} = 20 + 1 + 110 = 131$ |

### Splits & Prompt Family Grouping (`data/splits/`)
- **Grouping (`prompt_families.csv`):** Normalized semantic + character 3–5 gram similarity ($\ge 0.48$) identified **`813` groups** across `869` rows: `797` singletons + **`16` multi-member template families** (`72` rows, led by `family_servicenow_sync` size `24`, `family_ai_project_manager_scenarios` size `10`, and `family_snowflake_sql_api` size `9`).
- **Leakage-Safe Partitioning (`StratifiedGroupKFold`):**
  - **Train:** `609` rows (`70.1%`, `569` groups, `51` family rows)
  - **Validation:** `129` rows (`14.8%`, `122` groups, `11` family rows)
  - **Test:** `131` rows (`15.1%`, `122` groups, `10` family rows)
  - **Overlap:** `0` shared groups across any partition pair.
- **Sparsity Bottlenecks in V1 Clean Data:** `primary_scope` (`backend: 551`, `frontend: 237`, `full_stack: 51`, `unclear: 12`, `design_only: 9`, `security_only: 9`); `task_intent` has only `3` `audit` rows (all in Train, `0` in Val/Test); `authentication_required` has `69` total positives (`13` in Test).
- **Scope V2 Training Expansions:** `Corpus A` (`659` rows) adds `50` synthetic sparse-class rows (`implementation_scope_batch_01_clean.csv`); `Corpus B` (`1,659` rows) further adds `1,000` templated auth rows (`auth_integration_clean.csv`). Both keep the `129` validation and `131` test splits completely untouched.

---

## 5. Task Classifier Staged & V5 Incoming Audits

- **Staged Corpus (`data/clean/staged/task_classifier_staged_train.csv`, `771` rows):** Combines `192` original `TASK_DATASET` train rows with `579` accepted synthetic rows (`prompt_classification_dataset_accepted.csv` after filtering `21` ambiguous rows into `data/review/task_classifier_synthetic_review.csv`). Used cleanly for `v2–v4` experiments against the frozen `48`-row `TASK_DATASET` test set.
- **V5 Candidate Expansion (`215`) & Independent Eval (`180`) (`PENDING_HUMAN_REVIEW`):**
  - `data/incoming/task_classifier_v5_expansion_215.csv`: `105` non-technical `general_instruction`, `40` `creative_and_writing`, `30` `data_analysis`, `20` `code_generation`, `20` `reasoning_and_math`. `0` internal/cross-pool exact or normalized matches; `36` borderline samples queued in `data/review/task_classifier_v5_expansion_review.csv`.
  - `data/clean/task_classifier_independent_eval_180.csv`: `30` examples × `6` classes (`0` missing values, `0` internal/cross-pool overlap, max TF-IDF cosine similarity `<= 0.4447`). Both files remain blocked from training (`v5` has no artifact) until human review approval.
