# Model Comparison & Multi-Criteria Ranking Engine

Implemented in `analyzers/model_comparison/` (`registry.py`, `engine.py`, `suitability.py`, `ranker.py`, `tokenizer_adapters.py`, `cost_calculator.py`, `feature_extractor.py`).

---

## 1. Multi-Category Registry (`registry.py`)

Audited **2026-12-02** with strict category isolation (`foundation_model`, `ide_assistant`, `app_builder` are never mixed during comparison or ranking). Default pools include **only active / generally available** items.

### Summary Counts

| Category | Total Entries | Default Active / GA | Preview / Unverified | Deprecated | Retired |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`foundation_model`** | `55` | `24` | `1` (`gemini-3.1-pro-preview`) | `7` | `23` |
| **`ide_assistant`** | `4` | `4` | `0` | `0` | `0` |
| **`app_builder`** | `4` | `4` | `0` | `0` | `0` |

### Category A: Active Foundation Models (`24` across `5` Providers)

| Provider | Model ID | Context Window | Input / 1M USD | Output / 1M USD |
| :--- | :--- | :---: | :---: | :---: |
| **OpenAI (`6`)** | `gpt-6.2-astra` | 1,050,000 | \$8.00 | \$40.00 |
| | `gpt-6.2-sol` | 1,050,000 | \$2.00 | \$10.00 |
| | `gpt-6-astra` | 1,050,000 | \$10.00 | \$50.00 |
| | `gpt-6-sol` | 1,050,000 | \$2.00 | \$10.00 |
| | `gpt-6-luna` | 1,050,000 | \$0.10 | \$0.50 |
| | `gpt-4.1` | 1,047,576 | \$2.00 | \$8.00 |
| **Google (`8`)** | `gemini-4-carbon` | 1,048,576 | \$4.00 | \$20.00 |
| | `gemini-4-argon` | 1,048,576 | \$4.00 | \$20.00 |
| | `gemini-4-neon` | 1,048,576 | \$3.00 | \$15.00 |
| | `gemini-4-hydrogen` | 1,048,576 | \$1.50 | \$7.50 |
| | `gemini-3.8-flash` | 1,048,576 | \$0.75 | \$3.75 |
| | `gemini-3.7-flash` | 1,048,576 | \$0.75 | \$3.75 |
| | `gemini-3.6-flash` | 1,048,576 | \$0.75 | \$3.75 |
| | `gemini-3.5-flash-lite` | 1,048,576 | \$0.30 | \$2.50 |
| **Anthropic (`4`)** | `claude-fable-5-2` | 1,000,000 | \$8.00 | \$40.00 |
| | `claude-opus-5-5` | 1,000,000 | \$4.00 | \$20.00 |
| | `claude-sonnet-5-5` | 1,000,000 | \$2.00 | \$10.00 |
| | `claude-haiku-5-5` | 1,000,000 | \$0.10 | \$0.50 |
| **xAI (`4`)** | `grok-4.7` | 500,000 | \$2.00 | \$6.00 |
| | `grok-4.6` | 500,000 | \$2.00 | \$6.00 |
| | `grok-4.3` | 1,000,000 | \$1.25 | \$2.50 |
| | `grok-4.20` | 1,000,000 | \$1.25 | \$2.50 |
| **DeepSeek (`2`)** | `deepseek-v4-pro` | 1,000,000 | \$0.66 | \$1.98 |
| | `deepseek-flash` | 1,000,000 | \$0.15 | \$0.60 |

*Preview (`include_preview=True`):* `gemini-3.1-pro-preview`. *Deprecated/Retired (`include_deprecated=True`):* `30` historical models (`gpt-4o`, `gpt-4o-mini`, `o1`, `claude-3-5-sonnet`, `gemini-1.5-pro`, `gemini-2.0-flash`, `deepseek-chat`, etc.).

### Category B & C: IDEs & AI App Builders

- **IDEs (`ide_assistant`, 4 GA):** `cursor` (Anysphere), `windsurf` (Codeium), `github-copilot` (GitHub / Microsoft), `google-antigravity` (Google). Standalone VS Code extensions (e.g., Cline, Continue) are not separate entries; VS Code support is modeled within capabilities.
- **App Builders (`app_builder`, 4 GA):** `v0-dev` (Vercel), `bolt-new` (StackBlitz), `lovable-dev` (Lovable), `replit-agent` (Replit).

---

## 2. Offline Tokenizers & Cost Calculator

### Per-Model Tokenizer Dispatch (`tokenizer_adapters.py`)

| Provider Pattern | Adapter | Method | Confidence | Provenance Note |
| :--- | :--- | :---: | :---: | :--- |
| `gpt*`, `o1*`, `o3*`, `o4*` | `OpenAITokenizerAdapter` (`tiktoken` `o200k_base` / `cl100k_base`) | `exact` | `1.0` | Exact local BPE count for raw prompt text (falls back cleanly on error with `fallback_used=True`). |
| `gemini*` | `GeminiTokenizerAdapter` (`3.60` code / `4.15` prose chars) | `approximate` | `None` | Offline heuristic; exact counts require remote `models.countTokens`. |
| `claude*` | `ClaudeTokenizerAdapter` (`3.50` code / `3.95` prose chars) | `approximate` | `None` | Offline heuristic; exact counts require `POST /v1/messages/count_tokens`. |
| `grok*` | `GrokTokenizerAdapter` (`3.55` code / `4.05` prose chars) | `approximate` | `None` | Offline heuristic; exact counts require `POST /v1/tokenize-text`. |
| `deepseek*` | `DeepSeekTokenizerAdapter` (`3.20` code / `3.33` prose, `0.60` CJK) | `approximate` | `None` | Offline heuristic; official tokenizer uses HuggingFace `AutoTokenizer`. |
| Other IDs | `UnsupportedTokenizerAdapter` (`chars / 4.0`) | `unsupported` | `None` | Generic fallback (`fallback_used=True`). |

All token results include `BILLING_DISCLAIMER`: raw prompt text counts do not include system instructions, tool declarations, chat wrappers, or internal reasoning tokens billed in production.

### Cost Estimation (`cost_calculator.py`)

- Computes separate `input_cost_usd`, `cached_input_cost_usd`, and `output_cost_usd` (`is_estimate=True` always).
- Supports DeepSeek Peak vs. Off-Peak tiers (`pricing_tier_mode="off_peak"` default in `engine.py`), cached input hit ratio (`0.0` default), and provider long-context threshold multipliers (`>` threshold, or `>=` for xAI).
- If pricing is unknown, cost fields return `None` (`pricing_status="unknown"`) and **never** coerce unknown pricing to `$0.00`.

---

## 3. Suitability Scoring & MCDM Ranking (`suitability.py`, `ranker.py`)

### Non-Fabrication Policy
Every comparison output declares:
- `score_type = "heuristic_recommendation_score"` (`[0.0, 1.0]`)
- `score_basis = "manual_heuristic_tier_assignment"` (for models) or `"manual_rubric_heuristic_evaluation"` (for IDEs/builders)
- `benchmark_status = "unavailable (offline platform does not fabricate third-party benchmark scores)"`

### Foundation Model Suitability (`DEFAULT_SUITABILITY_WEIGHTS`)
Blends `4` sub-scores:
1. `task_alignment` (`0.35`): Matches `LocalTaskClassifier` domain/category predictions plus optional `scope_context` cues (coding/security/reasoning bonus).
2. `code_aptitude` (`0.35`): Reads `HEURISTIC_CAPABILITY_TIERS` (`0.78–0.99`) when coding/engineering signals are active.
3. `complexity_fit` (`0.20`): Combines `PromptFeatureExtractor.complexity_score` (`>=0.40` high, `<=0.25` low) and optional `ImplementationScopePredictor` complexity/subsystem count against model role (`flagship`, `standard`, `lightweight`).
4. `context_headroom` (`0.10`): Checks projected input + output tokens against `context_window_tokens`.

### Foundation Model MCDM Presets (`ranker.py`)

| Preset | `suitability` | `cost` (log10 inverted) | `context` (log10 window) |
| :--- | :---: | :---: | :---: |
| `balanced` | `0.45` | `0.35` | `0.20` |
| `cost_optimized` | `0.20` | `0.70` | `0.10` *(applies 0.5x suitability gate if `< 0.50`)* |
| `quality_optimized` | `0.80` | `0.05` | `0.15` |
| `long_context` | `0.25` | `0.25` | `0.50` |

Both **Weighted Sum Model (`weighted_sum`)** and **TOPSIS (`topsis`, Euclidean distance to ideal/anti-ideal solutions)** execute live across all three categories, with tie-breaking `(score, suitability_score, -total_cost_usd)` for foundation models.

### IDE & App Builder Presets

- **IDEs (`7` rubric criteria):** `balanced`, `agentic_power`, `ecosystem_integration`, `privacy_enterprise` over `multi_file_agent`, `repo_indexing`, `terminal_execution`, `model_flexibility`, `ecosystem_integration`, `privacy_controls`, `plan_affordability`.
- **App Builders (`6` rubric criteria):** `balanced`, `full_stack`, `frontend_ui`, `code_ownership` over `full_stack_backend`, `frontend_ui_quality`, `deployment_hosting`, `code_export_github`, `autonomous_iteration`, `pricing_accessibility`.
- When `custom_weights` is omitted, `rank_products()` dynamically re-weights criteria using both prompt keywords and `scope_context` signals (`primary_scope`, `complexity`, `design_emphasis`, `task_intent`, and active requirement flags).
