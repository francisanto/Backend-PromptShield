# Provisional 3-Tier Prompt Complexity Evaluation (`prompt_complexity_independent_benchmark_01.csv`)

> **PROVISIONAL_DIAGNOSTIC_ONLY** — Dataset has review_status=pending_human_review across 240 rows, 147 'for module XXX-NN' watermarks, and 97 rows inside 45 near-duplicate template families. Results are provisional.

## Model Comparison (`N=240` + Deduplicated / Family-Weighted / Contrastive Pairs)
| Candidate | Acc (240) | Macro F1 (240) | Dedup Rep Acc | Family-Wt Acc | Stripped Acc | WM (147) Acc | Non-WM (93) Acc | Pair Acc (50) | Mean / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `scope_v1_head` | 0.5333 | 0.4659 | 0.4734 | 0.4747 | 0.5125 | 0.551 | 0.5054 | 0.14 | 0.916 / 1.211 |
| `scope_v2_head` | 0.4708 | 0.4189 | 0.4202 | 0.4127 | 0.475 | 0.4286 | 0.5376 | 0.12 | 0.917 / 1.219 |
| `scope_v4_head` | 0.5625 | 0.5534 | 0.5266 | 0.5293 | 0.5583 | 0.551 | 0.5806 | 0.38 | 2.309 / 2.601 |
| `standalone_v2_mapped3` | 0.4625 | 0.3812 | 0.3777 | 0.3812 | 0.4625 | 0.4558 | 0.4731 | 0.1 | 0.144 / 0.159 |
| `complexity_v3_m4` | 0.4833 | 0.4136 | 0.4096 | 0.4078 | 0.4792 | 0.483 | 0.4839 | 0.16 | 0.743 / 0.906 |
| `complexity_v4` | 0.5625 | 0.5303 | 0.5 | 0.4973 | 0.5708 | 0.5374 | 0.6022 | 0.44 | 0.746 / 0.913 |