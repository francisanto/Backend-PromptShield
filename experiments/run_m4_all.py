#!/usr/bin/env python3
"""
Milestone 4 Master Runner — Executes all isolated M4 experiments and produces
`experiments/m4_comparison_summary.json` comparing every candidate vs production baseline.
Does not modify production models (`models/*`) or frozen datasets.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.prompt_security.v2_m4.run import run_experiment as run_prompt_sec
from experiments.task_classification.v5_m4.run import run_experiment as run_task_cls
from experiments.application_security.v7_m4.run import run_experiment as run_app_sec
from experiments.implementation_scope.v3_m4.run import run_experiment as run_scope
from experiments.complexity.v3_m4.run import run_experiment as run_comp


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "prompt_security_v2_m4": run_prompt_sec(),
        "task_classification_v5_m4": run_task_cls(),
        "application_security_v7_m4": run_app_sec(),
        "implementation_scope_v3_m4": run_scope(),
        "complexity_v3_m4": run_comp(),
    }
    out_path = REPO_ROOT / "experiments" / "m4_comparison_summary.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved M4 comparison summary to:", out_path)


if __name__ == "__main__":
    main()

