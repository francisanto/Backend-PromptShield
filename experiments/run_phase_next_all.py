#!/usr/bin/env python3
"""
Phase F-H Runner — Executes all 3 selective model improvement experiments
using incoming validated datasets under `data/staging/phase_next/`.
Does not modify production models, Task Classifier, Prompt Injection Detector, or Git state.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.implementation_scope.v4_next.run import run_experiment as run_scope
from experiments.complexity.v4_next.run import run_experiment as run_comp
from experiments.application_security.v8_next.run import run_experiment as run_app


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "implementation_scope_v4_next": run_scope(),
        "complexity_v4_next": run_comp(),
        "application_security_v8_next": run_app(),
    }
    out = REPO_ROOT / "experiments" / "phase_next_comparison_summary.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved Phase Next comparison summary:", out)


if __name__ == "__main__":
    main()

