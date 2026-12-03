"""
Task Classifier Module for Prompt Understanding.
Infers primary domain task categories (code_generation, security_analysis, data_analysis, etc.)
with uncertainty estimation and model fallback.
"""

from pathlib import Path
from analyzers.model_comparison.task_classifier import (
    TaskClassificationResult,
    LocalTaskClassifier,
    get_task_classifier,
    task_classifier,
)


def get_task_classifier_model_path(version: str = "v1") -> Path:
    """Returns path to the requested task classifier model artifact."""
    root = Path(__file__).resolve().parent.parent.parent
    if (version or "v1").strip().lower() == "v4":
        return root / "experiments" / "task_classifier" / "v4_cv_tuned" / "model.pkl"
    canonical = root / "models" / "task_classification" / "model.pkl"
    if canonical.exists():
        return canonical
    return root / "models" / "task_classifier_model.pkl"


__all__ = [
    "TaskClassificationResult",
    "LocalTaskClassifier",
    "get_task_classifier",
    "task_classifier",
    "get_task_classifier_model_path",
]
