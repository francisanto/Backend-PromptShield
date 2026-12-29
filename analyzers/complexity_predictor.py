"""
Complexity Predictor Module for PromptShield AI.
Provides explicit runtime selection across:
- 'scope_head' (default): 3-tier complexity ('low', 'medium', 'high') via Implementation Scope Predictor
- 'v2': standalone 4-tier complexity artifact ('simple', 'moderate', 'complex', 'extreme') at models/complexity/model.pkl
- 'v4': Next 3-tier complexity candidate ('low', 'medium', 'high') at experiments/complexity/v4_next/model.pkl
"""

from pathlib import Path
from typing import Any, Dict, Optional
import joblib

from analyzers.model_registry import get_default_model_version, resolve_registered_artifact_path

SUPPORTED_COMPLEXITY_VERSIONS = ("scope_head", "v2", "v4")
_COMPLEXITY_REGISTRY_IDS = {
    "v2": "complexity-standalone-v2",
    "v4": "complexity-v4",
}

_COMPLEXITY_MODEL_CACHE: Dict[str, Any] = {}


def normalize_complexity_version(version: Optional[str]) -> str:
    default_ver = get_default_model_version("complexity_version", "v4")
    norm = (version if version is not None and str(version).strip() else default_ver).strip().lower()
    if norm not in SUPPORTED_COMPLEXITY_VERSIONS:
        raise ValueError(
            f"Unsupported complexity model version '{version}'. "
            f"Supported versions: {', '.join(SUPPORTED_COMPLEXITY_VERSIONS)}"
        )
    return norm


def get_complexity_model_path(version: str) -> Path:
    norm = normalize_complexity_version(version)
    if norm == "scope_head":
        raise ValueError("Complexity version 'scope_head' uses ImplementationScopePredictor rather than a standalone artifact.")
    return resolve_registered_artifact_path(
        _COMPLEXITY_REGISTRY_IDS[norm],
        use_legacy_alias_if_missing=(norm == "v4"),
    )


def load_complexity_model(version: str) -> Any:
    norm = normalize_complexity_version(version)
    if norm in _COMPLEXITY_MODEL_CACHE:
        return _COMPLEXITY_MODEL_CACHE[norm]
    path = get_complexity_model_path(norm)
    if not path.exists():
        raise FileNotFoundError(
            f"Complexity model ({norm}) artifact not found at: {path}."
        )
    artifact = joblib.load(path)
    _COMPLEXITY_MODEL_CACHE[norm] = artifact
    return artifact


def predict_standalone_complexity(prompt: str, version: str) -> Dict[str, Any]:
    """Runs standalone 'v2' or 'v4' complexity inference without silent fallback."""
    norm = normalize_complexity_version(version)
    if not isinstance(prompt, str) or not prompt.strip():
        return {
            "status": "error",
            "model_version": norm,
            "complexity": "unknown",
            "confidence": 0.0,
            "probabilities": {},
            "taxonomy": "4-tier" if norm == "v2" else "3-tier",
            "error": "Prompt cannot be empty or contain only whitespace.",
        }

    try:
        artifact = load_complexity_model(norm)
        if isinstance(artifact, dict):
            pipeline = artifact.get("pipeline")
            classes = artifact.get("classes")
            variant = artifact.get("selected_variant") or artifact.get("model_name")
        else:
            pipeline = artifact
            classes = list(getattr(artifact, "classes_", []))
            variant = type(artifact).__name__

        if pipeline is None:
            raise ValueError(f"Complexity artifact ({norm}) has no valid pipeline.")

        probas = pipeline.predict_proba([prompt])[0]
        if not classes:
            classes = [str(c) for c in getattr(pipeline, "classes_", [])]
        pred_idx = int(probas.argmax())
        pred_label = str(classes[pred_idx]) if classes else str(pipeline.predict([prompt])[0])
        proba_map = {str(c): round(float(p), 4) for c, p in zip(classes, probas)}
        return {
            "status": "success",
            "model_version": norm,
            "selected_variant": variant,
            "complexity": pred_label,
            "confidence": round(float(probas[pred_idx]), 4),
            "probabilities": proba_map,
            "taxonomy": "4-tier" if norm == "v2" else "3-tier",
            "error": None,
        }
    except FileNotFoundError as e:
        return {
            "status": "model_unavailable",
            "model_version": norm,
            "complexity": "unknown",
            "confidence": 0.0,
            "probabilities": {},
            "taxonomy": "4-tier" if norm == "v2" else "3-tier",
            "error": str(e),
        }
    except Exception as e:
        return {
            "status": "error",
            "model_version": norm,
            "complexity": "unknown",
            "confidence": 0.0,
            "probabilities": {},
            "taxonomy": "4-tier" if norm == "v2" else "3-tier",
            "error": f"Complexity inference error: {str(e)}",
        }

