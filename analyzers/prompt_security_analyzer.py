"""
Prompt Security Analyzer Module for PromptShield AI.
Provides real-time inference for binary malicious prompt classification using
the Prompt Security Model artifact (TF-IDF + Logistic Regression).
"""

from pathlib import Path
from typing import Any, Dict, Optional
import joblib

from analyzers.model_registry import resolve_registered_artifact_path


_MODEL_ARTIFACT: Optional[Dict[str, Any]] = None
_MODEL_CACHE: Dict[str, Dict[str, Any]] = {}

SUPPORTED_PROMPT_SECURITY_VERSIONS = ("v1", "v2")
_PROMPT_SECURITY_REGISTRY_IDS = {
    "v1": "prompt-security-v1",
    "v2": "prompt-security-v2",
}


def _normalize_security_version(version: Optional[str]) -> str:
    norm = (version or "v1").strip().lower()
    if norm not in SUPPORTED_PROMPT_SECURITY_VERSIONS:
        raise ValueError(
            f"Unsupported prompt security model version '{version}'. "
            f"Supported versions: {', '.join(SUPPORTED_PROMPT_SECURITY_VERSIONS)}"
        )
    return norm


def get_model_path(version: Optional[str] = None) -> Path:
    """
    Returns the authoritative path from models/registry.json for the requested Prompt Security Model.
    Defaults to production baseline 'v1'.
    """
    norm = _normalize_security_version(version)
    return resolve_registered_artifact_path(
        _PROMPT_SECURITY_REGISTRY_IDS[norm],
        use_legacy_alias_if_missing=(norm == "v1"),
    )


def load_security_model(version: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads and caches the requested Prompt Security Model artifact without silent fallback.
    Raises FileNotFoundError or ValueError if the requested artifact is missing or invalid.
    """
    global _MODEL_ARTIFACT
    norm = _normalize_security_version(version)
    if norm == "v1":
        if _MODEL_ARTIFACT is not None:
            return _MODEL_ARTIFACT
        model_path = get_model_path(version=norm)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Prompt Security Model artifact not found at: {model_path}. "
                "Train the model using '.venv/bin/python training/train_prompt_security_model.py'."
            )
        artifact = joblib.load(model_path)
        if not isinstance(artifact, dict) or (
            artifact.get("pipeline") is None
            and (artifact.get("vectorizer") is None or artifact.get("classifier") is None)
        ):
            raise ValueError(
                f"Prompt Security Model ({norm}) artifact at {model_path} has an invalid structure."
            )
        _MODEL_ARTIFACT = artifact
        return _MODEL_ARTIFACT

    if norm in _MODEL_CACHE:
        return _MODEL_CACHE[norm]

    model_path = get_model_path(version=norm)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Prompt Security Model ({norm}) artifact not found at: {model_path}."
        )
    artifact = joblib.load(model_path)
    if not isinstance(artifact, dict) or (
        artifact.get("pipeline") is None
        and (artifact.get("vectorizer") is None or artifact.get("classifier") is None)
    ):
        raise ValueError(
            f"Prompt Security Model ({norm}) artifact at {model_path} has an invalid structure."
        )
    _MODEL_CACHE[norm] = artifact
    return artifact


def analyze_prompt_security(prompt: str, version: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyzes whether an input prompt is benign or malicious using the selected Prompt Security Model.

    Returns:
        dict:
            - status (str): 'success', 'model_unavailable', or 'error'
            - model_version (str): Requested/loaded model version ('v1' or 'v2')
            - decision_threshold (float or None): Applied classification threshold
            - is_malicious (bool or None): True if malicious probability >= decision_threshold
            - malicious_probability (float or None): Raw model probability for malicious class
            - benign_probability (float or None): Raw model probability for benign class
            - error (str, optional): Explanatory message when unavailable or failed
            - disclaimer (str): Scientific context on model predictions
    """
    disclaimer = (
        "Statistical classification based on MPDD training distribution. "
        "Predictions indicate prompt pattern similarity, not conclusive proof of malicious intent."
    )
    norm = _normalize_security_version(version)

    if not isinstance(prompt, str) or not prompt.strip():
        return {
            "status": "error",
            "model_version": norm,
            "decision_threshold": None,
            "is_malicious": None,
            "malicious_probability": None,
            "benign_probability": None,
            "error": "Prompt cannot be empty or contain only whitespace.",
            "disclaimer": disclaimer
        }

    try:
        artifact = load_security_model(version=norm)
        pipeline = artifact.get("pipeline")

        if pipeline is not None:
            proba = pipeline.predict_proba([prompt])[0]
        else:
            vectorizer = artifact["vectorizer"]
            classifier = artifact["classifier"]
            features = vectorizer.transform([prompt])
            proba = classifier.predict_proba(features)[0]

        benign_proba = float(proba[0])
        malicious_proba = float(proba[1])

        threshold = float(artifact.get("decision_threshold", 0.5))
        return {
            "status": "success",
            "model_version": norm,
            "selected_variant": artifact.get("selected_variant"),
            "decision_threshold": round(threshold, 4),
            "is_malicious": bool(malicious_proba >= threshold),
            "malicious_probability": round(malicious_proba, 4),
            "benign_probability": round(benign_proba, 4),
            "disclaimer": disclaimer
        }
    except FileNotFoundError as e:
        return {
            "status": "model_unavailable",
            "model_version": norm,
            "decision_threshold": None,
            "is_malicious": None,
            "malicious_probability": None,
            "benign_probability": None,
            "error": str(e),
            "disclaimer": disclaimer
        }
    except Exception as e:
        return {
            "status": "error",
            "model_version": norm,
            "decision_threshold": None,
            "is_malicious": None,
            "malicious_probability": None,
            "benign_probability": None,
            "error": f"Prompt security inference error: {str(e)}",
            "disclaimer": disclaimer
        }
