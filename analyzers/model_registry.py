"""
Model Artifact Registry & Checksum Verification Utility for PromptShield AI.
Reads models/registry.json and verifies artifact existence, byte sizes,
and SHA-256 digests without mutating artifacts or performing network calls.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "models" / "registry.json"


def compute_sha256(file_path: Path) -> str:
    """Computes lowercase hex SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_model_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads models/registry.json into memory."""
    path = registry_path or REGISTRY_PATH
    if not path.exists():
        raise FileNotFoundError(f"Model registry missing at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def list_registered_models(
    runtime_status: Optional[str] = None,
    registry_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Lists registered model descriptors, optionally filtered by runtime_status."""
    data = load_model_registry(registry_path=registry_path)
    models = data.get("models") or []
    if runtime_status is None:
        return list(models)
    return [m for m in models if m.get("runtime_status") == runtime_status]


def get_model_record(
    model_id: str,
    registry_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Returns a single registered model entry by model_id, or None."""
    for entry in list_registered_models(registry_path=registry_path):
        if entry.get("model_id") == model_id:
            return entry
    return None


def resolve_registered_artifact_path(
    model_id: str,
    repo_root: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    use_legacy_alias_if_missing: bool = False,
) -> Path:
    """Resolves the authoritative repo-relative artifact path from models/registry.json."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    entry = get_model_record(model_id, registry_path=registry_path)
    if entry is None:
        raise KeyError(f"Model ID '{model_id}' is not registered in models/registry.json")
    artifact_rel = entry.get("artifact_path")
    if not artifact_rel:
        raise ValueError(f"Model ID '{model_id}' in models/registry.json has no artifact_path")
    primary = root / artifact_rel
    if use_legacy_alias_if_missing and not primary.exists():
        alias_rel = entry.get("legacy_alias_path")
        if alias_rel:
            alias = root / alias_rel
            if alias.exists():
                return alias
    return primary


def _verify_single_file(
    rel_path: str,
    expected_sha256: Optional[str],
    expected_size: Optional[int],
    repo_root: Path,
) -> Dict[str, Any]:
    fp = repo_root / rel_path
    if not fp.exists():
        return {
            "path": rel_path,
            "exists": False,
            "checksum_valid": False,
            "size_valid": False,
            "status": "missing",
        }
    actual_size = fp.stat().st_size
    actual_sha = compute_sha256(fp)
    size_ok = (expected_size is None) or (actual_size == int(expected_size))
    sha_ok = (expected_sha256 is None) or (actual_sha == expected_sha256)
    return {
        "path": rel_path,
        "exists": True,
        "actual_size_bytes": actual_size,
        "expected_size_bytes": expected_size,
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha256,
        "size_valid": size_ok,
        "checksum_valid": sha_ok,
        "status": "verified" if (size_ok and sha_ok) else "checksum_mismatch",
    }


def verify_model_entry(entry: Dict[str, Any], repo_root: Optional[Path] = None) -> Dict[str, Any]:
    """Verifies primary and component files for a single registry model entry."""
    root = repo_root or REPO_ROOT
    checks: List[Dict[str, Any]] = []

    components = entry.get("component_artifacts")
    if isinstance(components, dict) and components:
        for _, comp in components.items():
            checks.append(
                _verify_single_file(
                    comp["path"],
                    comp.get("sha256"),
                    comp.get("size_bytes"),
                    root,
                )
            )
    else:
        checks.append(
            _verify_single_file(
                entry["artifact_path"],
                entry.get("sha256"),
                entry.get("size_bytes"),
                root,
            )
        )

    all_ok = all(c["status"] == "verified" for c in checks)
    return {
        "model_id": entry["model_id"],
        "runtime_status": entry.get("runtime_status"),
        "verified": all_ok,
        "files": checks,
    }


def verify_all_registry_artifacts(
    include_experimental: bool = True,
    registry_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Verifies all artifacts listed in models/registry.json."""
    root = repo_root or REPO_ROOT
    models = list_registered_models(registry_path=registry_path)
    results = []
    for entry in models:
        if not include_experimental and entry.get("runtime_status") == "experimental_unpromoted":
            continue
        results.append(verify_model_entry(entry, repo_root=root))

    verified_count = sum(1 for r in results if r["verified"])
    return {
        "registry_path": str(registry_path or REGISTRY_PATH),
        "total_models": len(results),
        "verified_models": verified_count,
        "all_verified": (verified_count == len(results)),
        "models": results,
    }
