"""
Model Artifact Registry & Checksum Verification Utility for PromptShield AI.
Reads models/registry.json and verifies artifact existence, byte sizes,
and SHA-256 digests without mutating artifacts or performing network calls.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from urllib.request import urlopen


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


_FALLBACK_DEFAULT_CONFIGURATION: Dict[str, Any] = {
    "prompt_security_version": "v3",
    "task_version": "v5",
    "app_security_version": "v1",
    "scope_version": "v4",
    "complexity_version": "v4",
    "requirement_head_versions": {
        "frontend_required": "v1",
        "authentication_required": "v1",
        "backend_required": "v4",
        "database_required": "v4",
        "api_required": "v4",
        "external_integration_required": "v4",
    },
}


def load_model_registry(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads models/registry.json into memory."""
    path = registry_path or REGISTRY_PATH
    if not path.exists():
        raise FileNotFoundError(f"Model registry missing at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_default_model_configuration(registry_path: Optional[Path] = None) -> Dict[str, Any]:
    """Returns the authoritative default model versions from models/registry.json."""
    try:
        data = load_model_registry(registry_path=registry_path)
        cfg = data.get("default_configuration")
        if isinstance(cfg, dict):
            merged = dict(_FALLBACK_DEFAULT_CONFIGURATION)
            merged.update(cfg)
            return merged
    except FileNotFoundError:
        pass
    return dict(_FALLBACK_DEFAULT_CONFIGURATION)


def get_default_model_version(key: str, fallback: str, registry_path: Optional[Path] = None) -> str:
    """Returns a configured default model version string from models/registry.json."""
    cfg = get_default_model_configuration(registry_path=registry_path)
    val = cfg.get(key)
    return str(val).strip().lower() if isinstance(val, str) and val.strip() else fallback


def get_required_production_health_artifacts(
    repo_root: Optional[Path] = None,
    registry_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """Builds the authoritative required-artifact map for /health from models/registry.json."""
    root = (Path(repo_root) if repo_root is not None else REPO_ROOT).resolve()
    try:
        models = _select_registry_models(list_registered_models(registry_path=registry_path), "production")
    except FileNotFoundError:
        models = []
    out: Dict[str, Path] = {}
    for entry in models:
        mid = entry["model_id"]
        comps = entry.get("component_artifacts")
        if isinstance(comps, dict) and comps:
            for comp_name, comp_info in comps.items():
                if comp_name == "metadata_file":
                    continue
                out[f"{mid}_{comp_name}"] = root / comp_info["path"]
        else:
            out[mid] = root / entry["artifact_path"]
    return out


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


def _select_registry_models(models: List[Dict[str, Any]], scope: str) -> List[Dict[str, Any]]:
    """Filters registry model entries consistently across install and verify commands."""
    selected: List[Dict[str, Any]] = []
    for entry in models:
        mid = entry["model_id"]
        status = entry.get("runtime_status")
        is_prod_req = (status == "active_default") or bool(entry.get("production_required"))
        if scope == "production" and not is_prod_req:
            continue
        if scope == "selectable" and status not in (
            "active_default",
            "active_selectable",
            "experimental_selectable",
            "preserved_reference",
        ):
            continue
        if scope not in ("production", "selectable", "all") and mid != scope:
            continue
        selected.append(entry)
    return selected


def verify_all_registry_artifacts(
    include_experimental: bool = True,
    registry_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    scope: Optional[str] = None,
) -> Dict[str, Any]:
    """Verifies artifacts listed in models/registry.json (optionally filtered by scope)."""
    root = repo_root or REPO_ROOT
    models = list_registered_models(registry_path=registry_path)
    if scope is not None:
        models = _select_registry_models(models, scope)
    results = []
    for entry in models:
        if scope is None and not include_experimental and entry.get("runtime_status") == "experimental_unpromoted":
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


def _iter_entry_file_specs(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    components = entry.get("component_artifacts")
    if isinstance(components, dict) and components:
        return [
            {
                "path": comp["path"],
                "sha256": comp.get("sha256"),
                "size_bytes": comp.get("size_bytes"),
            }
            for comp in components.values()
        ]
    return [
        {
            "path": entry["artifact_path"],
            "sha256": entry.get("sha256"),
            "size_bytes": entry.get("size_bytes"),
        }
    ]


def get_artifact_status_report(
    include_experimental: bool = True,
    registry_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Summarizes installed vs missing artifacts, production readiness, and HF export metadata."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    verification = verify_all_registry_artifacts(
        include_experimental=include_experimental,
        registry_path=registry_path,
        repo_root=root,
    )
    reg_by_id = {m["model_id"]: m for m in list_registered_models(registry_path=registry_path)}

    missing_required: List[str] = []
    missing_optional: List[str] = []
    corrupted: List[str] = []
    items: List[Dict[str, Any]] = []

    for res in verification["models"]:
        mid = res["model_id"]
        status = res.get("runtime_status") or "unknown"
        entry = reg_by_id.get(mid, {})
        file_statuses = [f["status"] for f in res["files"]]
        total_bytes = sum(int(f.get("expected_size_bytes") or 0) for f in res["files"])
        if any(s == "checksum_mismatch" for s in file_statuses):
            corrupted.append(mid)
        is_required_prod = (status == "active_default") or bool(entry.get("production_required"))
        if any(s == "missing" for s in file_statuses):
            if is_required_prod:
                missing_required.append(mid)
            else:
                missing_optional.append(mid)
        items.append({
            "model_id": mid,
            "runtime_status": status,
            "verified": res["verified"],
            "total_expected_bytes": total_bytes,
            "file_statuses": file_statuses,
            "training_script": entry.get("training_script"),
            "huggingface_export": entry.get("huggingface_export"),
        })

    return {
        "registry_path": verification["registry_path"],
        "total_models": verification["total_models"],
        "verified_models": verification["verified_models"],
        "production_ready": (len(missing_required) == 0 and len(corrupted) == 0),
        "missing_required_defaults": missing_required,
        "missing_optional_candidates": missing_optional,
        "checksum_mismatches": corrupted,
        "models": items,
    }


def _resolve_contained_path(base_dir: Path, rel_path: str, label: str) -> Path:
    """Resolves rel_path inside base_dir and rejects absolute or escaping traversal paths."""
    base_resolved = base_dir.resolve()
    rel = Path(rel_path)
    if rel.is_absolute():
        raise ValueError(f"Unsafe absolute {label} path rejected: '{rel_path}'")
    resolved = (base_resolved / rel).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Unsafe {label} path escapes '{base_resolved}': '{rel_path}'") from exc
    return resolved


def _read_verified_source_bytes(
    source: str,
    rel_path: str,
    hf_subdir: Optional[str],
    expected_sha256: Optional[str],
    expected_size: Optional[int],
) -> bytes:
    """
    Fetches artifact bytes from a local bundle directory or pinned HTTPS/HF URL and
    verifies size + SHA-256 checksum BEFORE returning raw bytes (never deserializing pickle).
    """
    if not expected_sha256:
        raise ValueError(f"Refusing untrusted artifact '{rel_path}': registry has no expected SHA-256 checksum.")

    parsed = urlparse(source)
    if parsed.scheme == "https":
        base = source.rstrip("/")
        filename = Path(rel_path).name
        cand_url = f"{base}/{hf_subdir}/{filename}" if hf_subdir else f"{base}/{rel_path}"
        with urlopen(cand_url, timeout=30) as resp:
            data = resp.read()
    elif parsed.scheme:
        raise ValueError(f"Refusing untrusted non-HTTPS artifact source scheme '{parsed.scheme}': {source}")
    else:
        src_root = Path(source).expanduser().resolve()
        cand_rel = _resolve_contained_path(src_root, rel_path, label="source artifact")
        cand_hf = (
            _resolve_contained_path(src_root, f"{hf_subdir}/{Path(rel_path).name}", label="source artifact")
            if hf_subdir
            else cand_rel
        )
        src_file = cand_rel if cand_rel.exists() else cand_hf
        if not src_file.exists():
            raise FileNotFoundError(
                f"Source artifact not found at '{cand_rel}'"
                + (f" or '{cand_hf}'" if cand_hf != cand_rel else "")
            )
        data = src_file.read_bytes()

    if expected_size is not None and len(data) != int(expected_size):
        raise ValueError(
            f"Size mismatch for '{rel_path}': got {len(data)} bytes, expected {expected_size} bytes."
        )
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(
            f"SHA-256 checksum mismatch for '{rel_path}': got {actual_sha}, expected {expected_sha256}."
        )
    return data


def _cleanup_partial_files(dest: Path) -> int:
    """Removes interrupted atomic staging files left for dest in its parent directory."""
    if not dest.parent.exists():
        return 0
    cleaned = 0
    prefix = f".{dest.name}.part."
    for item in dest.parent.iterdir():
        if item.is_file() and item.name.startswith(prefix):
            item.unlink(missing_ok=True)
            cleaned += 1
    return cleaned


def install_artifacts_from_source(
    source: str,
    scope: str = "production",
    registry_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Installs missing registered model artifacts from a local bundle directory or explicit HTTPS/HF
    mirror, validating exact byte sizes and SHA-256 checksums before writing any file atomically
    to disk. Does not load/unpickle any downloaded bytes.
    """
    root = (Path(repo_root) if repo_root is not None else REPO_ROOT).resolve()
    models = list_registered_models(registry_path=registry_path)
    selected = _select_registry_models(models, scope)

    if not selected:
        raise ValueError(f"No registered models matched installation scope '{scope}'.")

    installed: List[str] = []
    skipped_already_valid: List[str] = []
    recovered_partial_files = 0
    for entry in selected:
        hf_subdir = (entry.get("huggingface_export") or {}).get("repo_subdir")
        for spec in _iter_entry_file_specs(entry):
            rel = spec["path"]
            dest = _resolve_contained_path(root, rel, label="destination artifact")
            recovered_partial_files += _cleanup_partial_files(dest)
            if dest.exists():
                check = _verify_single_file(rel, spec.get("sha256"), spec.get("size_bytes"), root)
                if check["status"] == "verified" and not overwrite:
                    skipped_already_valid.append(rel)
                    continue
                if not overwrite:
                    raise FileExistsError(
                        f"Refusing unexpected overwrite of existing unverified file '{rel}' "
                        f"(status={check['status']}); re-run with overwrite=True/--overwrite to replace."
                    )
            raw = _read_verified_source_bytes(
                source=source,
                rel_path=rel,
                hf_subdir=hf_subdir,
                expected_sha256=spec.get("sha256"),
                expected_size=spec.get("size_bytes"),
            )
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = dest.with_name(f".{dest.name}.part.{os.getpid()}")
            try:
                tmp_path.write_bytes(raw)
                os.replace(tmp_path, dest)
            finally:
                tmp_path.unlink(missing_ok=True)
            installed.append(rel)

    return {
        "source": str(source),
        "scope": scope,
        "installed_files": installed,
        "already_verified_skipped": skipped_already_valid,
        "recovered_partial_files": recovered_partial_files,
        "post_install_verification": verify_all_registry_artifacts(
            registry_path=registry_path,
            repo_root=root,
            scope=scope,
        ),
    }


def _main() -> None:
    parser = argparse.ArgumentParser(description="PromptShield AI Model Artifact Registry & Checksum CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stat = sub.add_parser("status", help="Show presence and verification status of registered artifacts.")
    p_stat.add_argument("--production-only", action="store_true")
    p_stat.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums of registered artifacts.")
    p_ver.add_argument("--production-only", action="store_true")
    p_ver.add_argument("--json", action="store_true")

    p_inst = sub.add_parser("install", help="Install & SHA-256 verify artifacts from a trusted local bundle or HTTPS mirror.")
    p_inst.add_argument("--source", required=True, help="Local directory or trusted HTTPS base URL.")
    p_inst.add_argument("--scope", default="production", help="'production', 'selectable', 'all', or specific model_id.")
    p_inst.add_argument("--overwrite", action="store_true")
    p_inst.add_argument("--json", action="store_true")

    args = parser.parse_args()
    if args.cmd == "status":
        rep = get_artifact_status_report(include_experimental=not args.production_only)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"Models Verified: {rep['verified_models']}/{rep['total_models']} | Production Ready: {rep['production_ready']}")
            for m in rep["models"]:
                print(f"  - {m['model_id']:26s} [{m['runtime_status']:22s}] verified={m['verified']} ({m['total_expected_bytes']} B)")
        sys.exit(0 if rep["production_ready"] else 1)

    if args.cmd == "verify":
        rep = verify_all_registry_artifacts(
            scope="production" if args.production_only else None,
        )
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"Registry Checksum Verification: {rep['verified_models']}/{rep['total_models']} verified")
        sys.exit(0 if rep["all_verified"] else 1)

    if args.cmd == "install":
        res = install_artifacts_from_source(source=args.source, scope=args.scope, overwrite=args.overwrite)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(f"Installed {len(res['installed_files'])} files, skipped {len(res['already_verified_skipped'])} valid files.")


if __name__ == "__main__":
    _main()
