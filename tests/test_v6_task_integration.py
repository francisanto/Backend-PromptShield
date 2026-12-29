"""
Core Integration Tests for Task Classifier V4 Selection & Conflict Resolution.
=============================================================================
Covers:
1. V1 default preservation and explicit V4 version selection.
2. Environment variable and singleton initialization isolation.
3. Corrected near-OOV safeguard (tfidf_nnz >= 2) vs coding fallback prompts.
4. Safe V4 -> V1 fallback when V4 artifacts are unavailable.
5. FastAPI (/analyze, /compare-models, /workflow, /optimize), orchestrator, and CLI wiring.
"""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from analyzers.model_comparison import (
    LocalTaskClassifier,
    comparison_engine,
    get_task_classifier,
    task_classifier,
)
from analyzers.prompt_analyzer import analyze_application_risks, analyze_prompt
from analyzers.workflow_orchestrator import (
    WorkflowOptions,
    execute_unified_workflow,
    run_optimize_operation,
)
from main import app


def test_v1_default_and_v4_selection():
    assert task_classifier.version == "v5"
    c1 = get_task_classifier("v1")
    c4 = get_task_classifier("v4")
    assert c1 is not task_classifier
    assert c1.version == "v1"
    assert c4.version == "v4"

    # Near-OOV text must resolve to unknown under both V1 and V4 (tfidf_nnz < 2)
    oov_v4 = c4.classify_task("The quick brown fox jumps over the lazy dog.")
    assert oov_v4.predicted_category == "unknown"
    assert oov_v4.model_version == "v4"

    # Legitimate password reset prompt (tfidf_nnz >= 2) must map cleanly to backend_development
    pwd_prompt = "Implement a password reset flow using time-limited cryptographically secure tokens sent via email."
    assert c1.classify_task(pwd_prompt).primary_domain == "backend_development"
    res_v4 = c4.classify_task(pwd_prompt)
    assert res_v4.primary_domain == "backend_development"
    assert res_v4.model_version == "v4"

    py_v4 = c4.classify_task("Write a Python function to reverse a linked list.")
    assert py_v4.predicted_category in {"backend_development", "code_generation"}
    assert py_v4.model_version == "v4"
    assert py_v4.ml_predicted_category == "code_generation"


def test_env_var_does_not_override_explicit_version_or_singleton(monkeypatch):
    monkeypatch.setenv("GUARDVANE_TASK_CLASSIFIER_VERSION", "v4")

    # Explicit v1 requests and default singleton must not be silently overwritten by env var
    assert task_classifier.version == "v5"
    assert get_task_classifier("v1").version == "v1"
    assert LocalTaskClassifier(version="v1").version == "v1"

    # Unspecified constructor / factory honors environment configuration
    assert LocalTaskClassifier().version == "v4"
    assert get_task_classifier().version == "v4"

    # Unsupported version rejected explicitly
    with pytest.raises(ValueError, match="Unsupported task classifier version"):
        get_task_classifier("v99")


def test_v4_missing_artifact_falls_back_to_v1():
    missing_v4 = LocalTaskClassifier(model_path=Path("/nonexistent/v4/model.pkl"), version="v4")
    res = missing_v4.classify_task("Write a FastAPI service in Python.")
    assert missing_v4.active_version == "v1"
    assert res.model_version == "v1"


def test_analyzer_and_engine_task_version_propagation():
    prompt = "Build a FastAPI OAuth2 API with PostgreSQL and JWT refresh tokens."

    a_def = analyze_prompt(prompt)
    a_v4 = analyze_prompt(prompt, task_version="v4")
    assert a_def["task_classification"]["model_version"] == "v5"
    assert a_v4["task_classification"]["model_version"] == "v4"
    assert "ml_predicted_category" in a_v4["task_classification"]

    r_v4 = analyze_application_risks(prompt, task_version="v4")
    assert r_v4["task_classifier_version"] == "v4"

    comp_def = comparison_engine.compare_prompt(prompt=prompt)
    comp_v4 = comparison_engine.compare_prompt(prompt=prompt, task_version="v4")
    assert comp_def.task_classification.model_version == "v5"
    assert comp_v4.task_classification.model_version == "v4"


def test_orchestrator_and_api_task_version_endpoints():
    prompt = "Build a FastAPI OAuth2 API with PostgreSQL and JWT refresh tokens."

    wf_v1 = execute_unified_workflow(
        prompt,
        WorkflowOptions(include_ide_comparison=False, include_app_builder_comparison=False),
    )
    wf_v4 = execute_unified_workflow(
        prompt,
        WorkflowOptions(task_version="v4", include_ide_comparison=False, include_app_builder_comparison=False),
    )
    assert wf_v1.task_classification.model_version == "v5"
    assert wf_v4.task_classification.model_version == "v4"
    assert wf_v4.to_dict()["provenance"]["task_classifier_version"] == "v4"

    opt_v4 = run_optimize_operation(prompt=prompt, task_version="v4")
    assert opt_v4["task_classification"]["model_version"] == "v4"

    client = TestClient(app)

    r_analyze = client.post("/analyze", json={"prompt": prompt, "task_version": "v4"})
    assert r_analyze.status_code == 200
    assert r_analyze.json()["task_classification"]["model_version"] == "v4"

    r_cmp = client.post("/compare-models", json={"prompt": prompt, "task_version": "v4"})
    assert r_cmp.status_code == 200
    assert r_cmp.json()["task_classification"]["model_version"] == "v4"

    r_wf_default = client.post(
        "/workflow",
        json={"prompt": prompt, "include_ide_comparison": False, "include_app_builder_comparison": False},
    )
    assert r_wf_default.status_code == 200
    assert r_wf_default.json()["task_classification"]["model_version"] == "v5"

    r_wf_v4 = client.post(
        "/workflow",
        json={
            "prompt": prompt,
            "task_version": "v4",
            "include_ide_comparison": False,
            "include_app_builder_comparison": False,
        },
    )
    assert r_wf_v4.status_code == 200
    body_wf = r_wf_v4.json()
    assert body_wf["task_classification"]["model_version"] == "v4"
    assert body_wf["provenance"]["task_classifier_version"] == "v4"

    r_opt = client.post("/optimize", json={"prompt": prompt, "task_version": "v4"})
    assert r_opt.status_code == 200
    assert r_opt.json()["task_classification"]["model_version"] == "v4"

    # Invalid version returns HTTP 422 validation error
    assert client.post("/workflow", json={"prompt": prompt, "task_version": "v3"}).status_code == 422


def test_cli_task_version_flag_forwarding(capsys):
    import cli

    prompt = "Build a FastAPI OAuth2 API with PostgreSQL."
    with patch("sys.argv", ["cli.py", "--prompt", prompt, "--no-color", "--task-version", "v4"]):
        with pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 0

    out = capsys.readouterr().out
    assert "classifier=v4" in out

