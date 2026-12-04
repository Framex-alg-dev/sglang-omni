from __future__ import annotations

import pytest

from sglang_omni.serve.launcher import _run_server


@pytest.mark.asyncio
async def test_classifier_role_requires_token_before_pipeline_start(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "task-classification")
    monkeypatch.delenv("SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN", raising=False)
    monkeypatch.setenv("SGLANG_OMNI_MODEL_VERSION", "sha256:123")

    with pytest.raises(ValueError, match="TASK_CLASSIFICATION_TOKEN"):
        await _run_server(object())


@pytest.mark.asyncio
async def test_unknown_service_role_fails_before_pipeline_start(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "unknown")

    with pytest.raises(ValueError, match="SERVICE_ROLE"):
        await _run_server(object())


@pytest.mark.asyncio
async def test_timeline_role_requires_token_before_pipeline_start(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "timeline-detection")
    monkeypatch.delenv("SGLANG_OMNI_TIMELINE_DETECTION_TOKEN", raising=False)
    monkeypatch.setenv("SGLANG_OMNI_MODEL_VERSION", "sha256:123")

    with pytest.raises(ValueError, match="TIMELINE_DETECTION_TOKEN"):
        await _run_server(object())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setting", "value", "error"),
    [
        ("MODEL_PROTOCOL", "direct-partial30", "must be direct-1115-v1"),
        ("INFERENCE_INTERVAL_MS", "3000", r"cadence must be one of \[500\] ms"),
        ("WINDOW_MS", "1000", "10000 ms history window"),
        ("MAX_WINDOW_BYTES", "0", "MAX_WINDOW_BYTES must be positive"),
    ],
)
async def test_timeline_role_rejects_invalid_settings_before_pipeline_start(
    monkeypatch, setting, value, error
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "timeline-detection")
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_DETECTION_TOKEN", "synthetic")
    monkeypatch.setenv("SGLANG_OMNI_MODEL_VERSION", "sha256:123")
    for key in ("MODEL_PROTOCOL", "INFERENCE_INTERVAL_MS", "WINDOW_MS", "MAX_WINDOW_BYTES"):
        monkeypatch.delenv(f"SGLANG_OMNI_TIMELINE_{key}", raising=False)
    monkeypatch.setenv(f"SGLANG_OMNI_TIMELINE_{setting}", value)

    # The deliberately missing manifest would fail if validation reached it.
    monkeypatch.delenv("SGLANG_OMNI_MODEL_MANIFEST", raising=False)
    with pytest.raises(ValueError, match=error):
        await _run_server(object())


@pytest.mark.asyncio
async def test_decision_services_require_classifier_and_brain_tokens(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "decision-services")
    monkeypatch.setenv("SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN", "classifier")
    monkeypatch.delenv("SGLANG_OMNI_TASK_BRAIN_TOKEN", raising=False)
    monkeypatch.setenv("SGLANG_OMNI_MODEL_VERSION", "prompted-v1")

    with pytest.raises(ValueError, match="TASK_BRAIN_TOKEN"):
        await _run_server(object())


@pytest.mark.asyncio
async def test_decision_services_require_model_version(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "decision-services")
    monkeypatch.setenv("SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN", "classifier")
    monkeypatch.setenv("SGLANG_OMNI_TASK_BRAIN_TOKEN", "brain")
    monkeypatch.delenv("SGLANG_OMNI_MODEL_VERSION", raising=False)

    with pytest.raises(ValueError, match="MODEL_VERSION"):
        await _run_server(object())
