"""Real health endpoints expose inventory fingerprints, not request or URL data."""

from hashlib import sha256

from fastapi.testclient import TestClient

from sglang_omni.serve.inference_gateway.app import (
    InferenceGatewayConfig,
    UpstreamStage,
    create_inference_gateway_app,
)
from sglang_omni.serve.task_classification.service import create_task_classification_app


def digest(host_port):
    return sha256(host_port.encode()).hexdigest()


def test_stages_are_reported_independently_and_without_secrets():
    targets = {
        "body": "ws://internal:18249/actions",
        "expression": "ws://internal:18249/expressions",
        "classifier": "wss://EXAMPLE.test/route",
        "reply": "ws://user:secret@internal:19208/private?token=redact",
        "brain": "ws://127.0.0.1:18247/brain",
    }
    config = InferenceGatewayConfig(
        stages={k: UpstreamStage(url, "Bearer secret") for k, url in targets.items()}
    )
    with TestClient(create_inference_gateway_app(config)) as client:
        for path in ("/health", "/ready"):
            response = client.get(path)
            assert response.status_code == 200
            data = response.json()
            assert data["contract"] == "inference-session-v4"
            assert data["routes"] == {
                "schema": "framex.routes.v1",
                "targets": {
                    "body": digest("internal:18249"),
                    "expression": digest("internal:18249"),
                    "classifier": digest("example.test:443"),
                    "reply": digest("internal:19208"),
                    "brain": digest("127.0.0.1:18247"),
                },
            }
            for value in ("secret", "internal", "redact", "private", "127.0.0.1"):
                assert value not in response.text
        assert "routes" not in client.get("/live").json()


def test_only_remote_router_reports_a_decision_dependency():
    for url in (None, "https://internal:18205/v1/chat", "http://bad:port"):
        app = create_task_classification_app(object(), token="test", decision_url=url)
        with TestClient(app) as client:
            assert client.get("/health").status_code == 404
            status = client.get("/health", headers={"Authorization": "Bearer test"})
            assert status.status_code == 200
            assert "internal" not in status.text
            if url is None:
                assert "routes" not in status.json()
            else:
                assert status.json()["routes"]["targets"] == {
                    "decision": digest("internal:18205") if url.startswith("https") else None
                }
