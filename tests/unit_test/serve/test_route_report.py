"""Real health endpoints expose inventory fingerprints, not request or URL data."""

from hashlib import sha256

import pytest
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
                    "decision": (
                        digest("internal:18205") if url.startswith("https") else None
                    )
                }


def test_bad_gateway_stage_does_not_break_probes_or_other_routes():
    # A non-UTF-8 byte in an environment variable becomes a surrogate on Unix.
    stages = {
        "body": "ws://node\udcff:8080/ws",
        "expression": "ws://node:8080/ws#frag",
        "classifier": "ws://user@node:8080/ws",
        "reply": "ws://node:8080/ws%23frag",
        "brain": "wss://[::1]/brain",
    }
    config = InferenceGatewayConfig(
        stages={name: UpstreamStage(url) for name, url in stages.items()}
    )
    app = create_inference_gateway_app(config)
    with TestClient(app, raise_server_exceptions=False) as client:
        for path in ("/ready", "/health"):
            response = client.get(path)
            assert response.status_code == 200
            assert response.json()["routes"]["targets"] == {
                "body": None,
                "expression": None,
                "classifier": None,
                "reply": digest("node:8080"),
                "brain": digest("::1:443"),
            }
        assert client.get("/live").status_code == 200


@pytest.mark.parametrize(
    "url",
    [
        "http://node\udcff:8080/v1",
        "http://node:8080/v1\n",
        "ws://node:8080/v1",
        "https://node:65536/v1",
    ],
    ids=["surrogate", "newline", "non-http", "invalid-port"],
)
def test_router_health_survives_invalid_http_targets(url):
    app = create_task_classification_app(object(), token="test", decision_url=url)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/health", headers={"Authorization": "Bearer test"})
        assert response.status_code == 200
        assert response.json()["routes"]["targets"] == {"decision": None}


@pytest.mark.parametrize("size", [4096, 4097])
def test_long_queries_do_not_change_the_endpoint_or_leak_into_health(size):
    url = "http://node:8080/v1?private=".ljust(size, "x")
    app = create_task_classification_app(object(), token="test", decision_url=url)
    with TestClient(app) as client:
        response = client.get("/health", headers={"Authorization": "Bearer test"})
        assert response.status_code == 200
        assert response.json()["routes"]["targets"] == {"decision": digest("node:8080")}
        assert "private" not in response.text
