"""Run the CPU-only inference gateway from environment configuration."""

from __future__ import annotations

import os
from ipaddress import ip_address, ip_network

import uvicorn

from .app import InferenceGatewayConfig, UpstreamStage, create_inference_gateway_app
from sglang_omni.serve.history_audio_wire import MAX_REPLY_HISTORY_AUDIO_BYTES
from .speech_synthesis import GatewaySpeechConfig
from sglang_omni.utils.framex_service_logs import (
    LOG_SPEC_VERSION,
    configure_service_logging,
    emit_service_event,
)

_PRIVATE_NETWORKS = tuple(
    ip_network(cidr)
    for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


def _bind_host() -> str:
    host = os.environ.get("SGLANG_OMNI_GATEWAY_HOST", "127.0.0.1").strip()
    if host.lower() == "localhost":
        return "127.0.0.1"
    message = "SGLANG_OMNI_GATEWAY_HOST must be a private or loopback IP address"
    try:
        address = ip_address(host)
    except ValueError as exc:
        raise ValueError(message) from exc
    if not address.is_loopback and not any(
        address in network for network in _PRIVATE_NETWORKS
    ):
        raise ValueError(message)
    return host

def _bearer(name: str, *, fallback: str | None = None) -> str:
    value = os.environ.get(name, "").strip()
    if not value and fallback:
        value = os.environ.get(fallback, "").strip()
    return f"Bearer {value}" if value else ""


def _boolean(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def main() -> None:
    host = _bind_host()
    configure_service_logging("omni-reply-worker")
    emit_service_event(
        "omni-reply-worker",
        "service.starting",
        logger_name=__name__,
        role="inference-gateway",
        log_spec_version=LOG_SPEC_VERSION,
    )
    speech_url = os.environ.get(
        "SGLANG_OMNI_GATEWAY_SPEECH_URL",
        "http://127.0.0.1:50001/v1/tts/stream",
    ).strip()
    config = InferenceGatewayConfig(
        reply_history_audio_bytes=(
            MAX_REPLY_HISTORY_AUDIO_BYTES
            if os.environ.get("SGLANG_OMNI_GATEWAY_REPLY_HISTORY_CACHE_BYTES") != "0"
            else 0
        ),
        prompt_debug_token=os.environ.get("SGLANG_OMNI_PROMPT_DEBUG_TOKEN", ""),
        stages={
            "classifier": UpstreamStage(
                os.environ.get(
                    "SGLANG_OMNI_GATEWAY_CLASSIFIER_URL",
                    "ws://127.0.0.1:18006/classifier/v1/task-classification/realtime",
                ),
                _bearer("SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN"),
            ),
            "brain": UpstreamStage(
                os.environ.get(
                    "SGLANG_OMNI_GATEWAY_BRAIN_URL",
                    "ws://127.0.0.1:18006/brain/v1/chat/completions/realtime",
                ),
                _bearer("SGLANG_OMNI_TASK_BRAIN_TOKEN"),
            ),
            "reply": UpstreamStage(
                os.environ.get(
                    "SGLANG_OMNI_GATEWAY_REPLY_URL",
                    "ws://127.0.0.1:18005/v1/chat/completions/realtime",
                )
            ),
            "body": UpstreamStage(
                os.environ.get(
                    "SGLANG_OMNI_GATEWAY_BODY_URL",
                    "ws://127.0.0.1:18004/v1/action-recall",
                ),
                _bearer(
                    "SGLANG_OMNI_ACTION_DECISION_TOKEN",
                    fallback="SGLANG_OMNI_INTERNAL_MODEL_TOKEN",
                ),
            ),
            "expression": UpstreamStage(
                os.environ.get(
                    "SGLANG_OMNI_GATEWAY_EXPRESSION_URL",
                    "ws://127.0.0.1:18004/v1/action-recall",
                ),
                _bearer(
                    "SGLANG_OMNI_ACTION_DECISION_TOKEN",
                    fallback="SGLANG_OMNI_INTERNAL_MODEL_TOKEN",
                ),
            ),
        },
        request_timeout_seconds=float(
            os.environ.get("SGLANG_OMNI_GATEWAY_REQUEST_TIMEOUT_SECONDS", "60")
        ),
        receive_idle_timeout_seconds=float(
            os.environ.get("SGLANG_OMNI_GATEWAY_IDLE_TIMEOUT_SECONDS", "300")
        ),
        reply_speech=(
            GatewaySpeechConfig(
                endpoint=speech_url,
                timeout_seconds=float(
                    os.environ.get(
                        "SGLANG_OMNI_GATEWAY_SPEECH_TIMEOUT_SECONDS",
                        "60",
                    )
                ),
            )
            if speech_url
            else None
        ),
        adaptive_plain_reply_speech=_boolean(
            "SGLANG_OMNI_GATEWAY_ADAPTIVE_PLAIN_SPEECH",
            True,
        ),
        plain_reply_segment_max_chars=int(
            os.environ.get(
                "SGLANG_OMNI_GATEWAY_PLAIN_SEGMENT_MAX_CHARS",
                "120",
            )
        ),
        plain_reply_segment_max_delay_ms=float(
            os.environ.get(
                "SGLANG_OMNI_GATEWAY_PLAIN_SEGMENT_MAX_DELAY_MS",
                "160",
            )
        ),
    )
    app = create_inference_gateway_app(config)
    emit_service_event(
        "omni-reply-worker",
        "service.ready",
        logger_name=__name__,
        role="inference-gateway",
        log_spec_version=LOG_SPEC_VERSION,
    )
    uvicorn.run(
        app,
        host=host,
        port=int(os.environ.get("SGLANG_OMNI_GATEWAY_PORT", "18003")),
        log_level=os.environ.get("SGLANG_OMNI_GATEWAY_LOG_LEVEL", "info"),
        log_config=None,
    )
    emit_service_event(
        "omni-reply-worker",
        "service.stopped",
        logger_name=__name__,
        role="inference-gateway",
    )


if __name__ == "__main__":
    main()
