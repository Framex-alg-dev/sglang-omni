from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
from struct import pack
from sys import getsizeof
from threading import Event
from types import SimpleNamespace

import pytest

from fastapi.testclient import TestClient
from sglang_omni.serve.history_audio_wire import HISTORY_HEADER
from sglang_omni.serve.reply_history_audio import ReplyHistoryService
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close
from sglang_omni.utils.framex_service_logs import current_service_log_context

from sglang_omni.serve.inference_gateway import app as gateway_module
from sglang_omni.serve.inference_gateway import __main__ as gateway_main
from sglang_omni.serve.inference_gateway.app import (
    InferenceGatewayConfig,
    UpstreamStage,
    create_inference_gateway_app,
)
from sglang_omni.serve.inference_gateway.speech_synthesis import (
    GatewaySpeechConfig,
)
from sglang_omni.serve.embedded_tts import EmbeddedTTSConfig
from sglang_omni.serve.streaming_request import REPLY_FAILURE_LOGGED_CLOSE_REASON


class _Upstream:
    def __init__(self) -> None:
        self.events: asyncio.Queue[str] = asyncio.Queue()
        self.sent: list[str | bytes] = []
        self.media_header = None
        self.request_payload = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def send(self, value):
        self.sent.append(value)
        if isinstance(value, bytes):
            await self.events.put(
                json.dumps(
                    {
                        **self.media_header,
                        "type": "input.media.ack",
                        "request_id": self.request_id,
                    }
                )
            )
            return
        message = json.loads(value)
        if message["type"] == "request.start":
            self.trace_context = current_service_log_context()
            self.request_payload = message.get("payload")
            self.request_id = message["request_id"]
            await self.events.put(
                json.dumps(
                    {
                        "type": "request.ready",
                        "request_id": self.request_id,
                        "contract_version": 2,
                    }
                )
            )
        elif message["type"] == "input.media":
            self.media_header = message
        elif message["type"] == "request.commit":
            if (
                isinstance(self.request_payload, dict)
                and self.request_payload.get("emit_model_input")
            ):
                await self.events.put(
                    json.dumps(
                        {
                            "type": "response.model_input",
                            "request_id": message["request_id"],
                            "model_input": {
                                "request_id": message["request_id"],
                                "request": {
                                    "messages": [
                                        {"role": "user", "content": "hello"}
                                    ]
                                },
                                "media": [],
                            },
                        }
                    )
                )
            if isinstance(self.request_payload, dict) and self.request_payload.get("stream"):
                await self.events.put(
                    json.dumps(
                        {
                            "type": "response.delta",
                            "request_id": message["request_id"],
                            "response": {
                                "choices": [
                                    {
                                        "delta": {"content": "你好"},
                                        "finish_reason": "stop",
                                    }
                                ]
                            },
                        }
                    )
                )
            await self.events.put(
                json.dumps(
                    {
                        "type": "response.completed",
                        "request_id": message["request_id"],
                        "response": {"ok": True},
                    }
                )
            )

    async def recv(self):
        return await self.events.get()


def _config(**kwargs) -> InferenceGatewayConfig:
    return InferenceGatewayConfig(
        stages={stage: UpstreamStage(f"ws://{stage}") for stage in (
            "classifier", "brain", "reply", "body", "expression"
        )},
        **kwargs,
    )


def test_stage_failures_are_classified_by_recovery_semantics() -> None:
    assert gateway_module._classify_stage_failure(ConnectionError("down")) == (
        "provider_unavailable",
        True,
    )
    assert gateway_module._classify_stage_failure(ValueError("bad event")) == (
        "upstream_protocol_error",
        False,
    )
    assert gateway_module._classify_stage_failure(RuntimeError("bug")) == (
        "stage_execution_failed",
        False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "status", "level"),
    [
        (REPLY_FAILURE_LOGGED_CLOSE_REASON, 502, logging.WARNING),
        ("", 502, logging.ERROR),
        (None, 504, logging.ERROR),
    ],
)
async def test_gateway_keeps_unattributed_dependency_failures_at_error(
    monkeypatch, reason, status, level,
) -> None:
    sent = []
    events = []

    async def send_json(message):
        sent.append(message)

    async def forward(*args):
        if reason is None:
            await asyncio.Event().wait()
        raise ConnectionClosedError(Close(1011, reason), None)

    config = _config(request_timeout_seconds=0.01)
    session = gateway_module._Session(SimpleNamespace(send_json=send_json), config)
    monkeypatch.setattr(session, "_forward_stage", forward)
    monkeypatch.setattr(gateway_module, "emit_service_event", lambda *args, **fields: events.append((args, fields)))
    try:
        await session._run_stage_with_context("operation-1", "reply", {}, (), None)
    finally:
        await session.close()

    assert sent[-1]["type"] == "stage.error"
    dependency, = [fields for (_, name), fields in events if name == "dependency.call"]
    assert dependency["status"] == status
    assert dependency["level"] == level
    assert dependency["component"] == "inference_gateway"
    assert dependency["stage"] == "reply"
    assert dependency["operation_id"] == "operation-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(("agent_requested", "level"), [(True, logging.INFO), (False, logging.WARNING)])
async def test_gateway_classifies_cancel_by_origin(monkeypatch, agent_requested, level):
    sent = []
    events = []
    started = asyncio.Event()

    async def send_json(message):
        sent.append(message)

    async def forward(*args):
        started.set()
        await asyncio.Event().wait()

    session = gateway_module._Session(SimpleNamespace(send_json=send_json), _config())
    monkeypatch.setattr(session, "_forward_stage", forward)
    monkeypatch.setattr(gateway_module, "emit_service_event", lambda *args, **fields: events.append((args, fields)))
    task = asyncio.create_task(session._run_stage_with_context("operation-1", "reply", {}, (), None))
    session.tasks["operation-1"] = task
    await asyncio.wait_for(started.wait(), 2)
    if agent_requested:
        await session._cancel_stage("operation-1")
    else:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await session.close()

    assert sent == [{"type": "stage.cancelled", "request_id": "operation-1"}]
    dependency, = [fields for (_, name), fields in events if name == "dependency.call"]
    assert dependency["status"] == 499
    assert dependency["level"] == level
    assert dependency["cancel_reason"] == ("agent_requested" if agent_requested else "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ("session_close", "agent_cancel", "timeout", "upstream_close"))
async def test_gateway_keeps_success_after_sending_stage_completion(monkeypatch, interruption):
    sent = []
    events = []
    delivered = asyncio.Event()
    completion = {"type": "stage.completed", "request_id": "operation-1", "response": {}}

    async def send_json(message):
        sent.append(message)

    async def forward(*args):
        await session.send(completion)
        delivered.set()
        if interruption == "upstream_close":
            raise ConnectionError("upstream closed during cleanup")
        await asyncio.Event().wait()

    timeout = 0.05 if interruption == "timeout" else 10
    session = gateway_module._Session(
        SimpleNamespace(send_json=send_json), _config(request_timeout_seconds=timeout),
    )
    monkeypatch.setattr(session, "_forward_stage", forward)
    monkeypatch.setattr(
        gateway_module, "emit_service_event",
        lambda *args, **fields: events.append((args, fields)),
    )
    task = asyncio.create_task(
        session._run_stage_with_context("operation-1", "reply", {}, (), None)
    )
    session.tasks["operation-1"] = task
    try:
        await asyncio.wait_for(delivered.wait(), 2)
        if interruption == "session_close":
            await session.close(cancel_reason="session_closed")
        elif interruption == "agent_cancel":
            await session._cancel_stage("operation-1")
        if interruption in {"session_close", "agent_cancel"}:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await task
    finally:
        await session.close()

    assert sent == [completion]
    dependency, = [fields for (_, name), fields in events if name == "dependency.call"]
    assert dependency["status"] == 200
    assert dependency["stage"] == "reply"
    assert dependency["operation_id"] == "operation-1"
    assert "cancel_reason" not in dependency
    assert "error_type" not in dependency


def test_bearer_uses_internal_token_when_action_token_is_unset(monkeypatch) -> None:
    monkeypatch.delenv("SGLANG_OMNI_ACTION_DECISION_TOKEN", raising=False)
    monkeypatch.setenv("SGLANG_OMNI_INTERNAL_MODEL_TOKEN", "internal-token")

    assert gateway_main._bearer(
        "SGLANG_OMNI_ACTION_DECISION_TOKEN",
        fallback="SGLANG_OMNI_INTERNAL_MODEL_TOKEN",
    ) == "Bearer internal-token"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        (None, "127.0.0.1"),
        ("localhost", "127.0.0.1"),
        ("10.199.0.15", "10.199.0.15"),
        ("fd12::1", "fd12::1"),
    ],
)
def test_gateway_main_preserves_logging_and_ignores_old_performance_env(
    monkeypatch, host, expected,
) -> None:
    if host is None:
        monkeypatch.delenv("SGLANG_OMNI_GATEWAY_HOST", raising=False)
    else:
        monkeypatch.setenv("SGLANG_OMNI_GATEWAY_HOST", host)
    observed = {}
    performance_url = "ws://legacy/v1/performance-control/realtime"
    monkeypatch.setenv("SGLANG_OMNI_GATEWAY_PERFORMANCE_URL", performance_url)
    monkeypatch.setenv("SGLANG_OMNI_ACTION_DECISION_TOKEN", "action-token")
    monkeypatch.setenv("SGLANG_OMNI_PERFORMANCE_CONTROL_TOKEN", "legacy-token")
    monkeypatch.setattr(gateway_main, "configure_service_logging", lambda *_args: None)
    monkeypatch.setattr(gateway_main, "emit_service_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        gateway_main.uvicorn,
        "run",
        lambda app, **kwargs: observed.update(app=app, **kwargs),
    )

    gateway_main.main()

    assert observed["log_config"] is None
    assert observed["host"] == expected
    with TestClient(observed["app"]) as client:
        stages = client.get("/ready").json()["stages"]
        assert stages == dict.fromkeys(_config().stages, True)


@pytest.mark.parametrize("host", ["", "0.0.0.0", "::", "8.8.8.8", "example.invalid"])
def test_gateway_rejects_bind_outside_private_networks(monkeypatch, host) -> None:
    monkeypatch.setenv("SGLANG_OMNI_GATEWAY_HOST", host)
    with pytest.raises(ValueError, match="must be a private or loopback IP address"):
        gateway_main.main()


def test_gateway_rejects_disabled_performance_without_interrupting_reply(monkeypatch) -> None:
    def connect(url, **_kwargs):
        assert url == "ws://reply"
        return _Upstream()

    monkeypatch.setattr(gateway_module.websockets, "connect", connect)
    config = _config()
    stages = config.stages
    client = TestClient(create_inference_gateway_app(config))
    assert client.get("/ready").json()["stages"] == dict.fromkeys(stages, True)

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        assert socket.receive_json()["stages"] == dict.fromkeys(stages, True)
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "legacy-1",
                "stage": "performance",
                "payload": {},
            }
        )
        rejected = socket.receive_json()
        assert rejected["type"] == "stage.error"
        assert rejected["request_id"] == "legacy-1"
        assert rejected["code"] == "provider_unavailable"
        assert rejected["retryable"] is False

        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-1",
                "stage": "reply",
                "payload": {"messages": [{"role": "user", "content": "hello"}]},
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        completed = socket.receive_json()
        assert completed["type"] == "stage.completed"
        assert completed["request_id"] == "reply-1"


def test_reply_speech_envelope_accepts_marker_without_newline() -> None:
    extractor = gateway_module._ReplySpeechTextExtractor("reply_envelope_v1")

    assert extractor.feed('{"speech_required":true}<<TE') == ()
    assert extractor.feed('XT>>\n你好') == ("你好",)
    assert extractor.finish() == ()


def test_reply_speech_excludes_trailing_user_turn_metadata() -> None:
    extractor = gateway_module._ReplySpeechTextExtractor(
        "plain_with_user_turn_v1"
    )

    assert extractor.feed("好的，我不说了。\n<<USER_") == ("好的，我不说了。",)
    assert extractor.feed("TURN_TEXT>>\n闭嘴") == ()
    assert extractor.finish() == ()


def test_reply_speech_excludes_xml_user_transcript_metadata() -> None:
    extractor = gateway_module._ReplySpeechTextExtractor(
        "plain_with_user_transcript_v2"
    )

    assert extractor.feed("好的，我不说了。\n<user_trans") == ("好的，我不说了。",)
    assert extractor.feed("cript>\n闭嘴\n</user_transcript>") == ()
    assert extractor.finish() == ()


def test_reply_speech_segmenter_keeps_short_text_whole() -> None:
    segmenter = gateway_module._ReplySpeechSegmenter(max_chars=12)

    assert segmenter.feed("你好，") == ()
    assert segmenter.feed("很高兴认识你") == ()
    assert segmenter.finish() == ("你好，很高兴认识你",)


def test_reply_speech_segmenter_can_flush_pending_text_on_latency_budget() -> None:
    segmenter = gateway_module._ReplySpeechSegmenter(max_chars=120)

    assert segmenter.feed("正在生成一段没有标点的回复") == ()
    assert segmenter.has_pending is True
    assert segmenter.flush() == "正在生成一段没有标点的回复"
    assert segmenter.has_pending is False
    assert segmenter.finish() == ()


def test_reply_speech_segment_delay_is_bounded_to_product_budget() -> None:
    for value in (119.0, 201.0):
        try:
            _config(plain_reply_segment_max_delay_ms=value)
        except ValueError as exc:
            assert "between 120 and 200" in str(exc)
        else:
            raise AssertionError("out-of-range segment delay was accepted")


def test_reply_speech_segmenter_releases_natural_sentences_after_long_budget() -> None:
    segmenter = gateway_module._ReplySpeechSegmenter(max_chars=8)

    assert segmenter.feed("第一句话。第二句话") == ("第一句话。",)
    assert segmenter.feed("还没结束") == ()
    assert segmenter.feed("！尾巴") == ("第二句话还没结束！",)
    assert segmenter.finish() == ("尾巴",)


def test_invalid_reply_speech_envelope_does_not_fail_reply_stage(monkeypatch) -> None:
    class FakeEmbeddedTTSConnection:
        def __init__(self, _config, *, session_id):
            self.session_id = session_id

        async def synthesize_streaming(
            self, *, turn_id, text_chunks, audio_sink, voice, instruct
        ):
            await instruct
            _ = [chunk async for chunk in text_chunks]
            return SimpleNamespace(
                audio_bytes=0,
                chunk_count=0,
                provider_response_id="unused",
            )

        async def close(self):
            return None

    monkeypatch.setattr(
        gateway_module.websockets,
        "connect",
        lambda *_args, **_kwargs: _Upstream(),
    )
    monkeypatch.setattr(
        gateway_module,
        "EmbeddedTTSConnection",
        FakeEmbeddedTTSConnection,
    )
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_streaming_speech=EmbeddedTTSConfig(
                    url="ws://tts/realtime",
                    voice="default",
                )
            )
        )
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-invalid-envelope",
                "stage": "reply",
                "payload": {"stream": True},
                "media_refs": [],
                "speech_speculation": {
                    "request_id": "speech-invalid-envelope",
                    "voice": "voice-1",
                    "instruction": "自然地说",
                    "generation_id": "generation-1",
                    "output_epoch": "1",
                    "text_mode": "reply_envelope_v1",
                },
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.delta"
        completed = socket.receive_json()

    assert completed["type"] == "stage.completed"


def test_session_registers_media_once_and_routes_multiple_stages(monkeypatch) -> None:
    upstreams = []

    def connect(*_args, **_kwargs):
        upstream = _Upstream()
        upstreams.append(upstream)
        return upstream

    monkeypatch.setattr(gateway_module.websockets, "connect", connect)
    client = TestClient(create_inference_gateway_app(_config()))
    raw = b"jpeg"
    checksum = "sha256:" + hashlib.sha256(raw).hexdigest()

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {
                "type": "session.open",
                "contract_version": 4,
                "session_id": "s1",
                "root_session_id": "root-1",
                "agent_session_id": "agent-1",
            }
        )
        assert socket.receive_json()["type"] == "session.ready"
        socket.send_json(
            {
                "type": "media.put",
                "media_id": "frame-1",
                "kind": "image",
                "start_ms": 0,
                "end_ms": 100,
                "encoding": "image/jpeg",
                "checksum": checksum,
                "payload_bytes": len(raw),
                "evidence_role": "user_camera",
            }
        )
        socket.send_bytes(raw)
        assert socket.receive_json() == {
            "type": "media.ack",
            "media_id": "frame-1",
            "kind": "image",
            "start_ms": 0,
            "end_ms": 100,
            "encoding": "image/jpeg",
            "checksum": checksum,
            "payload_bytes": len(raw),
            "evidence_role": "user_camera",
            "duplicate": False,
        }
        for request_id, stage in (("r1", "classifier"), ("r2", "brain")):
            log_context = {
                "request_id": f"trace-{request_id}",
                "root_session_id": "root-1",
                "turn_id": "turn-1",
                "agent_session_id": "agent-1",
            }
            request = {
                "type": "stage.request",
                "request_id": request_id,
                "stage": stage,
                "payload": {},
                "media_refs": ["frame-1"],
            }
            if stage == "classifier":
                request["log_context"] = log_context
            else:
                request["payload"]["log_context"] = log_context
            socket.send_json(request)
            assert socket.receive_json()["type"] == "stage.accepted"
            completed = socket.receive_json()
            assert completed["type"] == "stage.completed"
            assert completed["response"] == {"ok": True}

    assert len(upstreams) == 2
    assert all(sum(isinstance(item, bytes) for item in upstream.sent) == 1 for upstream in upstreams)
    for upstream in upstreams:
        request_start = json.loads(upstream.sent[0])
        media_header = next(
            json.loads(item)
            for item in upstream.sent
            if isinstance(item, str) and json.loads(item)["type"] == "input.media"
        )
        assert request_start["contract_version"] == 2
        assert upstream.trace_context.request_id == f"trace-{request_start['request_id']}"
        assert upstream.trace_context.root_session_id == "root-1"
        assert upstream.trace_context.agent_session_id == "agent-1"
        assert upstream.trace_context.turn_id == "turn-1"
        if request_start["request_id"] == "r2":
            assert "log_context" not in request_start["payload"]
        else:
            assert request_start["payload"]["log_context"] == {
                "request_id": "trace-r1", "root_session_id": "root-1",
                "turn_id": "turn-1", "agent_session_id": "agent-1",
            }
        assert media_header["evidence_role"] == "user_camera"


@pytest.mark.parametrize("channel", ["body", "expression"])
def test_action_stage_injects_its_channel_and_decision_mode(monkeypatch, channel) -> None:
    upstreams = []
    route = f"ws://{channel}/v1/action-recall"

    def connect(url, **_kwargs):
        assert url == route
        upstream = _Upstream()
        upstreams.append(upstream)
        return upstream

    monkeypatch.setattr(gateway_module.websockets, "connect", connect)
    config = _config()
    config.stages[channel] = UpstreamStage(route)
    client = TestClient(create_inference_gateway_app(config))
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "action-1",
                "stage": channel,
                "payload": {"turn_id": "t1", "log_context": {"request_id": "trace-action-1"}},
                "media_refs": [],
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.completed"

    from sglang_omni.serve.action_decision.service import _adopt_stream_log_request_id

    request_start = json.loads(upstreams[0].sent[0])
    payload = request_start["payload"]
    assert payload["channel"] == channel
    assert payload["mode"] == "decision"
    _adopt_stream_log_request_id(payload, request_start["request_id"], preserve_trace_id=True)
    assert payload["log_context"]["request_id"] == upstreams[0].trace_context.request_id == "trace-action-1"


def test_reply_stage_overwrites_cache_owner_with_gateway_session(monkeypatch) -> None:
    upstreams = []

    def connect(*_args, **_kwargs):
        upstream = _Upstream()
        upstreams.append(upstream)
        return upstream

    monkeypatch.setattr(gateway_module.websockets, "connect", connect)
    client = TestClient(create_inference_gateway_app(_config()))
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-1",
                "stage": "reply",
                "payload": {
                    "messages": [{"role": "user", "content": "hello"}],
                    "session_instance_id": "caller-controlled",
                },
                "media_refs": [],
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.completed"

    request_start = json.loads(upstreams[0].sent[0])
    assert request_start["payload"]["session_instance_id"] == "s1"


def _send_reply_history(socket, request_id, refs, uploads, *, messages=(), corrupt=False):
    header = {
        "type": "stage.request",
        "stage": "reply",
        "request_id": request_id,
        "payload": {"messages": messages},
        "reply_history_audio": {
            "refs": [hashlib.sha256(wav).hexdigest() for wav in refs],
            "uploads": [[hashlib.sha256(wav).hexdigest(), len(wav)] for wav in uploads],
        },
    }
    if not uploads:
        socket.send_json(header)
    else:
        text = json.dumps(header).encode("utf-8")
        body = b"".join(uploads)
        if corrupt:
            body = body[:-1] + b"!"
        socket.send_bytes(pack("!I", len(text)) + text + body)

def _connect_history_worker(monkeypatch, budget, upstream_factory=_Upstream):
    """Run the Reply history protocol on the same event loop as the test Gateway."""
    service = ReplyHistoryService(budget)
    upstreams = []

    class HistorySocket:
        async def accept(self):
            pass

        async def send(self, frame):
            field = "bytes" if isinstance(frame, bytes) else "text"
            await self.incoming.put({"type": "websocket.receive", field: frame})

        async def close(self):
            await self.incoming.put({"type": "websocket.disconnect"})
            await self.task

        async def open(self):
            self.incoming = asyncio.Queue()
            self.outgoing = asyncio.Queue()
            self.receive = self.incoming.get
            self.send_json = self.outgoing.put
            self.task = asyncio.create_task(service.serve(self))
            return self

        async def recv(self):
            return json.dumps(await self.outgoing.get())

    class InferenceSocket(upstream_factory):
        async def __aexit__(self, *_args):
            self.lease.release()

        async def send(self, value):
            await super().send(value)
            if json.loads(value)["type"] == "request.start":
                assert "audios" not in self.request_payload
                self.lease.attach(self.request_payload)
                self.restored = dict(self.request_payload)

    def connect(url, **kwargs):
        if url == "ws://reply/history":
            assert kwargs["compression"] is None
            return HistorySocket().open()
        assert url == "ws://reply"
        peer = InferenceSocket()
        peer.lease = service.take(kwargs["additional_headers"][HISTORY_HEADER])
        assert peer.lease is not None
        upstreams.append(peer)
        return peer

    monkeypatch.setattr(gateway_module.websockets, "connect", connect)
    return service.cache, upstreams


def test_reply_history_references_restore_slots_and_reject_stale_ones(monkeypatch) -> None:
    cache, upstreams = _connect_history_worker(monkeypatch, 64 * 1024 * 1024)
    client = TestClient(create_inference_gateway_app(_config()))
    first, retained, new = b"first-wave", b"retained-wave", b"new-wave"
    messages = [
        {"role": "user", "content": [{"type": "audio"}]},
        {"role": "assistant", "content": [{"type": "audio"}]},
        {"role": "user", "content": [
            {"type": "text", "text": "<scene_interrupt>user sighed</scene_interrupt>"},
            {"type": "audio"},
        ]},
    ]

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json({"type": "session.open", "contract_version": 4, "session_id": "history"})
        assert socket.receive_json()["reply_history_audio_bytes"] == 10 * 1024 * 1024
        _send_reply_history(socket, "first", (first, retained, first), (first, retained), messages=messages)
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.completed"
        _send_reply_history(socket, "invalid", (retained, new, retained), (new,), messages=messages, corrupt=True)
        error = socket.receive_json()
        assert (error["type"], error["code"], error["request_id"]) == (
            "stage.error", "invalid_request", "invalid",
        )
        _send_reply_history(socket, "second", (retained, new, retained), (new,), messages=messages)
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.completed"
        _send_reply_history(socket, "stale", (first,), ())
        assert socket.receive_json() == {"type": "reply.history_audio.miss", "request_id": "stale"}

    assert cache.used_bytes == 0
    assert len(upstreams) == 2
    for peer, original in zip(upstreams, [(first, retained, first), (retained, new, retained)]):
        assert peer.request_payload["messages"] == messages
        assert [base64.b64decode(uri.split(",", 1)[1]) for uri in peer.restored["audios"]] == list(original)
        assert "reply_history_audio" not in peer.request_payload


def _open_history_session(socket, session_id):
    socket.send_json({"type": "session.open", "contract_version": 4, "session_id": session_id})
    assert socket.receive_json()["type"] == "session.ready"


def _assert_history_forwarded(socket):
    assert socket.receive_json()["type"] == "stage.accepted"
    assert socket.receive_json()["type"] == "stage.completed"


def test_history_audio_budget_evicts_the_least_recent_connection(monkeypatch) -> None:
    a, b, c = (key * 1_024 for key in (b"a", b"b", b"c"))
    per_window = getsizeof("data:audio/wav;base64," + base64.b64encode(a).decode("ascii"))
    cache, _ = _connect_history_worker(monkeypatch, 2 * per_window)
    config = _config()
    with TestClient(create_inference_gateway_app(config)) as client:
        with (
            client.websocket_connect("/v1/inference-session") as socket_a,
            client.websocket_connect("/v1/inference-session") as socket_b,
            client.websocket_connect("/v1/inference-session") as socket_c,
        ):
            for socket, session_id in ((socket_a, "a"), (socket_b, "b"), (socket_c, "c")):
                _open_history_session(socket, session_id)
            _send_reply_history(socket_a, "a-warm", (a,), (a,))
            _assert_history_forwarded(socket_a)
            _send_reply_history(socket_b, "b-warm", (b,), (b,))
            _assert_history_forwarded(socket_b)
            _send_reply_history(socket_a, "a-hit", (a,), ())
            _assert_history_forwarded(socket_a)
            _send_reply_history(socket_c, "c-warm", (c,), (c,))
            _assert_history_forwarded(socket_c)

            stats = cache.stats()
            assert stats == {"limit_bytes": 2 * per_window, "used_bytes": 2 * per_window, "windows": 2, "evictions": 1}
            _send_reply_history(socket_b, "b-evicted", (b,), ())
            assert socket_b.receive_json() == {"type": "reply.history_audio.miss", "request_id": "b-evicted"}
            _send_reply_history(socket_a, "a-still-hot", (a,), ())
            _assert_history_forwarded(socket_a)
            _send_reply_history(socket_b, "b-evicted", (b,), (b,))
            _assert_history_forwarded(socket_b)
            _send_reply_history(socket_b, "b-hit", (b,), ())
            _assert_history_forwarded(socket_b)
        assert cache.stats()["used_bytes"] == 0
        with client.websocket_connect("/v1/inference-session") as socket:
            _open_history_session(socket, "b")
            _send_reply_history(socket, "b-reconnected", (b,), ())
            assert socket.receive_json() == {
                "type": "reply.history_audio.miss", "request_id": "b-reconnected",
            }
            _send_reply_history(socket, "b-reconnected", (b,), (b,))
            _assert_history_forwarded(socket)


def test_history_audio_budget_counts_a_dropped_window_whose_request_is_still_sending(monkeypatch) -> None:
    sending = Event()

    class HeldUpstream(_Upstream):
        async def send(self, value):
            if isinstance(value, str) and json.loads(value).get("request_id") == "held":
                sending.set()
                await asyncio.Future()
            await super().send(value)

    a, b = b"a" * 1_024, b"b" * 1_024
    per_window = getsizeof("data:audio/wav;base64," + base64.b64encode(a).decode("ascii"))
    cache, _ = _connect_history_worker(monkeypatch, per_window, HeldUpstream)
    with TestClient(create_inference_gateway_app(_config())) as client:
        with client.websocket_connect("/v1/inference-session") as socket_b:
            _open_history_session(socket_b, "candidate")
            with client.websocket_connect("/v1/inference-session") as socket_a:
                _open_history_session(socket_a, "held")
                _send_reply_history(socket_a, "held", (a,), (a,))
                assert socket_a.receive_json()["type"] == "stage.accepted"
                assert sending.wait(timeout=3)
                _send_reply_history(socket_a, "shared-while-sending", (a,), ())
                _assert_history_forwarded(socket_a)
                _send_reply_history(socket_a, "drop-window", (), ())
                _assert_history_forwarded(socket_a)
                stats = cache.stats()
                assert (stats["windows"], stats["used_bytes"]) == (0, per_window)

                _send_reply_history(socket_b, "cannot-fit", (b,), (b,))
                failure = socket_b.receive_json()
                assert (failure["type"], failure["code"], failure["retryable"]) == (
                    "stage.error", "overloaded", True,
                )
                socket_a.send_json({"type": "request.cancel", "request_id": "held"})
                assert socket_a.receive_json()["type"] == "stage.cancelled"
            assert cache.stats()["used_bytes"] == 0
            _send_reply_history(socket_b, "can-fit", (b,), (b,))
            _assert_history_forwarded(socket_b)


def test_reply_stage_forwards_exact_model_input_event(monkeypatch) -> None:
    monkeypatch.setattr(
        gateway_module.websockets,
        "connect",
        lambda *_args, **_kwargs: _Upstream(),
    )
    client = TestClient(create_inference_gateway_app(_config()))
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-input-1",
                "stage": "reply",
                "payload": {"emit_model_input": True},
                "media_refs": [],
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        model_input = socket.receive_json()
        assert socket.receive_json()["type"] == "stage.completed"

    assert model_input == {
        "type": "stage.model_input",
        "request_id": "reply-input-1",
        "stage": "reply",
        "model_input": {
            "request_id": "reply-input-1",
            "request": {
                "messages": [{"role": "user", "content": "hello"}]
            },
            "media": [],
        },
    }


def test_reply_reserves_speculation_id_until_stage_finishes(monkeypatch) -> None:
    class BlockingUpstream(_Upstream):
        async def send(self, value):
            self.sent.append(value)
            if isinstance(value, bytes):
                return
            message = json.loads(value)
            if message["type"] == "request.start":
                await self.events.put(
                    json.dumps(
                        {
                            "type": "request.ready",
                            "request_id": message["request_id"],
                            "contract_version": 2,
                        }
                    )
                )

    monkeypatch.setattr(
        gateway_module.websockets,
        "connect",
        lambda *_args, **_kwargs: BlockingUpstream(),
    )
    client = TestClient(create_inference_gateway_app(_config()))
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        request = {
            "type": "stage.request",
            "stage": "reply",
            "payload": {"stream": True},
            "media_refs": [],
            "speech_speculation": {
                "request_id": "shared-speculation",
                "voice": "voice-1",
                "instruction": "自然地说",
                "generation_id": "generation-1",
                "output_epoch": "1",
            },
        }
        socket.send_json({**request, "request_id": "reply-1"})
        assert socket.receive_json()["type"] == "stage.accepted"
        socket.send_json({**request, "request_id": "reply-2"})
        error = socket.receive_json()

    assert error["type"] == "error"
    assert error["code"] == "invalid_request"
    assert "already active" in error["detail"]


def test_unknown_media_ref_is_rejected_without_upstream(monkeypatch) -> None:
    monkeypatch.setattr(
        gateway_module.websockets,
        "connect",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()),
    )
    client = TestClient(create_inference_gateway_app(_config()))
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "r1",
                "stage": "brain",
                "payload": {},
                "media_refs": ["missing"],
            }
        )
        error = socket.receive_json()
    assert error["type"] == "stage.error"
    assert error["code"] == "unknown_media_ref"


def test_media_ack_echoes_each_upload_sequence_without_changing_cached_identity() -> None:
    client = TestClient(create_inference_gateway_app(_config()))
    raw = b"jpeg"
    header = {
        "media_id": "frame-1", "kind": "image", "encoding": "image/jpeg",
        "start_ms": 0, "end_ms": 100, "evidence_role": "user_camera",
        "checksum": "sha256:" + hashlib.sha256(raw).hexdigest(), "payload_bytes": len(raw),
    }
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json({"type": "session.open", "contract_version": 4, "session_id": "s1"})
        assert socket.receive_json()["type"] == "session.ready"
        for seq in (1, 2):
            socket.send_json({"type": "media.put", **header, "upload_seq": seq})
            socket.send_bytes(raw)
            assert socket.receive_json() == {
                "type": "media.ack", **header, "duplicate": seq == 2, "upload_seq": seq,
            }


def test_inactive_media_is_evicted_before_session_limit() -> None:
    client = TestClient(
        create_inference_gateway_app(_config(max_media_items=1))
    )
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        for index in (1, 2):
            raw = f"frame-{index}".encode()
            socket.send_json(
                {
                    "type": "media.put",
                    "media_id": f"frame-{index}",
                    "kind": "image",
                    "start_ms": index * 100,
                    "end_ms": index * 100 + 50,
                    "encoding": "image/jpeg",
                    "checksum": "sha256:" + hashlib.sha256(raw).hexdigest(),
                    "payload_bytes": len(raw),
                    "evidence_role": "user_camera",
                }
            )
            socket.send_bytes(raw)
            if index == 2:
                assert socket.receive_json() == {
                    "type": "media.evicted",
                    "media_id": "frame-1",
                }
            assert socket.receive_json() == {
                "type": "media.ack",
                "media_id": f"frame-{index}",
                "kind": "image",
                "start_ms": index * 100,
                "end_ms": index * 100 + 50,
                "encoding": "image/jpeg",
                "checksum": "sha256:" + hashlib.sha256(raw).hexdigest(),
                "payload_bytes": len(raw),
                "evidence_role": "user_camera",
                "duplicate": False,
            }


def test_speech_request_uses_one_whole_text_synthesis(monkeypatch) -> None:
    instances = []

    class FakeSpeechSynthesizer:
        def __init__(self, config):
            self.config = config
            self.calls = []
            self.closed = False
            instances.append(self)

        async def synthesize(
            self, *, text, voice, instruction, audio_sink, **_log_context
        ):
            self.calls.append((text, voice, instruction))
            await audio_sink(b"\x01\x00" * 2)
            await audio_sink(b"\x02\x00" * 2)
            return SimpleNamespace(
                audio_bytes=8,
                chunk_count=2,
                provider_response_id="tts-1",
            )

        async def close(self):
            self.closed = True

    monkeypatch.setattr(
        gateway_module,
        "GatewaySpeechSynthesizer",
        FakeSpeechSynthesizer,
    )
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_speech=GatewaySpeechConfig(
                    endpoint="http://tts/v1/tts/stream",
                )
            )
        )
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        ready = socket.receive_json()
        assert ready["contract_version"] == 4
        assert ready["availability_epoch"] == 0
        assert ready["stages"] == {
            stage: True
            for stage in (
                "body",
                "brain",
                "classifier",
                "expression",
                "reply",
            )
        }
        socket.send_json(
            {
                "type": "speech.request",
                "request_id": "speech-1",
                "text": "连续说完这句话。",
                "voice": "character-voice",
                "instruction": "放慢语速，轻声安抚",
            }
        )
        assert socket.receive_json()["type"] == "speech.accepted"
        first = socket.receive_json()
        second = socket.receive_json()
        done = socket.receive_json()

    assert first["type"] == "speech.audio.delta"
    assert first["seq"] == 0
    assert second["type"] == "speech.audio.delta"
    assert second["seq"] == 1
    assert done["type"] == "speech.audio.done"
    assert done["audio_bytes"] == 8
    assert done["chunk_count"] == 2
    assert instances[0].calls == [
        ("连续说完这句话。", "character-voice", "放慢语速，轻声安抚")
    ]
    assert instances[0].closed


def test_reply_speculation_buffers_until_matching_commit(monkeypatch) -> None:
    class FakeSpeechSynthesizer:
        def __init__(self, _config):
            pass

        async def synthesize(
            self, *, text, voice, instruction, audio_sink, **_log_context
        ):
            assert (text, voice, instruction) == ("你好", "voice-1", "自然地说")
            await audio_sink(b"\x01\x00")
            await audio_sink(b"\x02\x00")
            return SimpleNamespace(
                audio_bytes=4,
                chunk_count=2,
                provider_response_id="speculative-1",
            )

        async def close(self):
            return None

    monkeypatch.setattr(gateway_module.websockets, "connect", lambda *_a, **_k: _Upstream())
    monkeypatch.setattr(gateway_module, "GatewaySpeechSynthesizer", FakeSpeechSynthesizer)
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_speech=GatewaySpeechConfig(
                    endpoint="http://tts/v1/tts/stream",
                )
            )
        )
    )
    text_hash = gateway_module._speculative_speech_hash(
        text="你好",
        voice="voice-1",
        instruction="自然地说",
        generation_id="generation-1",
        output_epoch=1,
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-1",
                "stage": "reply",
                "payload": {"stream": True},
                "media_refs": [],
                "speech_speculation": {
                    "request_id": "speech-spec-1",
                    "voice": "voice-1",
                    "instruction": "自然地说",
                    "generation_id": "generation-1",
                    "output_epoch": "1",
                },
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.delta"
        assert socket.receive_json()["type"] == "stage.completed"
        socket.send_json(
            {
                "type": "speech.commit",
                "request_id": "speech-spec-1",
                "text_hash": text_hash,
                "voice": "voice-1",
                "instruction": "自然地说",
                "generation_id": "generation-1",
                "output_epoch": 1,
            }
        )
        assert socket.receive_json()["type"] == "speech.accepted"
        assert socket.receive_json()["seq"] == 0
        assert socket.receive_json()["seq"] == 1
        done = socket.receive_json()

    assert done["type"] == "speech.audio.done"
    assert done["speculative"] is True


def test_adaptive_plain_speculation_uses_one_whole_text_request_for_short_reply(
    monkeypatch,
) -> None:
    speech_calls = []
    streaming_calls = []

    class FakeSpeechSynthesizer:
        def __init__(self, _config):
            pass

        async def synthesize(
            self, *, text, voice, instruction, audio_sink, **_log_context
        ):
            speech_calls.append((text, voice, instruction))
            await audio_sink(b"\x01\x00")
            return SimpleNamespace(
                audio_bytes=2,
                chunk_count=1,
                provider_response_id="adaptive-short",
            )

        async def close(self):
            return None

    class FakeEmbeddedTTSConnection:
        def __init__(self, _config, *, session_id):
            self.session_id = session_id

        async def synthesize_streaming(self, **kwargs):
            streaming_calls.append(kwargs)
            raise AssertionError("plain adaptive speech must not use streaming TTS")

        async def close(self):
            return None

    monkeypatch.setattr(gateway_module.websockets, "connect", lambda *_a, **_k: _Upstream())
    monkeypatch.setattr(gateway_module, "GatewaySpeechSynthesizer", FakeSpeechSynthesizer)
    monkeypatch.setattr(
        gateway_module,
        "EmbeddedTTSConnection",
        FakeEmbeddedTTSConnection,
    )
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_speech=GatewaySpeechConfig(
                    endpoint="http://tts/v1/tts/stream",
                ),
                reply_streaming_speech=EmbeddedTTSConfig(
                    url="ws://tts/realtime",
                    voice="default",
                ),
                adaptive_plain_reply_speech=True,
                plain_reply_segment_max_chars=120,
            )
        )
    )
    text_hash = gateway_module._speculative_speech_hash(
        text="你好",
        voice="voice-1",
        instruction="自然地说",
        generation_id="generation-1",
        output_epoch=1,
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-adaptive-short",
                "stage": "reply",
                "payload": {"stream": True},
                "media_refs": [],
                "speech_speculation": {
                    "request_id": "speech-adaptive-short",
                    "voice": "voice-1",
                    "instruction": "自然地说",
                    "generation_id": "generation-1",
                    "output_epoch": "1",
                    "text_mode": "plain",
                },
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.delta"
        assert socket.receive_json()["type"] == "stage.completed"
        socket.send_json(
            {
                "type": "speech.commit",
                "request_id": "speech-adaptive-short",
                "text_hash": text_hash,
                "voice": "voice-1",
                "instruction": "自然地说",
                "generation_id": "generation-1",
                "output_epoch": 1,
            }
        )
        assert socket.receive_json()["type"] == "speech.accepted"
        assert socket.receive_json()["type"] == "speech.audio.delta"
        assert socket.receive_json()["type"] == "speech.audio.done"

    assert speech_calls == [("你好", "voice-1", "自然地说")]
    assert streaming_calls == []


def test_streaming_reply_speculation_starts_from_delta_and_waits_for_commit(
    monkeypatch,
) -> None:
    instances = []

    class FakeEmbeddedTTSConnection:
        def __init__(self, config, *, session_id):
            self.config = config
            self.session_id = session_id
            self.calls = []
            instances.append(self)

        async def synthesize_streaming(
            self, *, turn_id, text_chunks, audio_sink, voice, instruct
        ):
            instruction = await instruct
            text = "".join([chunk async for chunk in text_chunks])
            self.calls.append((turn_id, text, voice, instruction))
            await audio_sink(b"\x01\x00")
            return SimpleNamespace(
                audio_bytes=2,
                chunk_count=1,
                provider_response_id="streaming-spec-1",
            )

        async def close(self):
            return None

    monkeypatch.setattr(gateway_module.websockets, "connect", lambda *_a, **_k: _Upstream())
    monkeypatch.setattr(
        gateway_module,
        "EmbeddedTTSConnection",
        FakeEmbeddedTTSConnection,
    )
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_streaming_speech=EmbeddedTTSConfig(
                    url="ws://tts/realtime",
                    voice="default",
                )
            )
        )
    )
    text_hash = gateway_module._speculative_speech_hash(
        text="你好",
        voice="voice-1",
        instruction="温暖地说",
        generation_id="generation-1",
        output_epoch=3,
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-1",
                "stage": "reply",
                "payload": {"stream": True},
                "media_refs": [],
                "speech_speculation": {
                    "request_id": "speech-spec-1",
                    "voice": "voice-1",
                    "instruction": "自然地说",
                    "generation_id": "generation-1",
                    "output_epoch": "3",
                    "text_mode": "plain",
                },
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.delta"
        assert socket.receive_json()["type"] == "stage.completed"
        socket.send_json(
            {
                "type": "speech.configure",
                "request_id": "speech-spec-1",
                "instruction": "温暖地说",
                "generation_id": "generation-1",
                "output_epoch": 3,
            }
        )
        assert socket.receive_json()["type"] == "speech.configured"
        socket.send_json(
            {
                "type": "speech.commit",
                "request_id": "speech-spec-1",
                "text_hash": text_hash,
                "voice": "voice-1",
                "instruction": "温暖地说",
                "generation_id": "generation-1",
                "output_epoch": 3,
            }
        )
        assert socket.receive_json()["type"] == "speech.accepted"
        assert socket.receive_json()["type"] == "speech.audio.delta"
        done = socket.receive_json()

    assert done["type"] == "speech.audio.done"
    assert done["speculative"] is True
    assert instances[0].calls == [
        ("speech-spec-1", "你好", "voice-1", "温暖地说")
    ]


def test_streaming_speculation_mismatch_is_rejected_and_cancelled(monkeypatch) -> None:
    cancelled = []

    class FakeEmbeddedTTSConnection:
        def __init__(self, _config, *, session_id):
            self.session_id = session_id

        async def synthesize_streaming(
            self, *, turn_id, text_chunks, audio_sink, voice, instruct
        ):
            await instruct
            _ = [chunk async for chunk in text_chunks]
            await audio_sink(b"\x01\x00")
            await asyncio.Future()

        async def close(self):
            return None

    monkeypatch.setattr(gateway_module.websockets, "connect", lambda *_a, **_k: _Upstream())
    monkeypatch.setattr(
        gateway_module,
        "EmbeddedTTSConnection",
        FakeEmbeddedTTSConnection,
    )
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_streaming_speech=EmbeddedTTSConfig(
                    url="ws://tts/realtime",
                    voice="default",
                )
            )
        )
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-1",
                "stage": "reply",
                "payload": {"stream": True},
                "media_refs": [],
                "speech_speculation": {
                    "request_id": "speech-spec-1",
                    "voice": "voice-1",
                    "instruction": "自然地说",
                    "generation_id": "generation-1",
                    "output_epoch": "3",
                },
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.delta"
        assert socket.receive_json()["type"] == "stage.completed"
        socket.send_json(
            {
                "type": "speech.configure",
                "request_id": "speech-spec-1",
                "instruction": "温暖地说",
                "generation_id": "generation-1",
                "output_epoch": 3,
            }
        )
        assert socket.receive_json()["type"] == "speech.configured"
        socket.send_json(
            {
                "type": "speech.commit",
                "request_id": "speech-spec-1",
                "text_hash": "sha256:" + "0" * 64,
                "voice": "voice-1",
                "instruction": "温暖地说",
                "generation_id": "generation-1",
                "output_epoch": 3,
            }
        )
        error = socket.receive_json()
        cancelled.append(socket.receive_json())

    assert error["type"] == "speech.error"
    assert error["code"] == "speculation_mismatch"
    assert cancelled[0]["type"] == "speech.cancelled"


def test_streaming_speculation_session_budget_fails_closed(monkeypatch) -> None:
    class FakeEmbeddedTTSConnection:
        def __init__(self, _config, *, session_id):
            self.session_id = session_id

        async def synthesize_streaming(
            self, *, turn_id, text_chunks, audio_sink, voice, instruct
        ):
            await instruct
            _ = [chunk async for chunk in text_chunks]
            await audio_sink(b"\x01\x00\x02\x00")
            return SimpleNamespace(
                audio_bytes=4,
                chunk_count=1,
                provider_response_id="too-large",
            )

        async def close(self):
            return None

    monkeypatch.setattr(gateway_module.websockets, "connect", lambda *_a, **_k: _Upstream())
    monkeypatch.setattr(
        gateway_module,
        "EmbeddedTTSConnection",
        FakeEmbeddedTTSConnection,
    )
    client = TestClient(
        create_inference_gateway_app(
            _config(
                reply_streaming_speech=EmbeddedTTSConfig(
                    url="ws://tts/realtime",
                    voice="default",
                ),
                max_session_speculative_audio_bytes=2,
            )
        )
    )

    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json(
            {"type": "session.open", "contract_version": 4, "session_id": "s1"}
        )
        socket.receive_json()
        socket.send_json(
            {
                "type": "stage.request",
                "request_id": "reply-1",
                "stage": "reply",
                "payload": {"stream": True},
                "media_refs": [],
                "speech_speculation": {
                    "request_id": "speech-spec-1",
                    "voice": "voice-1",
                    "instruction": "自然地说",
                    "generation_id": "generation-1",
                    "output_epoch": "1",
                },
            }
        )
        assert socket.receive_json()["type"] == "stage.accepted"
        assert socket.receive_json()["type"] == "stage.delta"
        assert socket.receive_json()["type"] == "stage.completed"
        socket.send_json(
            {
                "type": "speech.configure",
                "request_id": "speech-spec-1",
                "instruction": "自然地说",
                "generation_id": "generation-1",
                "output_epoch": 1,
            }
        )
        assert socket.receive_json()["type"] == "speech.configured"
        error = socket.receive_json()

    assert error["type"] == "speech.error"
    assert error["code"] == "tts_failed"
    assert error["retryable"] is True


def test_upstream_errors_are_failed_dependencies_without_success(monkeypatch):
    class ErrorUpstream(_Upstream):
        async def send(self, value):
            if isinstance(value, str) and json.loads(value)["type"] == "request.commit":
                await self.events.put(json.dumps({"type": "error", "code": failure_code,
                    "detail": "controlled rejection", "upstream_logged_failure": reported}))
                return
            await super().send(value)
    for stage, failure_code, reported, expected_status, level in (
        ("brain", "invalid_request", False, 422, logging.ERROR),
        ("brain", "overloaded", False, 429, logging.ERROR),
        ("brain", "timeout", False, 504, logging.ERROR),
        ("brain", "invalid_request", True, 422, logging.ERROR),
        ("reply", "invalid_request", True, 500, logging.WARNING),
    ):
        emitted = []
        monkeypatch.setattr(gateway_module.websockets, "connect", lambda *a, **kw: ErrorUpstream())
        monkeypatch.setattr(gateway_module, "emit_service_event", lambda *a, **kw: emitted.append((a, kw)))
        with TestClient(create_inference_gateway_app(_config())).websocket_connect("/v1/inference-session") as socket:
            socket.send_json({"type": "session.open", "contract_version": 4, "session_id": "error-test"})
            assert socket.receive_json()["type"] == "session.ready"
            socket.send_json({"type": "stage.request", "request_id": "rejected", "stage": stage,
                "payload": {}, "media_refs": [], "log_context": {"request_id": "trace-error"}})
            assert socket.receive_json()["type"] == "stage.accepted"
            terminal = socket.receive_json()
            assert terminal["type"] == "stage.error"
            assert terminal["code"] == failure_code
            assert terminal["retryable"] == (failure_code != "invalid_request")
        calls = [kw for args, kw in emitted if len(args) > 1 and args[1] == "dependency.call"]
        assert len(calls) == 1
        assert calls[0]["status"] == expected_status
        assert calls[0]["level"] == level
        assert calls[0]["peer"] == ("omni_task_brain" if stage == "brain" else "omni_reply_worker")


def test_invalid_stage_log_context_has_terminal_and_leaves_media_evictable():
    client = TestClient(create_inference_gateway_app(_config(max_media_items=1)))
    with client.websocket_connect("/v1/inference-session") as socket:
        socket.send_json({"type": "session.open", "contract_version": 4, "session_id": "s1"})
        socket.receive_json()

        def put(media_id):
            raw = media_id.encode()
            socket.send_json({
                "type": "media.put", "media_id": media_id, "kind": "image",
                "start_ms": 0, "end_ms": 100, "encoding": "image/jpeg",
                "checksum": "sha256:" + hashlib.sha256(raw).hexdigest(),
                "payload_bytes": len(raw), "evidence_role": "user_camera",
            })
            socket.send_bytes(raw)

        put("frame-1")
        assert socket.receive_json()["type"] == "media.ack"
        socket.send_json({
            "type": "stage.request", "request_id": "r1", "stage": "body",
            "payload": {"log_context": []}, "media_refs": ["frame-1"],
        })
        error = socket.receive_json()
        assert (error["type"], error["request_id"], error["code"]) == (
            "stage.error", "r1", "invalid_request",
        )
        put("frame-2")
        assert socket.receive_json() == {"type": "media.evicted", "media_id": "frame-1"}
        assert socket.receive_json()["type"] == "media.ack"


@pytest.mark.parametrize("stage", ["reply", "classifier", "brain", "body", "expression"])
def test_only_reply_batches_text_before_finish(monkeypatch, stage):
    class Stream(_Upstream):
        async def send(self, value):
            if json.loads(value)["type"] != "request.commit":
                return await super().send(value)
            for text in ["你", "好", "！", None]:
                choice = {
                    "delta": {"content": text} if text else {},
                    "finish_reason": None if text else "stop",
                }
                await self.events.put(json.dumps({
                    "type": "response.delta",
                    "response": {"choices": [choice]},
                }))
            await self.events.put(json.dumps({"type": "response.completed"}))

    monkeypatch.setattr(gateway_module.websockets, "connect", lambda *a, **kw: Stream())
    monkeypatch.setattr(gateway_module, "_REPLY_TEXT_INTERVAL", 30)
    sent = []

    async def record(event):
        sent.append(event)

    session = gateway_module._Session(SimpleNamespace(send_json=record), _config())
    asyncio.run(session._forward_stage("request", stage, {}, (), None))
    assert sent[-1]["type"] == "stage.completed"
    choices = [event["response"]["choices"][0] for event in sent[:-1]]
    assert choices[-1]["finish_reason"] == "stop"
    texts = [choice["delta"]["content"] for choice in choices[:-1]]
    assert texts == (["你", "好！"] if stage == "reply" else ["你", "好", "！"])


def test_reply_flushes_during_pause_and_drops_cancelled_tail(monkeypatch):
    class Stream(_Upstream):
        async def send(self, value):
            if json.loads(value)["type"] != "request.commit":
                await super().send(value)
            else:
                self.push("首")

        def push(self, text):
            self.events.put_nowait(json.dumps({
                "type": "response.delta",
                "response": {"choices": [{"delta": {"content": text}}]},
            }))

    async def run():
        stream = Stream()
        monkeypatch.setattr(gateway_module.websockets, "connect", lambda *a, **kw: stream)
        sent = asyncio.Queue()
        session = gateway_module._Session(SimpleNamespace(send_json=sent.put), _config())
        task = asyncio.create_task(session._forward_stage("request", "reply", {}, (), None))
        first = await asyncio.wait_for(sent.get(), 1)
        assert gateway_module._reply_delta_text(first["response"]) == "首"
        stream.push("中")
        stream.push("间")
        middle = await asyncio.wait_for(sent.get(), 1)
        assert gateway_module._reply_delta_text(middle["response"]) == "中间"
        stream.push("尾")
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert sent.empty()

    asyncio.run(run())
