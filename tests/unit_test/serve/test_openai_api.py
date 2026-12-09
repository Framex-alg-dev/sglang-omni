# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from sglang_omni.client import Client, GenerateChunk
from sglang_omni.client.audio import encode_pcm
from sglang_omni.client.types import CompletionStreamChunk, GenerateRequest
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.proto import (
    EXPLICIT_GENERATION_PARAMS_KEY,
    CompleteMessage,
    OmniRequest,
    StreamMessage,
)
from sglang_omni.serve import create_app
from sglang_omni.serve.model_io.recorder import ModelIORecorder
from sglang_omni.serve.openai_api import (
    _await_speech_response,
    _build_chat_generate_request,
    _chat_stream,
    _ClosableStreamingResponse,
    _first_transcription_chunk,
    _speech_audio_response,
    _transcription_stream,
    build_transcription_generate_request,
)
from sglang_omni.serve.protocol import ChatCompletionRequest, CreateSpeechRequest
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.serve.streaming_request import REPLY_FAILURE_LOGGED_CLOSE_REASON
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane

MODEL_FAMILIES = {
    "qwen3-omni": "code2wav",
    "ming-omni": "talker",
    "s2-pro": "vocoder",
    "voxtral": "vocoder",
}


class FaultInjectingCoordinator(Coordinator):
    """Inject a model-stage failure through the real Coordinator/Client path."""

    def __init__(self, terminal_stage: str, error: str = "cuda out of memory"):
        super().__init__(
            completion_endpoint="inproc://complete",
            abort_endpoint="inproc://abort",
            entry_stage="preprocess",
            terminal_stages=[terminal_stage],
        )
        self.control_plane = RecordingCoordinatorControlPlane()
        self.terminal_stage = terminal_stage
        self.error = error
        self.register_stage("preprocess", "inproc://preprocess")

    async def _submit_request(
        self,
        request_id: str,
        request: OmniRequest | Any,
        *,
        stream_queue: asyncio.Queue[CompleteMessage | StreamMessage] | None = None,
    ) -> None:
        await super()._submit_request(
            request_id,
            request,
            stream_queue=stream_queue,
        )
        if not isinstance(request, OmniRequest):
            request = OmniRequest(inputs=request)
        if bool(request.params.get("stream", False)):
            await self._handle_stream(self._partial_stream_message(request_id, request))
        await self._handle_completion(
            CompleteMessage(
                request_id=request_id,
                from_stage=self.terminal_stage,
                success=False,
                error=self.error,
            )
        )

    def _partial_stream_message(
        self, request_id: str, request: OmniRequest
    ) -> StreamMessage:
        if "tts_params" in request.metadata:
            chunk = {
                "audio_data": [0.0, 0.1],
                "sample_rate": 24000,
                "modality": "audio",
            }
            modality = "audio"
        else:
            chunk = {"text": "partial", "modality": "text"}
            modality = "text"
        return StreamMessage(
            request_id=request_id,
            from_stage=self.terminal_stage,
            chunk=chunk,
            stage_name=self.terminal_stage,
            modality=modality,
        )


def _fault_client(model_name: str, error: str = "cuda out of memory") -> Client:
    return Client(FaultInjectingCoordinator(MODEL_FAMILIES[model_name], error=error))


def test_reply_can_disable_legacy_action_endpoints() -> None:
    model = _fault_client("qwen3-omni")
    app = create_app(model, enable_legacy_action_endpoints=False)
    paths = {route.path for route in app.routes}
    assert {"/health", "/v1/chat/completions", "/v1/chat/completions/realtime"} <= paths
    assert {
        "/v1/action-scores",
        "/v1/performance-control",
        "/v1/performance-control/realtime",
    }.isdisjoint(paths)

    generic_paths = {route.path for route in create_app(model).routes}
    assert {
        "/v1/action-scores",
        "/v1/performance-control",
        "/v1/performance-control/realtime",
    } <= generic_paths


class SuccessfulSpeechClient:
    def __init__(self, *, sample_rate: int = 24000) -> None:
        self.sample_rate = sample_rate
        self.generate_requests: list[GenerateRequest] = []
        self.speech_requests: list[GenerateRequest] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        self.generate_requests.append(request)
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=self.sample_rate,
            finish_reason="stop",
        )

    async def speech(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        response_format: str = "wav",
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ):
        from sglang_omni.client.types import SpeechResult

        del request_id, speed, allow_format_fallback
        self.speech_requests.append(request)
        return SpeechResult(
            audio_bytes=b"RIFF",
            mime_type=f"audio/{response_format}",
            format=response_format,
        )


class EmptyStreamingSpeechClient:
    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=None,
            sample_rate=24000,
            finish_reason="stop",
        )


class EmptyDeltaStreamingSpeechClient:
    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[],
            sample_rate=24000,
            finish_reason=None,
        )
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=None,
            sample_rate=24000,
            finish_reason="stop",
        )


class PrefetchedBlockingStreamingSpeechClient:
    def __init__(self) -> None:
        self.aborted: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def generate(self, request: Any, request_id: str | None = None):
        del request
        yield GenerateChunk(
            request_id=request_id or "speech-1",
            modality="audio",
            audio_data=[0.0, 0.1, -0.1, 0.0],
            sample_rate=24000,
            finish_reason=None,
        )
        await asyncio.Future()

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingFirstAudioStreamingSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    async def generate(self, request: Any, request_id: str | None = None):
        del request, request_id
        self.started.set()
        await asyncio.Future()
        yield GenerateChunk(request_id="speech-1")

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class BlockingNonStreamingSpeechClient:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.aborted: list[str] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def speech(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        response_format: str = "wav",
        speed: float = 1.0,
        allow_format_fallback: bool = True,
    ):
        del request, request_id, response_format, speed, allow_format_fallback
        self.started.set()
        await asyncio.Future()

    async def abort(self, request_id: str) -> None:
        self.aborted.append(request_id)


class DisconnectingRequest:
    def __init__(self) -> None:
        self.disconnected = asyncio.Event()

    async def is_disconnected(self) -> bool:
        return self.disconnected.is_set()


class ConnectedRequest:
    async def is_disconnected(self) -> bool:
        return False


class SuccessfulTranscriptionClient:
    def __init__(self) -> None:
        self.requests: list[GenerateRequest] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        from sglang_omni.client.types import CompletionResult

        del request_id, audio_format
        self.requests.append(request)
        return CompletionResult(request_id="transcription-1", text="hello world")

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ):
        del request_id
        self.requests.append(request)
        yield GenerateChunk(request_id="transcription-1", text="hello ")
        yield GenerateChunk(request_id="transcription-1", text="world")
        yield GenerateChunk(
            request_id="transcription-1",
            text="hello world",
            finish_reason="stop",
        )


class SuccessfulChatClient:
    def __init__(self) -> None:
        self.requests: list[GenerateRequest] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        from sglang_omni.client.types import CompletionResult

        del audio_format
        self.requests.append(request)
        return CompletionResult(request_id=request_id, text="hello")

    async def completion_stream(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        del audio_format
        self.requests.append(request)
        yield CompletionStreamChunk(request_id=request_id, text="你")
        yield CompletionStreamChunk(request_id=request_id, text="好")
        yield CompletionStreamChunk(request_id=request_id, finish_reason="stop")


class FailingTranscriptionClient:
    def __init__(self, message: str, exc_type: type[Exception] | None = None) -> None:
        self.message = message
        self.exc_type = exc_type

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ):
        from sglang_omni.client import ClientError

        del request, request_id, audio_format
        raise (self.exc_type or ClientError)(self.message)

    async def generate(
        self,
        request: GenerateRequest,
        request_id: str | None = None,
    ):
        from sglang_omni.client import ClientError

        del request, request_id
        raise (self.exc_type or ClientError)(self.message)
        yield  # unreachable, makes this an async generator


class _IdentityTranscriptionAdapter:
    def postprocess_text(self, text: str) -> str:
        return text


class _BlockingAbortControlPlane(RecordingCoordinatorControlPlane):
    def __init__(self) -> None:
        super().__init__()
        self.abort_started = asyncio.Event()
        self.release_abort = asyncio.Event()
        self.abort_cancelled = False

    async def broadcast_abort(self, msg: Any) -> None:
        self.aborts.append(msg)
        self.abort_started.set()
        try:
            await self.release_abort.wait()
        except asyncio.CancelledError:
            self.abort_cancelled = True
            raise


def _streaming_client(
    control_plane: RecordingCoordinatorControlPlane | None = None,
) -> tuple[Client, Coordinator, RecordingCoordinatorControlPlane]:
    coordinator = Coordinator(
        "inproc://complete",
        "inproc://abort",
        entry_stage="preprocess",
        terminal_stages=["decode"],
    )
    control_plane = control_plane or RecordingCoordinatorControlPlane()
    coordinator.control_plane = control_plane
    coordinator.register_stage("preprocess", "inproc://preprocess")
    return Client(coordinator), coordinator, control_plane


def _http_scope(*, path: str, spec_version: str) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": spec_version},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
    }


class AdminClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], list[str] | None, float]] = []

    def health(self) -> dict[str, Any]:
        return {"running": True}

    async def model_info(
        self,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 30.0,
    ) -> dict[str, Any]:
        self.calls.append(("model_info", {}, stages, timeout_s))
        return {
            "success": True,
            "message": "ok",
            "results": [
                {
                    "stage": "decode",
                    "success": True,
                    "message": "ok",
                    "data": {
                        "model_path": "/tmp/current-model",
                        "load_format": "safetensors",
                        "weight_version": "v1",
                    },
                }
            ],
        }

    async def pause_generation(
        self,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append(("pause_generation", payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def continue_generation(
        self,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append(("continue_generation", payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def update_weights_from_disk(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        self.calls.append(("update_weights_from_disk", payload, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def init_weights_update_group(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(("init_weights_update_group", payload, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def destroy_weights_update_group(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(("destroy_weights_update_group", payload, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def update_weights_from_distributed(
        self,
        payload: dict[str, Any],
        *,
        stages: list[str] | None = None,
        timeout_s: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(
            ("update_weights_from_distributed", payload, stages, timeout_s)
        )
        return {"success": True, "message": "ok", "results": []}

    async def admin(
        self,
        action: str,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 60.0,
    ) -> dict[str, Any]:
        self.calls.append((action, payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}

    async def weights_checker(
        self,
        payload: dict[str, Any] | None = None,
        *,
        stages: list[str] | None = None,
        timeout_s: float = 120.0,
    ) -> dict[str, Any]:
        self.calls.append(("weights_checker", payload or {}, stages, timeout_s))
        return {"success": True, "message": "ok", "results": []}


def test_manual_session_realtime_route_is_retired() -> None:
    app = create_app(SuccessfulSpeechClient(), model_name="qwen3-omni")

    assert "/v1/session/realtime" not in {
        getattr(route, "path", None) for route in app.routes
    }


@pytest.mark.parametrize("model_name", MODEL_FAMILIES)
def test_non_streaming_http_faults_return_500(model_name: str) -> None:
    client = TestClient(create_app(_fault_client(model_name), model_name=model_name))

    chat_resp = client.post(
        "/v1/chat/completions",
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
    )
    assert chat_resp.status_code == 500
    assert "cuda out of memory" in chat_resp.json()["detail"]

    speech_resp = client.post(
        "/v1/audio/speech",
        json={
            "model": model_name,
            "input": "hello",
            "voice": "default",
            "stream": False,
            "response_format": "wav",
        },
    )
    assert speech_resp.status_code == 500
    assert speech_resp.json()["error"]["type"] == "server_error"
    assert "cuda out of memory" in speech_resp.json()["error"]["message"]


def test_speech_endpoint_rejects_invalid_request_with_openai_error() -> None:
    client = TestClient(create_app(SuccessfulSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "wav",
        },
    )

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "message": "stream=true requires response_format='pcm'",
            "type": "BadRequestError",
            "param": "response_format",
            "code": 400,
            "request_id": response.headers["x-request-id"],
        }
    }


def test_speech_endpoint_returns_binary_audio() -> None:
    speech_client = SuccessfulSpeechClient()
    client = TestClient(create_app(speech_client, model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "input": "hello",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert response.content == b"RIFF"
    assert response.headers["content-type"] == "audio/wav"
    assert speech_client.speech_requests[0].model == "tts"
    assert speech_client.speech_requests[0].metadata["tts_params"]["voice"] == "default"


@pytest.mark.parametrize("stream", [False, True])
def test_speech_endpoint_accepts_seedtts_reference_payload_without_voice(
    stream: bool,
) -> None:
    speech_client = SuccessfulSpeechClient()
    client = TestClient(create_app(speech_client, model_name="served-model"))
    ref_audio = base64.b64encode(b"RIFF").decode("ascii")

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "seedtts",
            "input": "hello",
            "ref_audio": f"data:audio/wav;base64,{ref_audio}",
            "ref_text": "reference transcript",
            "response_format": "pcm" if stream else "wav",
            "stream": stream,
        },
    )

    assert response.status_code == 200
    request = (
        speech_client.generate_requests[0]
        if stream
        else speech_client.speech_requests[0]
    )
    assert request.model == "seedtts"
    assert request.metadata["tts_params"]["voice"] == "default"


def test_speech_endpoint_accepts_sdk_shaped_binary_request() -> None:
    speech_client = SuccessfulSpeechClient()
    client = TestClient(create_app(speech_client, model_name="default-tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts-1",
            "voice": "alloy",
            "input": "hello from an SDK-shaped request",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    assert response.content == b"RIFF"
    assert response.headers["content-type"] == "audio/wav"
    assert (
        response.headers["content-disposition"] == 'attachment; filename="speech.wav"'
    )
    assert speech_client.speech_requests[0].model == "tts-1"
    assert speech_client.speech_requests[0].metadata["tts_params"]["voice"] == "alloy"


def test_speech_endpoint_rejects_invalid_json_with_openai_error() -> None:
    client = TestClient(create_app(SuccessfulSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        content=b"{",
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "BadRequestError"
    assert response.json()["error"]["code"] == 400


def test_speech_endpoint_stream_without_audio_returns_error() -> None:
    client = TestClient(create_app(EmptyStreamingSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "pcm",
        },
    )

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert "No audio output generated" in response.json()["error"]["message"]


def test_speech_endpoint_stream_empty_delta_is_not_success() -> None:
    client = TestClient(create_app(EmptyDeltaStreamingSpeechClient(), model_name="tts"))

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "tts",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "pcm",
        },
    )

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
    assert "No audio output generated" in response.json()["error"]["message"]


def test_admin_routes_forward_to_client() -> None:
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    info = client.get("/model_info")
    pause = client.post(
        "/pause_generation",
        json={"mode": "in_place", "stages": ["decode"], "timeout_s": 5},
    )
    update = client.post(
        "/update_weights_from_disk",
        json={
            "model_path": "/tmp/new-model",
            "load_format": "safetensors",
            "weight_version": "v2",
            "abort_all_requests": True,
        },
    )
    checksum = client.post("/weights_checker", json={"action": "checksum"})

    assert info.status_code == 200
    assert info.json()["weight_version"] == "v1"
    assert info.json()["model_path"] == "/tmp/current-model"
    assert info.json()["load_format"] == "safetensors"
    assert info.json()["stages"][0]["stage"] == "decode"
    assert pause.status_code == 200
    assert update.status_code == 200
    assert checksum.status_code == 200
    assert admin.calls == [
        ("model_info", {}, None, 30.0),
        ("pause_generation", {"mode": "in_place"}, ["decode"], 5),
        (
            "update_weights_from_disk",
            {
                "model_path": "/tmp/new-model",
                "load_format": "safetensors",
                "abort_all_requests": True,
                "weight_version": "v2",
                "is_async": False,
                "torch_empty_cache": False,
                "keep_pause": False,
                "recapture_cuda_graph": False,
                "token_step": 0,
                "flush_cache": True,
            },
            None,
            120.0,
        ),
        ("weights_checker", {"action": "checksum"}, None, 120.0),
    ]


def test_chat_stream_failure_closes_without_done_sentinel() -> None:
    chunks: list[str] = []
    client = _fault_client("qwen3-omni")
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        stream=True,
    )

    async def _drive() -> None:
        async for chunk in _chat_stream(
            client=client,
            gen_req=GenerateRequest(model="qwen3-omni", prompt="hello", stream=True),
            request_id="req-1",
            response_id="chatcmpl-req-1",
            created=0,
            model="qwen3-omni",
            req=req,
            audio_format="wav",
        ):
            chunks.append(chunk)

    with pytest.raises(RuntimeError, match="cuda out of memory"):
        asyncio.run(_drive())

    assert chunks
    assert all(chunk != "data: [DONE]\n\n" for chunk in chunks)


def test_chat_websocket_accepts_binary_media_then_commits() -> None:
    model = SuccessfulChatClient()
    raw_image = b"jpeg-frame"
    client = TestClient(create_app(model, model_name="qwen3-omni"))

    with client.websocket_connect("/v1/chat/completions/realtime") as socket:
        socket.send_json(
            {
                "type": "request.start",
                "contract_version": 2,
                "request_id": "request-1",
                "payload": {
                    "model": "qwen3-omni",
                    "messages": [{"role": "user", "content": "describe it"}],
                },
            }
        )
        assert socket.receive_json()["type"] == "request.ready"
        socket.send_json(
            {
                "type": "input.media",
                "request_id": "request-1",
                "media_id": "image-1",
                "kind": "image",
                "start_ms": 0,
                "end_ms": 100,
                "encoding": "image/jpeg",
                "checksum": "sha256:" + hashlib.sha256(raw_image).hexdigest(),
                "payload_bytes": len(raw_image),
                "evidence_role": "user_camera",
            }
        )
        socket.send_bytes(raw_image)
        assert socket.receive_json()["type"] == "input.media.ack"
        socket.send_json(
            {"type": "request.commit", "request_id": "request-1"}
        )
        completed = socket.receive_json()

    assert completed["type"] == "response.completed"
    assert completed["response"]["choices"][0]["message"]["content"] == "hello"
    assert model.requests
    assert model.requests[0].messages[-1].content[1] == {"type": "image"}
    assert model.requests[0].metadata["images"][0].startswith(
        "data:image/jpeg;base64,"
    )


@pytest.mark.parametrize("stream", [True, False])
def test_reply_terminal_summary_records_first_delivered_text(monkeypatch, stream) -> None:
    events = []
    monkeypatch.setenv("SGLANG_OMNI_MODEL_VERSION", "deployed-reply-v1")
    monkeypatch.setattr(
        "sglang_omni.serve.openai_api.emit_service_event",
        lambda *args, **fields: events.append((args, fields)),
    )
    client = TestClient(create_app(SuccessfulChatClient(), model_name="qwen3-omni"))
    with client.websocket_connect("/v1/chat/completions/realtime") as socket:
        socket.send_json({
            "type": "request.start", "contract_version": 2, "request_id": "reply-summary",
            "payload": {"messages": [{"role": "user", "content": "hello"}], "stream": stream},
        })
        assert socket.receive_json()["type"] == "request.ready"
        socket.send_json({"type": "request.commit", "request_id": "reply-summary"})
        while socket.receive_json()["type"] == "response.delta":
            pass

    summary, = [fields for (_, name), fields in events if name == "inference.completed"]
    assert summary["model_version"] == "deployed-reply-v1"
    assert summary["input_prepare_ms"] >= 0
    assert 0 <= summary["first_text_sent_ms"] <= summary["model_stream_and_send_ms"]


@pytest.mark.parametrize("stream", [False, True])
def test_reply_websocket_marks_its_logged_terminal_failure(monkeypatch, stream) -> None:
    events = []
    monkeypatch.setattr(
        "sglang_omni.serve.openai_api.emit_service_event",
        lambda *args, **fields: events.append((args, fields)),
    )
    client = TestClient(create_app(_fault_client("qwen3-omni"), model_name="qwen3-omni"))
    with client.websocket_connect("/v1/chat/completions/realtime") as socket:
        socket.send_json({
            "type": "request.start",
            "contract_version": 2,
            "request_id": "reply-fault",
            "payload": {
                "messages": [{"role": "user", "content": "hello"}],
                "stream": stream,
            },
        })
        assert socket.receive_json()["type"] == "request.ready"
        socket.send_json({"type": "request.commit", "request_id": "reply-fault"})
        if stream:
            message = socket.receive()
            while message["type"] == "websocket.send":
                assert json.loads(message["text"])["type"] == "response.delta"
                message = socket.receive()
            assert message["type"] == "websocket.close"
            assert message["code"] == 1011
            assert message["reason"] == REPLY_FAILURE_LOGGED_CLOSE_REASON
        else:
            error = socket.receive_json()
            assert error["code"] == "invalid_request"
            assert error["upstream_logged_failure"] is True
            assert socket.receive()["code"] == 4400
    terminal, = [fields for (_, name), fields in events if name == "inference.failed"]
    assert terminal["status"] == 500
    assert terminal["level"] == logging.ERROR


def test_chat_websocket_logs_final_model_input_without_binary_media(
    monkeypatch,
    caplog,
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_LOG_FULL_CHAT_INPUTS", "1")
    model = SuccessfulChatClient()
    raw_image = b"jpeg-frame-that-must-not-appear-in-text-logs"
    encoded_image = base64.b64encode(raw_image).decode("ascii")
    client = TestClient(create_app(model, model_name="qwen3-omni"))

    with caplog.at_level(logging.INFO, logger="sglang_omni.serve.openai_api"):
        with client.websocket_connect("/v1/chat/completions/realtime") as socket:
            socket.send_json(
                {
                    "type": "request.start",
                    "contract_version": 2,
                    "request_id": "request-log-input",
                    "payload": {
                        "model": "qwen3-omni",
                        "messages": [
                            {"role": "system", "content": "application contract"},
                            {"role": "user", "content": "完整用户输入"},
                        ],
                        "temperature": 0.6,
                        "top_p": 0.95,
                        "top_k": 20,
                    },
                }
            )
            assert socket.receive_json()["type"] == "request.ready"
            socket.send_json(
                {
                    "type": "input.media",
                    "request_id": "request-log-input",
                    "media_id": "image-log-1",
                    "kind": "image",
                    "start_ms": 0,
                    "end_ms": 100,
                    "encoding": "image/jpeg",
                    "checksum": "sha256:" + hashlib.sha256(raw_image).hexdigest(),
                    "payload_bytes": len(raw_image),
                    "evidence_role": "user_camera",
                }
            )
            socket.send_bytes(raw_image)
            assert socket.receive_json()["type"] == "input.media.ack"
            socket.send_json(
                {"type": "request.commit", "request_id": "request-log-input"}
            )
            model_input_event = socket.receive_json()
            assert model_input_event["type"] == "response.model_input"
            assert socket.receive_json()["type"] == "response.completed"

    message = next(
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("CHAT_MODEL_FULL_INPUT ")
    )
    logged = json.loads(message.removeprefix("CHAT_MODEL_FULL_INPUT "))
    assert logged["request_id"] == "request-log-input"
    assert logged["request"]["messages"] == [
        {"role": "system", "content": "application contract"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "完整用户输入"},
                {"type": "image"},
            ],
        },
    ]
    assert logged["request"]["sampling"]["temperature"] == 0.6
    assert logged["request"]["sampling"]["top_p"] == 0.95
    assert logged["request"]["sampling"]["top_k"] == 20
    assert logged["request"]["metadata"]["images"] == [
        {
            "data_uri_omitted": True,
            "media_type": "image/jpeg",
            "base64_characters": len(encoded_image),
        }
    ]
    assert logged["media"][0]["checksum"] == (
        "sha256:" + hashlib.sha256(raw_image).hexdigest()
    )
    assert model_input_event == {
        "type": "response.model_input",
        "request_id": "request-log-input",
        "model_input": logged,
    }
    assert encoded_image not in message


def test_chat_websocket_streams_output_deltas() -> None:
    model = SuccessfulChatClient()
    client = TestClient(create_app(model, model_name="qwen3-omni"))

    with client.websocket_connect("/v1/chat/completions/realtime") as socket:
        socket.send_json(
            {
                "type": "request.start",
                "contract_version": 2,
                "request_id": "request-stream",
                "payload": {
                    "model": "qwen3-omni",
                    "messages": [{"role": "user", "content": "say hello"}],
                    "stream": True,
                },
            }
        )
        assert socket.receive_json()["type"] == "request.ready"
        socket.send_json(
            {"type": "request.commit", "request_id": "request-stream"}
        )
        events = [socket.receive_json() for _ in range(4)]

    assert [event["type"] for event in events] == [
        "response.delta",
        "response.delta",
        "response.delta",
        "response.completed",
    ]
    assert events[0]["response"]["choices"][0]["delta"]["content"] == "你"
    assert events[1]["response"]["choices"][0]["delta"]["content"] == "好"
    assert events[2]["response"]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("cancel_task", [False, True])
def test_reply_websocket_archives_only_sent_deltas_on_cancellation(
    tmp_path: Path, monkeypatch, cancel_task: bool
) -> None:
    request_id = "request-partial-reply"
    aborted = []

    class PartialChatClient(SuccessfulChatClient):
        async def abort(self, request_id: str) -> None:
            aborted.append(request_id)

    recorder = ModelIORecorder(tmp_path)
    monkeypatch.setattr("sglang_omni.serve.openai_api.get_model_io_recorder", lambda _: recorder)

    async def run() -> None:
        app = create_app(PartialChatClient(), model_name="qwen3-omni")
        second_send_started = asyncio.Event()
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "websocket.connect"})
        for event in (
            {
                "type": "request.start",
                "contract_version": 2,
                "request_id": request_id,
                "payload": {
                    "messages": [{"role": "user", "content": "say hello"}],
                    "stream": True,
                },
            },
            {"type": "request.commit", "request_id": request_id},
        ):
            incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(event)})

        async def send(message: dict[str, Any]) -> None:
            if message["type"] != "websocket.send":
                return
            event = json.loads(message["text"])
            if event["type"] == "response.delta":
                choice = event["response"]["choices"][0]
                if choice["delta"].get("content") == "好":
                    second_send_started.set()
                    await asyncio.Future()

        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "scheme": "ws",
            "path": "/v1/chat/completions/realtime",
            "root_path": "",
            "query_string": b"",
            "headers": [],
            "subprotocols": [],
            "client": ("testclient", 50000),
            "server": ("testserver", 80),
        }
        task = asyncio.create_task(app(scope, incoming.get, send))
        await asyncio.wait_for(second_send_started.wait(), 2)
        if cancel_task:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        else:
            incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})
            await asyncio.wait_for(task, 2)

    try:
        asyncio.run(run())
    finally:
        assert recorder.close()
    assert aborted == [request_id]
    manifest_path, = tmp_path.rglob("manifest.json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "cancelled"
    assert manifest["provider_request_id"] == request_id
    result = json.loads((manifest_path.parent / "output/result.json").read_text())
    assert result["error_type"] == ("CancelledError" if cancel_task else "WebSocketDisconnect")
    assert result["stream"] is True
    assert [event["choices"][0]["delta"]["content"] for event in result["events"]] == ["你"]


def test_chat_asgi_send_failure_aborts_backend_and_cleans_state() -> None:
    async def _run() -> None:
        client, coordinator, control_plane = _streaming_client()
        request_id = "req-asgi-disconnect"
        request = ChatCompletionRequest(
            model="qwen3-omni",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        response = _ClosableStreamingResponse(
            _chat_stream(
                client=client,
                gen_req=GenerateRequest(
                    model="qwen3-omni", prompt="hello", stream=True
                ),
                request_id=request_id,
                response_id=f"chatcmpl-{request_id}",
                created=0,
                model="qwen3-omni",
                req=request,
                audio_format="wav",
            ),
            media_type="text/event-stream",
        )

        body_ready = asyncio.Event()

        async def send(message: dict[str, Any]) -> None:
            if message["type"] != "http.response.body":
                return
            body_ready.set()
            raise RuntimeError("client vanished during body send")

        async def receive() -> dict[str, Any]:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        scope = _http_scope(path="/v1/chat/completions", spec_version="2.4")
        response_task = asyncio.create_task(response(scope, receive, send))
        for _ in range(100):
            if request_id in coordinator._stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )

        await body_ready.wait()
        with pytest.raises(RuntimeError, match="client vanished during body send"):
            await response_task
        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator._requests
        assert request_id not in coordinator._stream_queues
        assert request_id not in coordinator._completion_futures

    asyncio.run(_run())


def test_chat_asgi_receive_disconnect_aborts_backend_and_cleans_state() -> None:
    async def _run() -> None:
        blocking_control_plane = _BlockingAbortControlPlane()
        client, coordinator, control_plane = _streaming_client(blocking_control_plane)
        request_id = "req-asgi-receive-disconnect"
        request = ChatCompletionRequest(
            model="qwen3-omni",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        response = _ClosableStreamingResponse(
            _chat_stream(
                client=client,
                gen_req=GenerateRequest(
                    model="qwen3-omni", prompt="hello", stream=True
                ),
                request_id=request_id,
                response_id=f"chatcmpl-{request_id}",
                created=0,
                model="qwen3-omni",
                req=request,
                audio_format="wav",
            ),
            media_type="text/event-stream",
        )

        first_body_sent = asyncio.Event()
        disconnected = asyncio.Event()

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.body" and message.get("body"):
                first_body_sent.set()

        async def receive() -> dict[str, Any]:
            await disconnected.wait()
            return {"type": "http.disconnect"}

        response_task = asyncio.create_task(
            response(
                _http_scope(
                    path="/v1/chat/completions",
                    spec_version="2.3",
                ),
                receive,
                send,
            )
        )
        for _ in range(100):
            if request_id in coordinator._stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )

        await first_body_sent.wait()
        disconnected.set()
        await blocking_control_plane.abort_started.wait()
        await asyncio.wait_for(response_task, timeout=1)

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert blocking_control_plane.abort_cancelled is False
        abort_task = coordinator._abort_tasks[request_id]
        assert request_id in coordinator._requests
        assert request_id not in coordinator._stream_queues
        assert request_id not in coordinator._completion_futures

        blocking_control_plane.release_abort.set()
        assert await asyncio.wait_for(asyncio.shield(abort_task), timeout=1) is True
        await asyncio.sleep(0)

        assert request_id not in coordinator._requests
        assert request_id not in coordinator._stream_queues
        assert request_id not in coordinator._completion_futures
        assert request_id not in coordinator._abort_tasks

    asyncio.run(_run())


def test_chat_asgi_task_cancellation_aborts_backend_and_stays_cancelled() -> None:
    async def _run() -> None:
        client, coordinator, control_plane = _streaming_client()
        request_id = "req-asgi-cancelled"
        request = ChatCompletionRequest(
            model="qwen3-omni",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        response = _ClosableStreamingResponse(
            _chat_stream(
                client=client,
                gen_req=GenerateRequest(
                    model="qwen3-omni", prompt="hello", stream=True
                ),
                request_id=request_id,
                response_id=f"chatcmpl-{request_id}",
                created=0,
                model="qwen3-omni",
                req=request,
                audio_format="wav",
            ),
            media_type="text/event-stream",
        )

        async def send(_message: dict[str, Any]) -> None:
            return

        async def receive() -> dict[str, Any]:
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        response_task = asyncio.create_task(
            response(
                _http_scope(
                    path="/v1/chat/completions",
                    spec_version="2.4",
                ),
                receive,
                send,
            )
        )
        for _ in range(100):
            if request_id in coordinator._stream_queues:
                break
            await asyncio.sleep(0)

        response_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response_task

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator._requests
        assert request_id not in coordinator._stream_queues
        assert request_id not in coordinator._completion_futures

    asyncio.run(_run())


def test_client_completion_stream_close_reaches_coordinator_owner() -> None:
    async def _run() -> None:
        client, coordinator, control_plane = _streaming_client()
        request_id = "req-client-close"
        stream = client.completion_stream(
            GenerateRequest(model="qwen3-omni", prompt="hello", stream=True),
            request_id=request_id,
        )
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if request_id in coordinator._stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )
        await first_chunk
        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator._requests
        assert request_id not in coordinator._stream_queues
        assert request_id not in coordinator._completion_futures

    asyncio.run(_run())


def test_transcription_stream_close_reaches_coordinator_owner() -> None:
    async def _run() -> None:
        client, coordinator, control_plane = _streaming_client()
        request_id = "req-transcription-close"
        stream = _transcription_stream(
            client.generate(
                GenerateRequest(model="whisper", prompt="hello", stream=True),
                request_id=request_id,
            ),
            first_chunk=None,
            request_id=request_id,
            adapter=_IdentityTranscriptionAdapter(),
            duration_s=1.0,
        )
        first_event = asyncio.create_task(anext(stream))
        for _ in range(100):
            if request_id in coordinator._stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id=request_id,
                from_stage="decode",
                chunk={"text": "hello", "modality": "text"},
                modality="text",
            )
        )
        await first_event
        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == [request_id]
        assert request_id not in coordinator._requests
        assert request_id not in coordinator._stream_queues
        assert request_id not in coordinator._completion_futures

    asyncio.run(_run())


def test_chat_request_omits_explicit_params_when_sampling_omitted() -> None:
    req = ChatCompletionRequest(
        model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        messages=[{"role": "user", "content": "hello"}],
    )

    gen_req = _build_chat_generate_request(req)

    assert gen_req.sampling.temperature == 1.0
    assert gen_req.sampling.top_p == 1.0
    assert gen_req.sampling.top_k == -1
    assert EXPLICIT_GENERATION_PARAMS_KEY not in gen_req.metadata


def test_chat_request_propagates_internal_session_cache_owner() -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        session_instance_id="session-1",
    )

    gen_req = _build_chat_generate_request(req)

    assert gen_req.metadata["session_instance_id"] == "session-1"


def test_chat_request_leaves_runtime_reply_policy_opt_in() -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
    )

    gen_req = _build_chat_generate_request(req)

    assert [(item.role, item.content) for item in gen_req.messages] == [
        ("user", "hello")
    ]
    assert "runtime_prompt_profile" not in gen_req.metadata




def test_chat_request_preserves_explicit_default_sampling_values() -> None:
    req = ChatCompletionRequest(
        model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        messages=[{"role": "user", "content": "hello"}],
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
    )

    gen_req = _build_chat_generate_request(req)

    assert gen_req.sampling.temperature == 1.0
    assert gen_req.sampling.top_p == 1.0
    assert gen_req.sampling.top_k == -1
    assert gen_req.metadata[EXPLICIT_GENERATION_PARAMS_KEY] == [
        "temperature",
        "top_k",
        "top_p",
    ]


def test_chat_request_does_not_mark_null_sampling_params_explicit() -> None:
    req = ChatCompletionRequest(
        model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        messages=[{"role": "user", "content": "hello"}],
        temperature=None,
        top_p=None,
        top_k=None,
    )

    gen_req = _build_chat_generate_request(req)

    assert gen_req.sampling.temperature == 1.0
    assert gen_req.sampling.top_p == 1.0
    assert gen_req.sampling.top_k == -1
    assert EXPLICIT_GENERATION_PARAMS_KEY not in gen_req.metadata


def test_chat_request_propagates_compact_reply_grammar() -> None:
    grammar = r"(1[NBEA]\n[\s\S]+|0[BEA]\n?)"
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}], regex=grammar,
    )
    generated = _build_chat_generate_request(request)
    assert generated.sampling.to_dict()["regex"] == grammar
    assert generated.sampling.json_schema is None


def test_chat_request_rejects_conflicting_output_grammars() -> None:
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}], regex="1N",
        response_format={"type": "json_object"},
    )
    with pytest.raises(ValueError, match="cannot both constrain"):
        _build_chat_generate_request(request)


def test_chat_request_propagates_strict_json_schema_to_sampling() -> None:
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "strict": True,
                "schema": schema,
            },
        },
    )

    gen_req = _build_chat_generate_request(req)

    assert json.loads(gen_req.sampling.json_schema) == schema
    assert (
        gen_req.sampling.to_dict()["json_schema"]
        == gen_req.sampling.json_schema
    )


def test_chat_request_rejects_unsupported_response_format() -> None:
    req = ChatCompletionRequest(
        model="qwen3-omni",
        messages=[{"role": "user", "content": "hello"}],
        response_format={"type": "text"},
    )

    with pytest.raises(ValueError, match="unsupported response_format"):
        _build_chat_generate_request(req)


def test_speech_stream_defaults_to_raw_pcm() -> None:
    client = TestClient(
        create_app(SuccessfulSpeechClient(), model_name="higgs-audio-v2")
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "higgs-audio-v2",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "pcm",
        },
    )

    expected = encode_pcm([0.0, 0.1, -0.1, 0.0], sample_rate=24000)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/pcm")
    assert response.headers["x-sample-rate"] == "24000"
    assert response.headers["x-channels"] == "1"
    assert response.headers["x-bit-depth"] == "16"
    assert response.content == expected


def test_speech_stream_headers_use_chunk_sample_rate() -> None:
    client = TestClient(
        create_app(SuccessfulSpeechClient(sample_rate=44100), model_name="s2-pro")
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "s2-pro",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "pcm",
        },
    )

    expected = encode_pcm([0.0, 0.1, -0.1, 0.0], sample_rate=44100)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/pcm")
    assert response.headers["x-sample-rate"] == "44100"
    assert response.headers["x-channels"] == "1"
    assert response.headers["x-bit-depth"] == "16"
    assert response.content == expected


def test_raw_pcm_response_close_aborts_inner_speech_stream() -> None:
    async def _drive() -> None:
        client = PrefetchedBlockingStreamingSpeechClient()
        response = await _speech_audio_response(
            request=ConnectedRequest(),
            client=client,
            gen_req=GenerateRequest(model="s2-pro", prompt="hello", stream=True),
            request_id="req-1",
            speed=1.0,
        )
        body = response.body_iterator
        assert await anext(body) == encode_pcm([0.0, 0.1, -0.1, 0.0], 24000)
        await body.aclose()
        assert client.aborted == ["req-1"]

    asyncio.run(_drive())


def test_raw_pcm_response_disconnect_before_first_chunk_aborts_request() -> None:
    async def _drive() -> None:
        client = BlockingFirstAudioStreamingSpeechClient()
        request = DisconnectingRequest()
        task = asyncio.create_task(
            _speech_audio_response(
                request=request,
                client=client,
                gen_req=GenerateRequest(model="s2-pro", prompt="hello", stream=True),
                request_id="req-1",
                speed=1.0,
            )
        )
        await client.started.wait()
        request.disconnected.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.aborted == ["req-1"]

    asyncio.run(_drive())


def test_speech_stream_rejects_non_pcm_response_format() -> None:
    client = TestClient(
        create_app(SuccessfulSpeechClient(), model_name="higgs-audio-v2")
    )

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "higgs-audio-v2",
            "input": "hello",
            "voice": "default",
            "stream": True,
            "response_format": "wav",
        },
    )

    assert 400 <= response.status_code < 500
    assert "response_format" in response.text
    assert "pcm" in response.text.lower()


def test_speech_request_carries_initial_codec_chunk_frames() -> None:
    req = CreateSpeechRequest(
        input="hello",
        stream=True,
        response_format="pcm",
        initial_codec_chunk_frames=4,
    )

    gen_req = SpeechRequestValidator(
        default_model="higgs-audio-v2"
    ).build_generate_request(req)

    assert gen_req.extra_params["initial_codec_chunk_frames"] == 4


def test_raw_pcm_speech_request_defers_initial_chunk_to_model() -> None:
    req = CreateSpeechRequest(
        input="hello",
        stream=True,
        response_format="pcm",
    )

    gen_req = SpeechRequestValidator(
        default_model="higgs-audio-v2"
    ).build_generate_request(req)

    assert "initial_codec_chunk_frames" not in gen_req.extra_params


def test_raw_pcm_speech_request_respects_explicit_initial_zero() -> None:
    req = CreateSpeechRequest(
        input="hello",
        stream=True,
        response_format="pcm",
        initial_codec_chunk_frames=0,
    )

    gen_req = SpeechRequestValidator(
        default_model="higgs-audio-v2"
    ).build_generate_request(req)

    assert gen_req.extra_params["initial_codec_chunk_frames"] == 0


def test_speech_response_disconnect_aborts_active_request() -> None:
    async def _drive() -> None:
        client = BlockingNonStreamingSpeechClient()
        request = DisconnectingRequest()
        task = asyncio.create_task(
            _await_speech_response(
                request=request,
                client=client,
                gen_req=GenerateRequest(model="s2-pro", prompt="hello"),
                request_id="req-1",
                response_format="wav",
                speed=1.0,
            )
        )
        await client.started.wait()
        request.disconnected.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert client.aborted == ["req-1"]

    asyncio.run(_drive())


def test_speech_response_returns_when_disconnect_poll_is_false() -> None:
    async def _drive() -> None:
        result = await _await_speech_response(
            request=ConnectedRequest(),
            client=SuccessfulSpeechClient(),
            gen_req=GenerateRequest(model="s2-pro", prompt="hello"),
            request_id="req-1",
            response_format="wav",
            speed=1.0,
        )
        assert result.audio_bytes == b"RIFF"

    asyncio.run(_drive())


def test_speech_request_records_explicit_generation_params() -> None:
    req = CreateSpeechRequest(
        input="hello",
        temperature=0.8,
        top_k=30,
        seed=123,
    )

    gen_req = SpeechRequestValidator(default_model="qwen3-tts").build_generate_request(
        req
    )

    assert gen_req.sampling.temperature == 0.8
    assert gen_req.sampling.top_k == 30
    assert gen_req.sampling.seed == 123
    assert gen_req.metadata["tts_params"]["explicit_generation_params"] == [
        "seed",
        "temperature",
        "top_k",
    ]


def test_speech_request_passes_streaming_control_fields() -> None:
    req = CreateSpeechRequest(
        input="hello",
        initial_codec_chunk_frames=8,
        x_vector_only_mode=True,
        response_format="pcm",
        stream=True,
    )

    gen_req = SpeechRequestValidator(default_model="qwen3-tts").build_generate_request(
        req
    )
    tts_params = gen_req.metadata["tts_params"]

    assert tts_params["initial_codec_chunk_frames"] == 8
    assert tts_params["x_vector_only_mode"] is True
    assert tts_params["response_format"] == "pcm"
    assert gen_req.extra_params == {"initial_codec_chunk_frames": 8}


def test_transcription_request_builds_asr_generate_request() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="openai/whisper-large-v3",
        language="en",
        prompt=None,
        temperature=None,
    )

    assert gen_req.model == "openai/whisper-large-v3"
    assert gen_req.prompt == {
        "audio_bytes": b"RIFF",
        "filename": "sample.wav",
        "content_type": "audio/wav",
    }
    assert gen_req.extra_params == {
        "task": "transcribe",
        "language": "en",
    }
    assert gen_req.sampling.temperature == 0.0
    omni_req = Client._build_omni_request(gen_req)
    assert omni_req.params["temperature"] == 0.0
    assert gen_req.metadata == {"task": "asr"}
    assert gen_req.output_modalities == ["text"]
    assert gen_req.stream is False


def test_transcription_request_passes_explicit_temperature() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="openai/whisper-large-v3",
        language="en",
        prompt=None,
        temperature=0.7,
    )

    assert gen_req.sampling.temperature == 0.7
    assert gen_req.metadata[EXPLICIT_GENERATION_PARAMS_KEY] == ["temperature"]
    omni_req = Client._build_omni_request(gen_req)
    assert omni_req.params["temperature"] == 0.7


def test_transcription_request_passes_explicit_max_new_tokens() -> None:
    gen_req = build_transcription_generate_request(
        audio_bytes=b"RIFF",
        filename="sample.wav",
        content_type="audio/wav",
        model="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        language="en",
        prompt=None,
        temperature=None,
        max_new_tokens=4096,
    )

    assert gen_req.model == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert gen_req.sampling.max_new_tokens == 4096
    assert gen_req.metadata[EXPLICIT_GENERATION_PARAMS_KEY] == ["max_new_tokens"]
    omni_req = Client._build_omni_request(gen_req)
    assert omni_req.params["max_new_tokens"] == 4096


def test_transcription_endpoint_returns_text_json() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(transcription_client, model_name="openai/whisper-large-v3")
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "openai/whisper-large-v3", "language": "en"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.model == "openai/whisper-large-v3"
    assert request.prompt["filename"] == "sample.wav"
    assert request.extra_params["language"] == "en"


def test_transcription_endpoint_maps_bad_request_error_to_400() -> None:

    bad_request_error = (
        "Fun-ASR accepts audio up to 30.0 seconds because its official "
        "VAD segment limit is 30 seconds; split longer audio before inference."
    )
    client = TestClient(
        create_app(
            _fault_client("qwen3-omni", error=bad_request_error),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "accepts audio up to" in response.json()["detail"]


def test_transcription_endpoint_maps_max_new_tokens_error_to_400() -> None:
    bad_request_error = "max_new_tokens must be between 1 and 200, got 65536"
    client = TestClient(
        create_app(
            _fault_client("qwen3-omni", error=bad_request_error),
            model_name="qwen3-omni",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "qwen3-omni"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "max_new_tokens must be" in response.json()["detail"]


def test_transcription_endpoint_passes_explicit_max_new_tokens() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "max_new_tokens": "4096",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.model == "OpenMOSS-Team/MOSS-Transcribe-Diarize"
    assert request.sampling.max_new_tokens == 4096
    assert request.metadata[EXPLICIT_GENERATION_PARAMS_KEY] == ["max_new_tokens"]


def test_transcription_endpoint_maps_input_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Input length (140000 tokens) exceeds the maximum allowed length "
        "(131071 tokens). Use a shorter input or enable --allow-auto-truncate."
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "exceeds the maximum allowed length" in response.json()["detail"]


def test_transcription_endpoint_maps_runtime_input_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Input length (140000 tokens) exceeds the maximum allowed length "
        "(131071 tokens).",
        exc_type=RuntimeError,
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400


def test_transcription_endpoint_maps_processor_max_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Prompt/audio sequence exceeds max_length=132096"
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "exceeds max_length" in response.json()["detail"]


def test_transcription_endpoint_keeps_500_for_server_errors() -> None:
    transcription_client = FailingTranscriptionClient("scheduler worker crashed")
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 500


def test_transcription_stream_emits_delta_done_and_sentinel() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "stream": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    first_delta = body.index('"transcript.text.delta"')
    done_index = body.index('"transcript.text.done"')
    sentinel_index = body.index("data: [DONE]")
    assert first_delta < done_index < sentinel_index
    assert '"delta":"hello "' in body
    assert '"delta":"world"' in body
    assert '"text":"hello world"' in body


def test_transcription_stream_maps_input_length_error_to_400() -> None:
    transcription_client = FailingTranscriptionClient(
        "Input length (140000 tokens) exceeds the maximum allowed length "
        "(131071 tokens).",
        exc_type=RuntimeError,
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "stream": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 400
    assert "exceeds the maximum allowed length" in response.json()["detail"]


def test_transcription_first_chunk_disconnect_aborts_backend() -> None:
    async def _drive() -> None:
        aborts: list[str] = []
        stream_closed = asyncio.Event()

        class _AbortRecordingClient:
            async def abort(self, request_id: str) -> None:
                aborts.append(request_id)

        async def _never_first_chunk():
            try:
                await asyncio.Event().wait()
            finally:
                stream_closed.set()
            yield  # unreachable, makes this an async generator

        request = DisconnectingRequest()
        request.disconnected.set()
        with pytest.raises(asyncio.CancelledError):
            await _first_transcription_chunk(
                request,
                _AbortRecordingClient(),
                _never_first_chunk(),
                "transcription-1",
            )
        assert aborts == ["transcription-1"]
        assert stream_closed.is_set()

    asyncio.run(_drive())


def test_transcription_stream_keeps_500_for_server_errors() -> None:
    transcription_client = FailingTranscriptionClient(
        "scheduler worker crashed",
        exc_type=RuntimeError,
    )
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={
            "model": "OpenMOSS-Team/MOSS-Transcribe-Diarize",
            "stream": "true",
        },
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 500


def test_transcription_endpoint_uses_openai_temperature_default() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(transcription_client, model_name="openai/whisper-large-v3")
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "openai/whisper-large-v3"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.sampling.temperature == 0.0
    assert EXPLICIT_GENERATION_PARAMS_KEY not in request.metadata


def test_transcription_endpoint_marks_mtd_request_for_model_sampling_defaults() -> None:
    transcription_client = SuccessfulTranscriptionClient()
    client = TestClient(
        create_app(
            transcription_client,
            model_name="OpenMOSS-Team/MOSS-Transcribe-Diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "OpenMOSS-Team/MOSS-Transcribe-Diarize"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    assert transcription_client.requests
    request = transcription_client.requests[0]
    assert request.sampling.temperature == 0.0
    assert EXPLICIT_GENERATION_PARAMS_KEY not in request.metadata


class DiarizationTranscriptionClient:
    """Stub returning MOSS-style diarized markup for verbose_json tests."""

    async def completion(self, request, *, request_id, audio_format="wav"):
        from sglang_omni.client.types import CompletionResult

        del request, request_id, audio_format
        return CompletionResult(
            request_id="transcription-1",
            text="[0.00][S01] hello there.[1.20][1.30][S02] bye.[3.00]",
        )


def test_transcription_verbose_json_returns_diarized_segments() -> None:
    client = TestClient(
        create_app(
            DiarizationTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "verbose_json"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["task"] == "transcribe"
    assert [(s["id"], s["start"], s["end"], s["text"]) for s in body["segments"]] == [
        (0, 0.0, 1.2, "[S01]hello there."),
        (1, 1.3, 3.0, "[S02]bye."),
    ]


def test_transcription_verbose_json_falls_back_for_plain_text() -> None:
    client = TestClient(
        create_app(
            SuccessfulTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "verbose_json"},
        files={"file": ("sample.wav", b"RIFF", "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["segments"]) == 1
    assert body["segments"][0]["text"] == "[S01]hello world"


def _wav_bytes(duration_s: float, sample_rate: int = 16000) -> bytes:
    import io

    import numpy as np
    import soundfile as sf

    samples = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV")
    return buf.getvalue()


def test_transcription_probes_duration_from_real_wav() -> None:
    client = TestClient(
        create_app(
            DiarizationTranscriptionClient(),
            model_name="moss-transcribe-diarize",
            architectures=["MossTranscribeDiarizeForConditionalGeneration"],
        )
    )

    response = client.post(
        "/v1/audio/transcriptions",
        data={"model": "moss-transcribe-diarize", "response_format": "verbose_json"},
        files={"file": ("sample.wav", _wav_bytes(3.5), "audio/wav")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["usage"] == {"type": "duration", "seconds": 4}


def test_speech_request_passes_moss_token_count() -> None:
    req = CreateSpeechRequest(input="hello", token_count=180)

    gen_req = SpeechRequestValidator(default_model="moss-tts").build_generate_request(
        req
    )

    assert gen_req.metadata["tts_params"]["token_count"] == 180


# ---------------------------------------------------------------------------
# Admin auth tests
# ---------------------------------------------------------------------------

_ADMIN_PATHS_THAT_NEED_AUTH = [
    ("GET", "/model_info"),
    ("POST", "/model_info"),
    ("POST", "/pause_generation"),
    ("POST", "/continue_generation"),
    ("POST", "/update_weights_from_disk"),
    ("POST", "/update_weights_from_tensor"),
    ("POST", "/update_weights_from_distributed"),
    ("POST", "/init_weights_update_group"),
    ("POST", "/destroy_weights_update_group"),
    ("GET", "/weights_checker"),
    ("POST", "/weights_checker"),
]

_ADMIN_API_KEY = "secret-key"


def _admin_headers(
    key: str = _ADMIN_API_KEY,
    *,
    scheme: str = "Bearer",
) -> dict[str, str]:
    return {"Authorization": f"{scheme} {key}"}


def test_admin_routes_open_when_no_key_configured() -> None:
    """Without a key, all admin routes are accessible with no auth header."""
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    resp = client.get("/model_info")
    assert resp.status_code == 200

    resp = client.post("/pause_generation", json={})
    assert resp.status_code == 200


def test_admin_routes_require_bearer_token_when_key_configured() -> None:
    """When admin_api_key is set, requests without the header are rejected."""
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=_ADMIN_API_KEY)
    )

    for method, path in _ADMIN_PATHS_THAT_NEED_AUTH:
        resp = client.request(method, path, json={})
        assert (
            resp.status_code == 401
        ), f"{method} {path} should be 401, got {resp.status_code}"
        assert "WWW-Authenticate" in resp.headers


def test_admin_routes_reject_wrong_bearer_token() -> None:
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=_ADMIN_API_KEY)
    )

    for method, path in _ADMIN_PATHS_THAT_NEED_AUTH:
        resp = client.request(
            method, path, json={}, headers=_admin_headers("wrong-key")
        )
        assert (
            resp.status_code == 403
        ), f"{method} {path} should be 403, got {resp.status_code}"


def test_admin_routes_accept_correct_bearer_token() -> None:
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=_ADMIN_API_KEY)
    )

    resp = client.get("/model_info", headers=_admin_headers(scheme="bearer"))
    assert resp.status_code == 200

    resp = client.post(
        "/pause_generation",
        json={},
        headers=_admin_headers(),
    )
    assert resp.status_code == 200


def test_admin_routes_env_key_is_used_when_no_explicit_key(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_OMNI_ADMIN_KEY", "env-key")
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    resp = client.get("/model_info")
    assert resp.status_code == 401

    resp = client.get("/model_info", headers=_admin_headers("env-key"))
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Stub endpoint 501 tests
# ---------------------------------------------------------------------------


def test_unimplemented_tensor_weight_update_returns_501() -> None:
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    resp = client.post("/update_weights_from_tensor", json={})
    assert resp.status_code == 501
    assert resp.json()["error"]["code"] == "not_implemented"
    assert "update_weights_from_disk" in resp.json()["error"]["message"]


def test_distributed_weight_update_routes_forward_to_client() -> None:
    admin = AdminClient()
    client = TestClient(create_app(admin, model_name="qwen3-omni"))

    init = client.post(
        "/init_weights_update_group",
        json={
            "master_address": "10.0.0.1",
            "master_port": 12355,
            "world_size": 2,
            "rank_offset": 1,
            "stages": ["talker"],
            "timeout_s": 0,
        },
    )
    update = client.post(
        "/update_weights_from_distributed",
        json={
            "names": ["w.0"],
            "dtypes": ["bfloat16"],
            "shapes": [[2, 2]],
            "group_name": "weight_update_group",
            "weight_version": "v2",
            "timeout_s": 0,
        },
    )
    destroy = client.post(
        "/destroy_weights_update_group",
        json={
            "group_name": "weight_update_group",
            "stages": ["talker"],
            "timeout_s": 0,
        },
    )

    assert init.status_code == 200
    assert update.status_code == 200
    assert destroy.status_code == 200
    assert admin.calls == [
        (
            "init_weights_update_group",
            {
                "master_address": "10.0.0.1",
                "master_port": 12355,
                "world_size": 2,
                "rank_offset": 1,
                "group_name": "weight_update_group",
                "backend": "nccl",
            },
            ["talker"],
            0,
        ),
        (
            "update_weights_from_distributed",
            {
                "names": ["w.0"],
                "dtypes": ["bfloat16"],
                "shapes": [[2, 2]],
                "group_name": "weight_update_group",
                "flush_cache": True,
                "abort_all_requests": False,
                "weight_version": "v2",
                "torch_empty_cache": False,
            },
            None,
            0,
        ),
        (
            "destroy_weights_update_group",
            {"group_name": "weight_update_group"},
            ["talker"],
            0,
        ),
    ]


def test_stub_endpoint_checks_auth_before_501() -> None:
    """Auth check fires before the tensor stub 501 body."""
    admin = AdminClient()
    client = TestClient(
        create_app(admin, model_name="qwen3-omni", admin_api_key=_ADMIN_API_KEY)
    )

    resp = client.post("/update_weights_from_tensor", json={})
    assert resp.status_code == 401


@pytest.mark.parametrize("role", ["committed_reply", "speculative_reply", "tool_transition"])
def test_reply_workload_class_reaches_the_runtime_admission(role):
    request = ChatCompletionRequest(
        model="qwen3-omni", messages=[{"role": "user", "content": "hi"}],
        runtime_workload_class=role,
    )
    generated = _build_chat_generate_request(request)
    assert generated.metadata["runtime_workload_class"] == role
    assert "runtime_workload_class" not in request.model_dump()


def test_unknown_reply_workload_class_is_rejected():
    with pytest.raises(ValueError):
        ChatCompletionRequest(
            model="qwen3-omni", messages=[{"role": "user", "content": "hi"}],
            runtime_workload_class="unregistered_workload",
        )
