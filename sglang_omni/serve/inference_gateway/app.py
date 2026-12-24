"""Multiplex model stages over one session WebSocket and one media registry."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

import websockets
from fastapi import FastAPI, WebSocket
from starlette.websockets import WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, WebSocketException

from sglang_omni.serve.runtime_monitor import GatewayWorkload
from sglang_omni.serve.streaming_request import (
    ACTION_RECALL_DECISION_MODE,
    REPLY_FAILURE_LOGGED_CLOSE_REASON,
)
from sglang_omni.serve.history_audio_wire import (
    HISTORY_HEADER,
    MAX_REPLY_HISTORY_AUDIO_BYTES,
    history_frame,
    receive_gateway_frame,
)
from sglang_omni.serve.inference_gateway.speech_synthesis import (
    GatewaySpeechConfig,
    GatewaySpeechError,
    GatewaySpeechSynthesizer,
)
from sglang_omni.serve.route_report import route_report
from sglang_omni.serve.http_request_logs import install_framex_http_logging
from sglang_omni.serve.embedded_tts import (
    EmbeddedTTSConfig,
    EmbeddedTTSConnection,
    EmbeddedTTSError,
)
from sglang_omni.utils.framex_service_logs import (
    adopt_request_id,
    bind_service_log_context,
    correlation_id_or_digest,
    emit_service_event,
    new_request_id,
    valid_correlation_id,
)


logger = logging.getLogger(__name__)
_REPLY_TEXT_INTERVAL = 0.010
_STAGES = frozenset({"classifier", "brain", "reply", "body", "expression"})
_EVIDENCE_ROLES = frozenset({"user_audio", "user_camera", "avatar_state"})
_EXPECTED_CANCEL_REASONS = frozenset(
    {"agent_requested", "session_closed", "peer_disconnected"}
)


class UpstreamStageError(RuntimeError):
    """An upstream protocol error is a failed operation, not a completed socket."""
    def __init__(self, code: str, detail: str, *, upstream_logged_failure: bool = False):
        super().__init__(detail)
        self.code = code
        self.retryable = code in {"overloaded", "timeout"}
        self.status = (
            500 if upstream_logged_failure
            else {"invalid_request": 422, "overloaded": 429, "timeout": 504}.get(code, 502)
        )
        self.upstream_logged_failure = upstream_logged_failure


@dataclass(frozen=True)
class UpstreamStage:
    url: str
    authorization: str = ""

    def __post_init__(self) -> None:
        if not self.url.startswith(("ws://", "wss://")):
            raise ValueError("gateway upstream URL must be ws:// or wss://")


@dataclass(frozen=True)
class InferenceGatewayConfig:
    stages: dict[str, UpstreamStage]
    reply_speech: GatewaySpeechConfig | None = None
    reply_streaming_speech: EmbeddedTTSConfig | None = None
    request_timeout_seconds: float = 60.0
    receive_idle_timeout_seconds: float = 30.0
    max_media_items: int = 64
    max_media_bytes: int = 128 * 1024 * 1024
    max_item_bytes: int = 32 * 1024 * 1024
    max_session_speculative_audio_bytes: int = 64 * 1024 * 1024
    adaptive_plain_reply_speech: bool = False
    plain_reply_segment_max_chars: int = 120
    plain_reply_segment_max_delay_ms: float = 160.0
    prompt_debug_token: str = field(default="", repr=False)
    reply_history_audio_bytes: int = MAX_REPLY_HISTORY_AUDIO_BYTES

    def __post_init__(self) -> None:
        if not 0 <= self.reply_history_audio_bytes <= MAX_REPLY_HISTORY_AUDIO_BYTES:
            raise ValueError("invalid Reply history window")
        if self.stages.keys() != _STAGES:
            raise ValueError("gateway requires classifier, brain, reply, body, and expression")
        if self.request_timeout_seconds <= 0 or self.receive_idle_timeout_seconds <= 0:
            raise ValueError("gateway timeouts must be positive")
        if min(
            self.max_media_items,
            self.max_media_bytes,
            self.max_item_bytes,
            self.max_session_speculative_audio_bytes,
            self.plain_reply_segment_max_chars,
        ) <= 0:
            raise ValueError("gateway media limits must be positive")
        if type(self.adaptive_plain_reply_speech) is not bool:
            raise TypeError("adaptive_plain_reply_speech must be boolean")
        if not 120.0 <= self.plain_reply_segment_max_delay_ms <= 200.0:
            raise ValueError(
                "plain_reply_segment_max_delay_ms must be between 120 and 200"
            )


@dataclass(frozen=True)
class _Media:
    media_id: str
    kind: str
    start_ms: int
    end_ms: int
    encoding: str
    checksum: str
    payload: bytes
    evidence_role: str

    def header(self) -> dict[str, object]:
        return {
            "media_id": self.media_id,
            "kind": self.kind,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "encoding": self.encoding,
            "checksum": self.checksum,
            "payload_bytes": len(self.payload),
            "evidence_role": self.evidence_role,
        }


@dataclass
class _SpeechSpeculation:
    request_id: str
    source_request_id: str
    voice: str
    instruction: str
    generation_id: str
    output_epoch: int
    text_mode: str
    synthesis_mode: str = "whole_text"
    text: str = ""
    text_hash: str = ""
    text_parts: list[str] = field(default_factory=list)
    text_queue: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    instruction_event: asyncio.Event = field(default_factory=asyncio.Event)
    text_completed: asyncio.Event = field(default_factory=asyncio.Event)
    chunks: list[bytes] = field(default_factory=list)
    buffered_bytes: int = 0
    next_seq: int = 0
    committed: bool = False
    commit_event: asyncio.Event = field(default_factory=asyncio.Event)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _validate_evidence_role(item: _Media) -> None:
    allowed = {
        "audio": {"user_audio"},
        "video": {"user_camera"},
        "image": {"user_camera", "avatar_state"},
    }
    if item.evidence_role not in allowed[item.kind]:
        raise ValueError("gateway media kind and evidence_role are inconsistent")
    if item.evidence_role == "avatar_state" and item.encoding.strip().lower() not in {
        "jpeg",
        "jpg",
        "image/jpeg",
    }:
        raise ValueError("gateway avatar_state evidence must be a JPEG image")


class _Session:
    def __init__(
        self,
        websocket: WebSocket,
        config: InferenceGatewayConfig,
        workload: GatewayWorkload | None = None,
    ) -> None:
        self.workload = workload or GatewayWorkload()
        self.websocket = websocket
        self.config = config
        self.session_id = ""
        self.connection_request_id = new_request_id()
        self.root_session_id = ""
        self.agent_session_id = ""
        self.media: dict[str, _Media] = {}
        self.media_refcounts: dict[str, int] = {}
        self.media_bytes = 0
        self._history_socket = None
        self._history_keys: dict[str, str] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self._stage_completed_at: dict[str, float] = {}
        self.send_lock = asyncio.Lock()
        self.closed = False
        self.reply_speech: GatewaySpeechSynthesizer | None = None
        self.streaming_reply_speech: EmbeddedTTSConnection | None = None
        self.speech_speculations: dict[str, _SpeechSpeculation] = {}
        self.reserved_request_ids: set[str] = set()
        self.speculative_buffered_bytes = 0
        self.segment_flush_tasks: dict[str, asyncio.Task[None]] = {}
        self.stage_available = dict.fromkeys(config.stages, True)
        self.availability_epoch = 0
        self.availability_probes: dict[str, asyncio.Task[None]] = {}

    async def run(self) -> None:
        first = await self._receive_json()
        contract_version = first.get("contract_version")
        if first.get("type") != "session.open" or contract_version != 4:
            raise ValueError("first gateway message must be session.open v4")
        self.session_id = _string(first, "session_id")
        self.agent_session_id = _optional_correlation_string(
            first, "agent_session_id"
        ) or correlation_id_or_digest(self.session_id, prefix="legacy_agent")
        self.root_session_id = _optional_correlation_string(
            first, "root_session_id"
        ) or correlation_id_or_digest(self.session_id, prefix="legacy_root")
        emit_service_event(
            "omni-reply-worker",
            "ws.connected",
            logger_name=__name__,
            request_id=self.connection_request_id,
            root_session_id=self.root_session_id,
            agent_session_id=self.agent_session_id,
            connection_type="inference_gateway",
        )
        if self.config.reply_speech is not None:
            self.reply_speech = GatewaySpeechSynthesizer(
                self.config.reply_speech,
            )
        if self.config.reply_streaming_speech is not None:
            self.streaming_reply_speech = EmbeddedTTSConnection(
                self.config.reply_streaming_speech,
                session_id=self.session_id,
            )
        ready = {
            "type": "session.ready",
            "contract_version": contract_version,
            "session_id": self.session_id,
            "root_session_id": self.root_session_id,
            "agent_session_id": self.agent_session_id,
            "reply_history_audio_bytes": self.config.reply_history_audio_bytes,
        }
        ready.update(
            availability_epoch=self.availability_epoch,
            stages=dict(sorted(self.stage_available.items())),
        )
        await self.send(ready)
        while True:
            message, history_bytes = await asyncio.wait_for(
                receive_gateway_frame(self.websocket), timeout=self.config.receive_idle_timeout_seconds
            )
            message_type = message.get("type")
            if message_type == "stage.request":
                try:
                    await self._start_stage(message, history_bytes)
                finally:
                    del history_bytes
            elif "reply_history_audio" in message:
                raise ValueError("history audio references require a Reply request")
            elif message_type == "media.put":
                await self._put_media(message)
            elif message_type == "speech.request":
                await self._start_speech(message)
            elif message_type == "speech.commit":
                await self._commit_speech(message)
            elif message_type == "speech.configure":
                await self._configure_speech(message)
            elif message_type == "speech.cancel":
                await self._cancel_stage(_string(message, "request_id"))
            elif message_type in {"stage.cancel", "request.cancel"}:
                await self._cancel_stage(_string(message, "request_id"))
            elif message_type == "session.close":
                return
            else:
                raise ValueError(f"unsupported gateway message: {message_type!r}")

    async def close(self, *, cancel_reason: str | None = None) -> None:
        if self.closed:
            return
        self.closed = True
        tasks = tuple(self.tasks.values())
        for task in tasks:
            task.cancel(cancel_reason)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self.tasks.clear()
        await self._close_history_socket()
        self._history_keys.clear()
        flush_tasks = tuple(self.segment_flush_tasks.values())
        for task in flush_tasks:
            task.cancel()
        if flush_tasks:
            await asyncio.gather(*flush_tasks, return_exceptions=True)
        self.segment_flush_tasks.clear()
        probes = tuple(self.availability_probes.values())
        for task in probes:
            task.cancel()
        if probes:
            await asyncio.gather(*probes, return_exceptions=True)
        self.availability_probes.clear()
        if self.root_session_id:
            emit_service_event(
                "omni-reply-worker",
                "ws.closed",
                logger_name=__name__,
                request_id=self.connection_request_id,
                root_session_id=self.root_session_id,
                reason="closed",
            )
        self.speech_speculations.clear()
        self.reserved_request_ids.clear()
        self.media.clear()
        self.media_refcounts.clear()
        self.media_bytes = 0
        if self.reply_speech is not None:
            await self.reply_speech.close()
        if self.streaming_reply_speech is not None:
            await self.streaming_reply_speech.close()

    async def send(self, payload: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.websocket.send_json(payload)
            if payload.get("type") == "stage.completed":
                # Record delivery before upstream teardown or session cleanup can run.
                self._stage_completed_at[payload["request_id"]] = time.perf_counter()

    async def _receive_json(self) -> dict[str, Any]:
        value = await asyncio.wait_for(
            self.websocket.receive_json(),
            timeout=self.config.receive_idle_timeout_seconds,
        )
        if not isinstance(value, dict):
            raise ValueError("gateway message must be an object")
        return value

    async def _close_history_socket(self) -> None:
        socket, self._history_socket = self._history_socket, None
        if socket is not None:
            await socket.close()

    async def _request_history(self, spec: Any, data: memoryview) -> dict[str, Any]:
        upstream = self.config.stages["reply"]
        frame = history_frame(spec, data)
        if self._history_socket is not None:
            try:
                await self._history_socket.send(frame)
                return _json_object(await self._history_socket.recv())
            except ConnectionClosed:
                # A restarted Reply has no window. Reconnect before inference so
                # missing references follow the normal Agent re-upload protocol.
                await self._close_history_socket()
        headers = {"Authorization": upstream.authorization} if upstream.authorization else None
        self._history_socket = await websockets.connect(
            upstream.url.rstrip("/") + "/history",
            additional_headers=headers, proxy=None, close_timeout=1,
            # Avoid deflating binary WAVs on the internal hop to Reply.
            compression=None,
        )
        await self._history_socket.send(frame)
        return _json_object(await self._history_socket.recv())

    async def _reserve_reply_history_audio(
        self, request_id: str, stage: str, spec: Any, payload: dict[str, Any], data: memoryview,
    ) -> bool:
        if stage != "reply" or "audios" in payload or not self.config.reply_history_audio_bytes:
            await self.send({
                "type": "stage.error", "request_id": request_id, "code": "invalid_request",
                "detail": "history references require a Reply without inline audio",
                "retryable": False,
            })
            return False
        try:
            result = await asyncio.wait_for(
                self._request_history(spec, data), min(3.0, self.config.request_timeout_seconds)
            )
            if result.get("type") == "history.ready":
                self._history_keys[request_id] = _string(result, "key")
                return True
            if result.get("type") not in {"reply.history_audio.miss", "stage.error"}:
                raise ValueError("invalid Reply history response")
        except (OSError, asyncio.TimeoutError, WebSocketException, ValueError):
            await self._close_history_socket()
            result = {
                "type": "stage.error", "code": "provider_unavailable",
                "detail": "Reply history unavailable", "retryable": True,
            }
        await self.send({**result, "request_id": request_id})
        return False

    async def _put_media(self, message: dict[str, Any]) -> None:
        # Correlate retries without changing cached media identity or Worker headers.
        receipt = {}
        if "upload_seq" in message:
            seq = _integer(message, "upload_seq")
            if seq <= 0:
                raise ValueError("upload_seq must be positive")
            receipt["upload_seq"] = seq
        payload_bytes = _integer(message, "payload_bytes")
        if payload_bytes <= 0 or payload_bytes > self.config.max_item_bytes:
            raise ValueError("gateway media item exceeds its byte limit")
        raw = await asyncio.wait_for(
            self.websocket.receive_bytes(),
            timeout=self.config.receive_idle_timeout_seconds,
        )
        if len(raw) != payload_bytes:
            raise ValueError("gateway media length does not match its header")
        media_id = _string(message, "media_id")
        checksum = _string(message, "checksum")
        if re.fullmatch(r"sha256:[0-9a-f]{64}", checksum) is None:
            raise ValueError("gateway media checksum must be sha256")
        actual = "sha256:" + hashlib.sha256(raw).hexdigest()
        if not hmac.compare_digest(actual, checksum):
            raise ValueError("gateway media checksum mismatch")
        existing = self.media.get(media_id)
        if existing is not None:
            candidate_header = {
                "media_id": media_id,
                "kind": _one_of(message, "kind", {"audio", "image", "video"}),
                "start_ms": _integer(message, "start_ms"),
                "end_ms": _integer(message, "end_ms"),
                "encoding": _string(message, "encoding"),
                "checksum": checksum,
                "payload_bytes": payload_bytes,
                "evidence_role": _one_of(
                    message, "evidence_role", _EVIDENCE_ROLES
                ),
            }
            if existing.header() != candidate_header or existing.payload != raw:
                raise ValueError(
                    "gateway media_id was reused with different media identity"
                )
            await self.send(
                {"type": "media.ack", **existing.header(), **receipt, "duplicate": True}
            )
            return
        await self._evict_for(payload_bytes)
        item = _Media(
            media_id=media_id,
            kind=_one_of(message, "kind", {"audio", "image", "video"}),
            start_ms=_integer(message, "start_ms"),
            end_ms=_integer(message, "end_ms"),
            encoding=_string(message, "encoding"),
            checksum=checksum,
            payload=raw,
            evidence_role=_one_of(message, "evidence_role", _EVIDENCE_ROLES),
        )
        if item.start_ms < 0 or item.end_ms <= item.start_ms:
            raise ValueError("gateway media range is invalid")
        _validate_evidence_role(item)
        self.media[media_id] = item
        self.media_refcounts[media_id] = 0
        self.media_bytes += payload_bytes
        await self.send(
            {"type": "media.ack", **item.header(), **receipt, "duplicate": False}
        )

    async def _start_stage(self, message: dict[str, Any], history_bytes: memoryview) -> None:
        request_id = _string(message, "request_id")
        if request_id in self.tasks or request_id in self.reserved_request_ids:
            raise ValueError("gateway request_id is already active")
        stage = _string(message, "stage")
        if stage not in self.config.stages:
            await self.send(
                {
                    "type": "stage.error",
                    "request_id": request_id,
                    "code": "provider_unavailable",
                    "detail": f"gateway stage {stage} is not configured",
                    "retryable": False,
                }
            )
            return
        payload = message.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("gateway stage payload must be an object")
        payload = dict(payload)
        speech_speculation = self._speech_speculation_request(message, stage)
        if speech_speculation is not None and speech_speculation[0] == request_id:
            raise ValueError("speech speculation request_id must differ from reply request_id")
        if stage in {"body", "expression"}:
            declared_channel = payload.get("channel")
            if declared_channel not in (None, stage):
                raise ValueError("action stage and payload channel do not match")
            payload["channel"] = stage
        elif stage == "reply":
            # The OpenAI-compatible reply service uses this stable, gateway-owned
            # namespace for its private radix cache.  Always overwrite a caller
            # value so two browser sessions cannot opt into the same cache owner.
            payload["session_instance_id"] = self.session_id
        media_refs = message.get("media_refs", [])
        if not isinstance(media_refs, list) or not all(
            isinstance(item, str) and item for item in media_refs
        ):
            raise ValueError("gateway media_refs must be a string array")
        missing = [item for item in media_refs if item not in self.media]
        if missing:
            await self.send(
                {
                    "type": "stage.error",
                    "request_id": request_id,
                    "code": "unknown_media_ref",
                    "detail": ",".join(missing),
                    "retryable": True,
                }
            )
            return
        try:
            payload["log_context"] = _stage_log_context(
                message,
                payload,
                operation_id=request_id,
                root_session_id=self.root_session_id,
                agent_session_id=self.agent_session_id,
            )
            trace_request_id = _stage_trace_request_id(payload, request_id)
            raw_turn_id = (
                _optional_nonempty_string(payload, "turn_id")
                or _optional_correlation_string(payload["log_context"], "turn_id")
            )
        except ValueError as exc:
            await self.send({
                "type": "stage.error",
                "request_id": request_id,
                "code": "invalid_request",
                "detail": str(exc),
                "retryable": False,
            })
            return
        if "reply_history_audio" in message and not await self._reserve_reply_history_audio(
            request_id, stage, message["reply_history_audio"], payload, history_bytes,
        ):
            return
        for media_id in media_refs:
            self.media_refcounts[media_id] += 1
        if speech_speculation is not None:
            self.reserved_request_ids.add(speech_speculation[0])
            if (
                self.config.adaptive_plain_reply_speech
                and speech_speculation[5]
                in {
                    "plain",
                    "plain_with_user_turn_v1",
                    "plain_with_user_transcript_v2",
                }
                and self.reply_speech is not None
            ):
                self._open_adaptive_speculation(
                    source_request_id=request_id,
                    metadata=speech_speculation,
                )
            elif self.streaming_reply_speech is not None:
                self._open_streaming_speculation(
                    source_request_id=request_id,
                    metadata=speech_speculation,
                )
        task = asyncio.create_task(
            self._run_stage(
                request_id,
                stage,
                payload,
                tuple(media_refs),
                speech_speculation,
                trace_request_id,
                raw_turn_id,
            ),
            name=f"inference-gateway:{self.session_id}:{stage}:{request_id}",
        )
        self._register_task(request_id, task, speech=False)
        await self.send(
            {"type": "stage.accepted", "request_id": request_id, "stage": stage}
        )

    def _speech_speculation_request(
        self,
        message: dict[str, Any],
        stage: str,
    ) -> tuple[str, str, str, str, int, str] | None:
        raw = message.get("speech_speculation")
        if raw is None:
            return None
        if stage != "reply" or not isinstance(raw, dict):
            raise ValueError("speech speculation is only valid for reply stages")
        request_id = _string(raw, "request_id")
        voice = _string(raw, "voice")
        instruction = _string(raw, "instruction")
        generation_id = _string(raw, "generation_id")
        output_epoch = int(_string(raw, "output_epoch"))
        if output_epoch < 0:
            raise ValueError("speech speculation output_epoch is invalid")
        text_mode = str(raw.get("text_mode") or "plain")
        if text_mode not in {
            "plain",
            "reply_envelope_v1",
            "plain_with_user_turn_v1",
            "plain_with_user_transcript_v2",
        }:
            raise ValueError("speech speculation text_mode is unsupported")
        if (
            request_id in self.tasks
            or request_id in self.speech_speculations
            or request_id in self.reserved_request_ids
        ):
            raise ValueError("speech speculation request_id is already active")
        if len(voice) > 256 or len(instruction) > 1_000:
            raise ValueError("speech speculation metadata exceeds its size limit")
        return request_id, voice, instruction, generation_id, output_epoch, text_mode

    def _open_streaming_speculation(
        self,
        *,
        source_request_id: str,
        metadata: tuple[str, str, str, str, int, str],
    ) -> None:
        request_id, voice, instruction, generation_id, output_epoch, text_mode = metadata
        self.reserved_request_ids.discard(request_id)
        state = _SpeechSpeculation(
            request_id=request_id,
            source_request_id=source_request_id,
            voice=voice,
            instruction=instruction,
            generation_id=generation_id,
            output_epoch=output_epoch,
            text_mode=text_mode,
            synthesis_mode="incremental",
        )
        self.speech_speculations[request_id] = state
        task = asyncio.create_task(
            self._run_streaming_speculative_speech(state),
            name=(
                f"inference-gateway:{self.session_id}:"
                f"streaming-speech-speculation:{request_id}"
            ),
        )
        self._register_task(request_id, task, speech=True)

    def _open_adaptive_speculation(
        self,
        *,
        source_request_id: str,
        metadata: tuple[str, str, str, str, int, str],
    ) -> None:
        request_id, voice, instruction, generation_id, output_epoch, text_mode = metadata
        self.reserved_request_ids.discard(request_id)
        state = _SpeechSpeculation(
            request_id=request_id,
            source_request_id=source_request_id,
            voice=voice,
            instruction=instruction,
            generation_id=generation_id,
            output_epoch=output_epoch,
            text_mode=text_mode,
            synthesis_mode="adaptive_whole_or_sentence",
        )
        self.speech_speculations[request_id] = state
        task = asyncio.create_task(
            self._run_adaptive_speculative_speech(state),
            name=(
                f"inference-gateway:{self.session_id}:"
                f"adaptive-speech-speculation:{request_id}"
            ),
        )
        self._register_task(request_id, task, speech=True)

    def _disable_speech_speculation(self, request_id: str, *, reason: str) -> None:
        """Abandon optional speech work without failing the owning reply stage."""
        self.reserved_request_ids.discard(request_id)
        task = self.tasks.get(request_id)
        if task is not None:
            task.cancel()
        logger.warning(
            "inference gateway disabled reply speech speculation",
            extra={"request_id": request_id, "reason": reason},
        )

    async def _start_speech(self, message: dict[str, Any]) -> None:
        request_id = _string(message, "request_id")
        if request_id in self.tasks or request_id in self.reserved_request_ids:
            raise ValueError("gateway request_id is already active")
        text = _string(message, "text")
        voice = _string(message, "voice")
        instruction = _string(message, "instruction")
        if len(text) > 16_384 or len(text.encode("utf-8")) > 65_536:
            raise ValueError("speech text exceeds its size limit")
        if len(voice) > 256:
            raise ValueError("speech voice exceeds its size limit")
        if len(instruction) > 1_000:
            raise ValueError("speech instruction exceeds its size limit")
        if self.reply_speech is None:
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=logging.ERROR,
                logger_name=__name__,
                request_id=adopt_request_id(request_id)[0],
                root_session_id=self.root_session_id or None,
                agent_session_id=self.agent_session_id or None,
                peer="tts_worker",
                component="inference_gateway",
                stage="speech",
                operation="speech_synthesis",
                operation_id=correlation_id_or_digest(request_id, prefix="legacy_operation"),
                status=503,
                duration_ms=0.0,
                error_type="TTSUnavailable",
            )
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "tts_unavailable",
                    "detail": "reply TTS is not configured",
                    "retryable": False,
                }
            )
            return
        task = asyncio.create_task(
            self._run_speech(request_id, text, voice, instruction),
            name=f"inference-gateway:{self.session_id}:speech:{request_id}",
        )
        self._register_task(request_id, task, speech=True)
        await self.send({"type": "speech.accepted", "request_id": request_id})

    async def _run_speech(
        self,
        request_id: str,
        text: str,
        voice: str,
        instruction: str,
    ) -> None:
        assert self.reply_speech is not None
        started = time.perf_counter()
        trace_request_id = adopt_request_id(request_id)[0]
        logged_operation_id = correlation_id_or_digest(request_id, prefix="legacy_operation")
        next_seq = 0
        sent_bytes = 0

        async def audio_sink(chunk: bytes) -> None:
            nonlocal next_seq, sent_bytes
            if not chunk:
                return
            await self.send(
                {
                    "type": "speech.audio.delta",
                    "request_id": request_id,
                    "seq": next_seq,
                    "delta": base64.b64encode(chunk).decode("ascii"),
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
            sent_bytes += len(chunk)
            next_seq += 1

        try:
            result = await self.reply_speech.synthesize(
                text=text,
                voice=voice,
                instruction=instruction,
                audio_sink=audio_sink,
                request_id=trace_request_id,
                root_session_id=self.root_session_id or None,
            )
            await self.send(
                {
                    "type": "speech.audio.done",
                    "request_id": request_id,
                    "seq": next_seq - 1,
                    "audio_bytes": result.audio_bytes,
                    "chunk_count": result.chunk_count,
                    "provider_response_id": result.provider_response_id,
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                logger_name=__name__,
                request_id=trace_request_id,
                root_session_id=self.root_session_id or None,
                agent_session_id=self.agent_session_id or None,
                peer="tts_worker",
                component="inference_gateway",
                stage="speech",
                operation="speech_synthesis",
                operation_id=logged_operation_id,
                status=200,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                provider_request_id=result.provider_response_id,
            )
        except asyncio.CancelledError as exc:
            level, cancel_reason = _dependency_cancellation(exc)
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=level,
                logger_name=__name__,
                request_id=trace_request_id,
                root_session_id=self.root_session_id or None,
                agent_session_id=self.agent_session_id or None,
                peer="tts_worker",
                component="inference_gateway",
                stage="speech",
                operation="speech_synthesis",
                operation_id=logged_operation_id,
                status=499,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                error_type="CancelledError",
                cancel_reason=cancel_reason,
            )
            await self.send({"type": "speech.cancelled", "request_id": request_id})
            raise
        except GatewaySpeechError as exc:
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=logging.ERROR,
                logger_name=__name__,
                request_id=trace_request_id,
                root_session_id=self.root_session_id or None,
                agent_session_id=self.agent_session_id or None,
                peer="tts_worker",
                component="inference_gateway",
                stage="speech",
                operation="speech_synthesis",
                operation_id=logged_operation_id,
                status=504 if exc.phase == "timeout" else 502,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                error_type=type(exc).__name__,
            )
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "tts_failed",
                    "detail": f"speech synthesis failed during {exc.phase}",
                    "retryable": exc.retryable,
                    "phase": exc.phase,
                    "audio_bytes": sent_bytes,
                    "chunk_count": next_seq,
                }
            )
        except Exception:
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=logging.ERROR,
                logger_name=__name__,
                request_id=trace_request_id,
                root_session_id=self.root_session_id or None,
                agent_session_id=self.agent_session_id or None,
                peer="tts_worker",
                component="inference_gateway",
                stage="speech",
                operation="speech_synthesis",
                operation_id=logged_operation_id,
                status=502,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                error_type="ProviderCallbackError",
            )
            logger.exception("inference gateway speech rendering failed")
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "tts_failed",
                    "detail": "speech synthesis failed",
                    "retryable": False,
                    "phase": "provider_callback",
                    "audio_bytes": sent_bytes,
                    "chunk_count": next_seq,
                }
            )

    async def _start_speculative_speech(
        self,
        *,
        source_request_id: str,
        request_id: str,
        text: str,
        voice: str,
        instruction: str,
        generation_id: str,
        output_epoch: int,
        text_mode: str,
    ) -> None:
        text = text.strip()
        if self.reply_speech is None or not text:
            return
        if request_id not in self.reserved_request_ids:
            return
        self.reserved_request_ids.remove(request_id)
        text_hash = _speculative_speech_hash(
            text=text,
            voice=voice,
            instruction=instruction,
            generation_id=generation_id,
            output_epoch=output_epoch,
        )
        state = _SpeechSpeculation(
            request_id=request_id,
            source_request_id=source_request_id,
            voice=voice,
            instruction=instruction,
            generation_id=generation_id,
            output_epoch=output_epoch,
            text_mode=text_mode,
            text=text,
            text_hash=text_hash,
        )
        state.instruction_event.set()
        state.text_completed.set()
        self.speech_speculations[request_id] = state
        task = asyncio.create_task(
            self._run_speculative_speech(state),
            name=f"inference-gateway:{self.session_id}:speech-speculation:{request_id}",
        )
        self._register_task(request_id, task, speech=True)

    async def _run_speculative_speech(self, state: _SpeechSpeculation) -> None:
        assert self.reply_speech is not None

        async def send_chunk(chunk: bytes) -> None:
            await self.send(
                {
                    "type": "speech.audio.delta",
                    "request_id": state.request_id,
                    "seq": state.next_seq,
                    "delta": base64.b64encode(chunk).decode("ascii"),
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
            state.next_seq += 1

        async def audio_sink(chunk: bytes) -> None:
            if not chunk:
                return
            async with state.lock:
                if state.committed:
                    await send_chunk(chunk)
                    return
                state.buffered_bytes += len(chunk)
                self.speculative_buffered_bytes += len(chunk)
                if state.buffered_bytes > self.config.reply_speech.max_audio_bytes:
                    raise GatewaySpeechError(
                        "speculative speech exceeded its audio budget",
                        phase="protocol",
                        retryable=False,
                    )
                if (
                    self.speculative_buffered_bytes
                    > self.config.max_session_speculative_audio_bytes
                ):
                    raise GatewaySpeechError(
                        "session speculative speech exceeded its audio budget",
                        phase="protocol",
                        retryable=False,
                    )
                state.chunks.append(chunk)

        try:
            result = await self.reply_speech.synthesize(
                text=state.text,
                voice=state.voice,
                instruction=state.instruction,
                audio_sink=audio_sink,
                request_id=adopt_request_id(state.request_id)[0],
                root_session_id=self.root_session_id or None,
            )
            await asyncio.wait_for(
                state.commit_event.wait(),
                timeout=self.config.request_timeout_seconds,
            )
            await self.send(
                {
                    "type": "speech.audio.done",
                    "request_id": state.request_id,
                    "seq": state.next_seq - 1,
                    "audio_bytes": result.audio_bytes,
                    "chunk_count": result.chunk_count,
                    "provider_response_id": result.provider_response_id,
                    "speculative": True,
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
        except asyncio.CancelledError:
            await self.send(
                {"type": "speech.cancelled", "request_id": state.request_id}
            )
            raise
        except Exception as exc:
            logger.exception("inference gateway speculative speech failed")
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": state.request_id,
                    "code": "tts_failed",
                    "detail": "speculative speech synthesis failed",
                    "retryable": isinstance(exc, (asyncio.TimeoutError, GatewaySpeechError))
                    and getattr(exc, "retryable", True),
                }
            )
        finally:
            self.speculative_buffered_bytes = max(
                0,
                self.speculative_buffered_bytes - state.buffered_bytes,
            )
            self.speech_speculations.pop(state.request_id, None)

    async def _run_streaming_speculative_speech(
        self,
        state: _SpeechSpeculation,
    ) -> None:
        assert self.streaming_reply_speech is not None

        async def text_chunks():
            while True:
                chunk = await state.text_queue.get()
                if chunk is None:
                    return
                if chunk:
                    yield chunk

        async def instruction() -> str:
            await state.instruction_event.wait()
            return state.instruction

        async def send_chunk(chunk: bytes) -> None:
            await self.send(
                {
                    "type": "speech.audio.delta",
                    "request_id": state.request_id,
                    "seq": state.next_seq,
                    "delta": base64.b64encode(chunk).decode("ascii"),
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
            state.next_seq += 1

        async def audio_sink(chunk: bytes) -> None:
            if not chunk:
                return
            async with state.lock:
                if state.committed:
                    await send_chunk(chunk)
                    return
                state.buffered_bytes += len(chunk)
                self.speculative_buffered_bytes += len(chunk)
                if (
                    state.buffered_bytes
                    > self.config.reply_streaming_speech.provisional_audio_max_bytes
                    or self.speculative_buffered_bytes
                    > self.config.max_session_speculative_audio_bytes
                ):
                    raise EmbeddedTTSError(
                        "speculative audio budget exceeded",
                        phase="protocol",
                    )
                state.chunks.append(chunk)

        try:
            result = await self.streaming_reply_speech.synthesize_streaming(
                turn_id=state.request_id,
                text_chunks=text_chunks(),
                audio_sink=audio_sink,
                voice=state.voice,
                instruct=instruction(),
            )
            await asyncio.wait_for(
                state.commit_event.wait(),
                timeout=self.config.request_timeout_seconds,
            )
            await self.send(
                {
                    "type": "speech.audio.done",
                    "request_id": state.request_id,
                    "seq": state.next_seq - 1,
                    "audio_bytes": result.audio_bytes,
                    "chunk_count": result.chunk_count,
                    "provider_response_id": result.provider_response_id,
                    "speculative": True,
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
        except asyncio.CancelledError:
            await self.send(
                {"type": "speech.cancelled", "request_id": state.request_id}
            )
            raise
        except Exception as exc:
            logger.exception("inference gateway streaming speculation failed")
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": state.request_id,
                    "code": "tts_failed",
                    "detail": "streaming speculative speech synthesis failed",
                    "retryable": isinstance(exc, (asyncio.TimeoutError, EmbeddedTTSError)),
                }
            )
        finally:
            self.speculative_buffered_bytes = max(
                0,
                self.speculative_buffered_bytes - state.buffered_bytes,
            )
            self.speech_speculations.pop(state.request_id, None)

    async def _run_adaptive_speculative_speech(
        self,
        state: _SpeechSpeculation,
    ) -> None:
        assert self.reply_speech is not None

        async def send_chunk(chunk: bytes) -> None:
            await self.send(
                {
                    "type": "speech.audio.delta",
                    "request_id": state.request_id,
                    "seq": state.next_seq,
                    "delta": base64.b64encode(chunk).decode("ascii"),
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
            state.next_seq += 1

        async def audio_sink(chunk: bytes) -> None:
            if not chunk:
                return
            async with state.lock:
                if state.committed:
                    await send_chunk(chunk)
                    return
                state.buffered_bytes += len(chunk)
                self.speculative_buffered_bytes += len(chunk)
                if state.buffered_bytes > self.config.reply_speech.max_audio_bytes:
                    raise GatewaySpeechError(
                        "speculative speech exceeded its audio budget",
                        phase="protocol",
                        retryable=False,
                    )
                if (
                    self.speculative_buffered_bytes
                    > self.config.max_session_speculative_audio_bytes
                ):
                    raise GatewaySpeechError(
                        "session speculative speech exceeded its audio budget",
                        phase="protocol",
                        retryable=False,
                    )
                state.chunks.append(chunk)

        audio_bytes = 0
        chunk_count = 0
        provider_response_id = ""
        try:
            while True:
                segment = await state.text_queue.get()
                if segment is None:
                    break
                if not segment.strip():
                    continue
                state.instruction_event.set()
                result = await self.reply_speech.synthesize(
                    text=segment,
                    voice=state.voice,
                    instruction=state.instruction,
                    audio_sink=audio_sink,
                    request_id=adopt_request_id(state.request_id)[0],
                    root_session_id=self.root_session_id or None,
                )
                audio_bytes += result.audio_bytes
                chunk_count += result.chunk_count
                provider_response_id = result.provider_response_id
            await asyncio.wait_for(
                state.commit_event.wait(),
                timeout=self.config.request_timeout_seconds,
            )
            await self.send(
                {
                    "type": "speech.audio.done",
                    "request_id": state.request_id,
                    "seq": state.next_seq - 1,
                    "audio_bytes": audio_bytes,
                    "chunk_count": chunk_count,
                    "provider_response_id": provider_response_id,
                    "speculative": True,
                    "audio": {
                        "format": "pcm16le",
                        "sample_rate_hz": 24_000,
                        "channels": 1,
                    },
                }
            )
        except asyncio.CancelledError:
            await self.send(
                {"type": "speech.cancelled", "request_id": state.request_id}
            )
            raise
        except Exception as exc:
            logger.exception("inference gateway adaptive speech speculation failed")
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": state.request_id,
                    "code": "tts_failed",
                    "detail": "adaptive speculative speech synthesis failed",
                    "retryable": isinstance(
                        exc,
                        (asyncio.TimeoutError, GatewaySpeechError),
                    )
                    and getattr(exc, "retryable", True),
                }
            )
        finally:
            self.speculative_buffered_bytes = max(
                0,
                self.speculative_buffered_bytes - state.buffered_bytes,
            )
            self.speech_speculations.pop(state.request_id, None)

    async def _configure_speech(self, message: dict[str, Any]) -> None:
        request_id = _string(message, "request_id")
        state = self.speech_speculations.get(request_id)
        if state is None:
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "speculation_unavailable",
                    "detail": "speculative speech is not available",
                    "retryable": True,
                }
            )
            return
        generation_id = _string(message, "generation_id")
        output_epoch = _integer(message, "output_epoch")
        instruction = _string(message, "instruction")
        if generation_id != state.generation_id or output_epoch != state.output_epoch:
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "speculation_mismatch",
                    "detail": "speculative speech generation fence does not match",
                    "retryable": True,
                }
            )
            return
        if state.instruction_event.is_set() and instruction != state.instruction:
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "speculation_mismatch",
                    "detail": "speculative speech instruction changed",
                    "retryable": True,
                }
            )
            return
        state.instruction = instruction
        state.instruction_event.set()
        if state.text_completed.is_set():
            state.text_hash = _speculative_speech_hash(
                text=state.text,
                voice=state.voice,
                instruction=state.instruction,
                generation_id=state.generation_id,
                output_epoch=state.output_epoch,
            )
        await self.send(
            {
                "type": "speech.configured",
                "request_id": request_id,
                "generation_id": generation_id,
                "output_epoch": output_epoch,
            }
        )

    async def _commit_speech(self, message: dict[str, Any]) -> None:
        request_id = _string(message, "request_id")
        state = self.speech_speculations.get(request_id)
        if state is None:
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "speculation_unavailable",
                    "detail": "speculative speech is not available",
                    "retryable": True,
                }
            )
            return
        text_hash = _string(message, "text_hash")
        voice = _string(message, "voice")
        instruction = _string(message, "instruction")
        generation_id = _string(message, "generation_id")
        output_epoch = _integer(message, "output_epoch")
        if not state.text_completed.is_set():
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "speculation_unavailable",
                    "detail": "speculative reply text is not complete",
                    "retryable": True,
                }
            )
            return
        if (
            not hmac.compare_digest(text_hash, state.text_hash)
            or voice != state.voice
            or instruction != state.instruction
            or generation_id != state.generation_id
            or output_epoch != state.output_epoch
        ):
            await self.send(
                {
                    "type": "speech.error",
                    "request_id": request_id,
                    "code": "speculation_mismatch",
                    "detail": "speculative speech metadata does not match",
                    "retryable": True,
                }
            )
            task = self.tasks.get(request_id)
            if task is not None:
                task.cancel()
            return
        await self.send(
            {
                "type": "speech.accepted",
                "request_id": request_id,
                "speculative": True,
            }
        )
        async with state.lock:
            state.committed = True
            chunks = tuple(state.chunks)
            state.chunks.clear()
            self.speculative_buffered_bytes = max(
                0,
                self.speculative_buffered_bytes - state.buffered_bytes,
            )
            state.buffered_bytes = 0
            for chunk in chunks:
                await self.send(
                    {
                        "type": "speech.audio.delta",
                        "request_id": request_id,
                        "seq": state.next_seq,
                        "delta": base64.b64encode(chunk).decode("ascii"),
                        "audio": {
                            "format": "pcm16le",
                            "sample_rate_hz": 24_000,
                            "channels": 1,
                        },
                    }
                )
                state.next_seq += 1
        state.commit_event.set()

    def _register_task(
        self, request_id: str, task: asyncio.Task[None], *, speech: bool
    ) -> None:
        self.tasks[request_id] = task
        self.workload.track(task, speech=speech)
        task.add_done_callback(lambda done: self._task_done(request_id, done))

    def _task_done(self, request_id: str, task: asyncio.Task[None]) -> None:
        self._history_keys.pop(request_id, None)
        self.tasks.pop(request_id, None)
        state = self.speech_speculations.pop(request_id, None)
        if state is not None:
            self.speculative_buffered_bytes = max(
                0,
                self.speculative_buffered_bytes - state.buffered_bytes,
            )
        if not task.cancelled():
            task.exception()

    async def _cancel_stage(self, request_id: str) -> None:
        task = self.tasks.get(request_id)
        if task is None:
            self.reserved_request_ids.discard(request_id)
            await self.send({"type": "request.cancelled", "request_id": request_id})
            return
        task.cancel("agent_requested")

    async def _run_stage(
        self,
        request_id: str,
        stage: str,
        payload: dict[str, Any],
        media_refs: tuple[str, ...],
        speech_speculation: tuple[str, str, str, str, int, str] | None,
        trace_request_id: str,
        raw_turn_id: str | None,
    ) -> None:
        turn_id = (
            correlation_id_or_digest(raw_turn_id, prefix="legacy_turn")
            if raw_turn_id is not None
            else None
        )
        with bind_service_log_context(
            request_id=trace_request_id,
            root_session_id=self.root_session_id,
            agent_session_id=self.agent_session_id,
            turn_id=turn_id,
        ):
            await self._run_stage_with_context(
                request_id,
                stage,
                payload,
                media_refs,
                speech_speculation,
            )

    async def _run_stage_with_context(
        self,
        request_id: str,
        stage: str,
        payload: dict[str, Any],
        media_refs: tuple[str, ...],
        speech_speculation: tuple[str, str, str, str, int, str] | None,
    ) -> None:
        started = time.perf_counter()
        logged_operation_id = correlation_id_or_digest(
            request_id, prefix="legacy_operation"
        )
        try:
            await asyncio.wait_for(
                self._forward_stage(
                    request_id,
                    stage,
                    payload,
                    media_refs,
                    speech_speculation,
                ),
                timeout=self.config.request_timeout_seconds,
            )
            await self._set_stage_availability(stage, True, "request_succeeded")
            self._stage_completed_at.setdefault(request_id, time.perf_counter())
        except asyncio.CancelledError as exc:
            if request_id in self._stage_completed_at:
                raise
            level, cancel_reason = _dependency_cancellation(exc)
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=level,
                logger_name=__name__,
                peer=_stage_peer(stage),
                component="inference_gateway",
                stage=stage,
                operation=stage,
                status=499,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                operation_id=logged_operation_id,
                error_type="CancelledError",
                cancel_reason=cancel_reason,
            )
            await self.send({"type": "stage.cancelled", "request_id": request_id})
            raise
        except asyncio.TimeoutError:
            if request_id in self._stage_completed_at:
                return
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=logging.ERROR,
                logger_name=__name__,
                peer=_stage_peer(stage),
                component="inference_gateway",
                stage=stage,
                operation=stage,
                status=504,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                operation_id=logged_operation_id,
                error_type="TimeoutError",
                error_message="model stage exceeded its deadline",
            )
            await self.send(
                {
                    "type": "stage.error",
                    "request_id": request_id,
                    "code": "timeout",
                    "detail": "model stage exceeded its deadline",
                    "retryable": True,
                }
            )
        except Exception as exc:
            if request_id in self._stage_completed_at:
                return
            upstream_logged_failure = (
                isinstance(exc, UpstreamStageError) and exc.upstream_logged_failure
            ) or (
                stage == "reply" and isinstance(exc, ConnectionClosed)
                and exc.rcvd is not None and exc.rcvd.code == 1011
                and exc.rcvd.reason == REPLY_FAILURE_LOGGED_CLOSE_REASON
            )
            if not upstream_logged_failure:
                logger.exception("inference gateway stage failed", extra={"stage": stage})
            code, retryable = _classify_stage_failure(exc)
            if code == "provider_unavailable":
                await self._set_stage_availability(stage, False, type(exc).__name__)
            emit_service_event(
                "omni-reply-worker",
                "dependency.call",
                level=logging.WARNING if upstream_logged_failure else logging.ERROR,
                logger_name=__name__,
                peer=_stage_peer(stage),
                component="inference_gateway",
                stage=stage,
                operation=stage,
                status=exc.status if isinstance(exc, UpstreamStageError) else 502,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                operation_id=logged_operation_id,
                error_type=type(exc).__name__,
                upstream_logged_failure=upstream_logged_failure,
            )
            await self.send(
                {
                    "type": "stage.error",
                    "request_id": request_id,
                    "code": code,
                    "detail": str(exc),
                    "retryable": retryable,
                    "availability_epoch": self.availability_epoch,
                }
            )
        finally:
            # A failed connection may leave an unclaimed reservation on Reply.
            key = self._history_keys.pop(request_id, None)
            if key and self._history_socket is not None:
                try:
                    await asyncio.wait_for(self._history_socket.send(json.dumps({"release": key})), 1)
                except (OSError, asyncio.TimeoutError, ConnectionClosed):
                    pass  # Reply expires abandoned keys independently.
            completed_at = self._stage_completed_at.pop(request_id, None)
            if completed_at is not None:
                emit_service_event(
                    "omni-reply-worker",
                    "dependency.call",
                    logger_name=__name__,
                    peer=_stage_peer(stage),
                    component="inference_gateway",
                    stage=stage,
                    operation=stage,
                    status=200,
                    duration_ms=round((completed_at - started) * 1000, 3),
                    operation_id=logged_operation_id,
                )
            flush_task = self.segment_flush_tasks.pop(request_id, None)
            if flush_task is not None:
                flush_task.cancel()
                await asyncio.gather(flush_task, return_exceptions=True)
            if speech_speculation is not None:
                self.reserved_request_ids.discard(speech_speculation[0])
                state = self.speech_speculations.get(speech_speculation[0])
                if state is not None and not state.text_completed.is_set():
                    speculation_task = self.tasks.get(state.request_id)
                    if speculation_task is not None:
                        speculation_task.cancel()
            for media_id in media_refs:
                if media_id in self.media_refcounts:
                    self.media_refcounts[media_id] = max(
                        0, self.media_refcounts[media_id] - 1
                    )

    async def _set_stage_availability(
        self,
        stage: str,
        available: bool,
        reason: str,
    ) -> None:
        if self.stage_available.get(stage) is available:
            return
        self.stage_available[stage] = available
        self.availability_epoch += 1
        await self.send(
            {
                "type": "stage.availability",
                "stage": stage,
                "available": available,
                "availability_epoch": self.availability_epoch,
                "reason": reason,
            }
        )
        if not available and stage not in self.availability_probes:
            task = asyncio.create_task(
                self._probe_stage_until_available(stage),
                name=f"inference-gateway-stage-probe:{self.session_id}:{stage}",
            )
            self.availability_probes[stage] = task
            task.add_done_callback(
                lambda completed, stage=stage: self.availability_probes.pop(
                    stage, None
                )
            )

    async def _probe_stage_until_available(self, stage: str) -> None:
        upstream = self.config.stages[stage]
        headers = (
            {"Authorization": upstream.authorization}
            if upstream.authorization
            else None
        )
        while not self.closed and not self.stage_available.get(stage, False):
            try:
                async with asyncio.timeout(2.0):
                    async with websockets.connect(
                        upstream.url,
                        additional_headers=headers,
                        max_size=16 * 1024 * 1024,
                        proxy=None,
                    ):
                        pass
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(1.0)
                continue
            await self._set_stage_availability(stage, True, "probe_succeeded")

    async def _evict_for(self, incoming_bytes: int) -> None:
        while (
            len(self.media) >= self.config.max_media_items
            or self.media_bytes + incoming_bytes > self.config.max_media_bytes
        ):
            victim = next(
                (
                    media_id
                    for media_id in self.media
                    if self.media_refcounts.get(media_id, 0) == 0
                ),
                None,
            )
            if victim is None:
                raise ValueError("gateway session media exceeds its active limit")
            removed = self.media.pop(victim)
            self.media_refcounts.pop(victim, None)
            self.media_bytes -= len(removed.payload)
            await self.send({"type": "media.evicted", "media_id": victim})

    async def _forward_stage(
        self,
        request_id: str,
        stage: str,
        payload: dict[str, Any],
        media_refs: tuple[str, ...],
        speech_speculation: tuple[str, str, str, str, int, str] | None,
    ) -> None:
        upstream = self.config.stages[stage]
        headers = (
            {"Authorization": upstream.authorization}
            if upstream.authorization
            else None
        )
        history_key = self._history_keys.get(request_id)
        if history_key is not None:
            headers = {**(headers or {}), HISTORY_HEADER: history_key}
        if stage == "brain":
            # Keep lineage bound in Gateway for the legacy Brain wire protocol.
            payload = {key: value for key, value in payload.items() if key != "log_context"}
        elif stage in {"body", "expression"}:
            payload = {**payload, "mode": ACTION_RECALL_DECISION_MODE}
        async with websockets.connect(
            upstream.url,
            additional_headers=headers,
            max_size=16 * 1024 * 1024,
            proxy=None,
        ) as socket:
            await socket.send(
                json.dumps(
                    {
                        "type": "request.start",
                        "contract_version": 2,
                        "request_id": request_id,
                        "payload": payload,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            ready = _json_object(await socket.recv())
            self._history_keys.pop(request_id, None)
            if history_key and ready.get("type") == "reply.history_audio.miss":
                await self.send({"type": "reply.history_audio.miss", "request_id": request_id})
                return
            if (
                ready.get("type") != "request.ready"
                or ready.get("request_id") != request_id
                or ready.get("contract_version") != 2
            ):
                raise RuntimeError("model stage rejected request.start")
            for media_id in media_refs:
                item = self.media[media_id]
                await socket.send(
                    json.dumps(
                        {
                            "type": "input.media",
                            "request_id": request_id,
                            "media_id": item.media_id,
                            "kind": item.kind,
                            "start_ms": item.start_ms,
                            "end_ms": item.end_ms,
                            "encoding": item.encoding,
                            "checksum": item.checksum,
                            "payload_bytes": len(item.payload),
                            "evidence_role": item.evidence_role,
                        },
                        separators=(",", ":"),
                    )
                )
                await socket.send(item.payload)
                ack = _json_object(await socket.recv())
                expected_ack = {
                    "type": "input.media.ack",
                    "request_id": request_id,
                    **item.header(),
                }
                if ack != expected_ack:
                    raise RuntimeError("model stage returned invalid media acknowledgement")
            await socket.send(
                json.dumps(
                    {"type": "request.commit", "request_id": request_id},
                    separators=(",", ":"),
                )
            )
            reply_text_parts: list[str] = []
            speech_text = (
                _ReplySpeechTextExtractor(speech_speculation[5])
                if speech_speculation is not None
                else None
            )
            speech_segmenter = (
                _ReplySpeechSegmenter(
                    max_chars=self.config.plain_reply_segment_max_chars
                )
                if speech_speculation is not None
                and self.config.adaptive_plain_reply_speech
                and speech_speculation[5]
                in {
                    "plain",
                    "plain_with_user_turn_v1",
                    "plain_with_user_transcript_v2",
                }
                and self.reply_speech is not None
                else None
            )

            async def queue_spoken_delta(speculation_id: str, delta: str) -> None:
                state = self.speech_speculations.get(speculation_id)
                if state is None:
                    return
                state.text_parts.append(delta)
                segments = (
                    speech_segmenter.feed(delta)
                    if speech_segmenter is not None
                    else ((delta,) if delta else ())
                )
                for segment in segments:
                    await state.text_queue.put(segment)
                flush_task = self.segment_flush_tasks.get(request_id)
                if speech_segmenter is None or not speech_segmenter.has_pending:
                    if flush_task is not None:
                        flush_task.cancel()
                        self.segment_flush_tasks.pop(request_id, None)
                        await asyncio.gather(flush_task, return_exceptions=True)
                    return
                if flush_task is None or flush_task.done():
                    async def flush_after_deadline() -> None:
                        await asyncio.sleep(
                            self.config.plain_reply_segment_max_delay_ms / 1000.0
                        )
                        segment = speech_segmenter.flush()
                        current = self.speech_speculations.get(speculation_id)
                        if segment and current is not None:
                            await current.text_queue.put(segment)

                    self.segment_flush_tasks[request_id] = asyncio.create_task(
                        flush_after_deadline(),
                        name=f"reply-speech-segment-flush:{request_id}",
                    )

            pending: dict[str, Any] | None = None
            next_send = 0.0

            async def send_delta(response: dict[str, Any]) -> None:
                await self.send(
                    {
                        "type": "stage.delta",
                        "request_id": request_id,
                        "response": response,
                    }
                )

            while True:
                if pending is None:
                    raw = await socket.recv()
                else:
                    # A fixed deadline also releases the last text during a pause.
                    remaining = next_send - time.monotonic()
                    try:
                        raw = await asyncio.wait_for(socket.recv(), remaining)
                    except asyncio.TimeoutError:
                        await send_delta(pending)
                        pending = None
                        next_send = time.monotonic() + _REPLY_TEXT_INTERVAL
                        continue
                event = _json_object(raw)
                event_type = event.get("type")
                response = event.get("response", {})
                text = (
                    _reply_delta_text(response)
                    if stage == "reply" and event_type == "response.delta"
                    else ""
                )
                mergeable = bool(text) and _plain_reply_chunk(response)
                if pending is not None and (
                    not mergeable or not _same_reply_stream(pending, response)
                ):
                    await send_delta(pending)
                    pending = None
                    next_send = time.monotonic() + _REPLY_TEXT_INTERVAL
                if event_type == "response.model_input":
                    model_input = event.get("model_input")
                    if not isinstance(model_input, dict):
                        raise RuntimeError(
                            "model stage returned invalid model input"
                        )
                    await self.send(
                        {
                            "type": "stage.model_input",
                            "request_id": request_id,
                            "stage": stage,
                            "model_input": model_input,
                        }
                    )
                    continue
                if event_type == "response.delta":
                    if speech_speculation is not None:
                        delta = _reply_delta_text(event.get("response"))
                        if delta and speech_text is not None:
                            try:
                                spoken_deltas = speech_text.feed(delta)
                            except ValueError:
                                self._disable_speech_speculation(
                                    speech_speculation[0],
                                    reason="reply_text_parse_failed",
                                )
                                speech_text = None
                                speech_speculation = None
                            else:
                                for spoken_delta in spoken_deltas:
                                    reply_text_parts.append(spoken_delta)
                                    await queue_spoken_delta(
                                        speech_speculation[0],
                                        spoken_delta,
                                    )
                    if mergeable and pending is not None:
                        pending["choices"][0]["delta"]["content"] += text
                    elif mergeable and time.monotonic() < next_send:
                        pending = response
                    else:
                        await send_delta(response)
                        if text:
                            next_send = time.monotonic() + _REPLY_TEXT_INTERVAL
                    continue
                if event_type == "response.completed":
                    if speech_speculation is not None:
                        (
                            speculation_id,
                            voice,
                            instruction,
                            generation_id,
                            output_epoch,
                            text_mode,
                        ) = speech_speculation
                        if speech_text is not None:
                            try:
                                spoken_deltas = speech_text.finish()
                            except ValueError:
                                self._disable_speech_speculation(
                                    speculation_id,
                                    reason="reply_text_parse_failed",
                                )
                                speech_text = None
                                speech_speculation = None
                            else:
                                for spoken_delta in spoken_deltas:
                                    reply_text_parts.append(spoken_delta)
                                    await queue_spoken_delta(
                                        speculation_id,
                                        spoken_delta,
                                    )
                        if speech_speculation is None:
                            await self.send(
                                {
                                    "type": "stage.completed",
                                    "request_id": request_id,
                                    "response": event.get("response", {}),
                                }
                            )
                            return
                        state = self.speech_speculations.get(speculation_id)
                        if state is not None:
                            if speech_segmenter is not None:
                                flush_task = self.segment_flush_tasks.pop(
                                    request_id, None
                                )
                                if flush_task is not None:
                                    flush_task.cancel()
                                    await asyncio.gather(
                                        flush_task, return_exceptions=True
                                    )
                                for segment in speech_segmenter.finish():
                                    await state.text_queue.put(segment)
                            state.text = "".join(state.text_parts).strip()
                            state.text_hash = _speculative_speech_hash(
                                text=state.text,
                                voice=state.voice,
                                instruction=state.instruction,
                                generation_id=state.generation_id,
                                output_epoch=state.output_epoch,
                            )
                            await state.text_queue.put(None)
                            state.text_completed.set()
                        else:
                            await self._start_speculative_speech(
                                source_request_id=request_id,
                                request_id=speculation_id,
                                text="".join(reply_text_parts),
                                voice=voice,
                                instruction=instruction,
                                generation_id=generation_id,
                                output_epoch=output_epoch,
                                text_mode=text_mode,
                            )
                    await self.send(
                        {
                            "type": "stage.completed",
                            "request_id": request_id,
                            "response": event.get("response", {}),
                        }
                    )
                    return
                if event_type == "error":
                    raise UpstreamStageError(
                        event.get("code", "upstream_error"),
                        event.get("detail", "model stage failed"),
                        upstream_logged_failure=(
                            stage == "reply" and event.get("upstream_logged_failure") is True
                        ),
                    )
                raise RuntimeError("model stage returned an unsupported event")


def create_inference_gateway_app(config: InferenceGatewayConfig) -> FastAPI:
    app = FastAPI(title="sglang-omni-inference-gateway", version="4")
    workload = GatewayWorkload()
    install_framex_http_logging(app, service="omni-reply-worker")
    if config.prompt_debug_token:
        from sglang_omni.serve.prompt_debug_proxy import install_prompt_debug_proxy
        install_prompt_debug_proxy(app, config)

    @app.get("/live")
    async def live() -> dict[str, object]:
        return {"ok": True, "contract": "inference-session-v4"}

    @app.get("/ready")
    async def ready() -> dict[str, object]:
        return {
            "ok": True,
            "contract": "inference-session-v4",
            "stages": {stage: True for stage in sorted(config.stages)},
            "routes": route_report(
                {name: stage.url for name, stage in config.stages.items()}
            ),
            "reply_speech": config.reply_speech is not None,
            "reply_streaming_speech": config.reply_streaming_speech is not None,
        }

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {**await ready(), "monitor": workload.monitor()}

    @app.websocket("/v1/inference-session")
    async def inference_session(websocket: WebSocket) -> None:
        session = _Session(websocket, config, workload)
        cancel_reason = None
        await websocket.accept()
        workload.connections += 1
        try:
            await session.run()
            cancel_reason = "session_closed"
        except WebSocketDisconnect as exc:
            if exc.code in {1000, 1001}:
                cancel_reason = "peer_disconnected"
        except asyncio.TimeoutError:
            await _close_with_error(websocket, "idle_timeout", "gateway receive timeout", 4408)
        except ValueError as exc:
            await _close_with_error(websocket, "invalid_request", str(exc), 4400)
        except Exception:
            logger.exception("inference gateway session failed")
            try:
                await websocket.close(code=1011)
            except RuntimeError:
                pass
        finally:
            workload.connections -= 1
            await session.close(cancel_reason=cancel_reason)

    return app


def _dependency_cancellation(exc: asyncio.CancelledError) -> tuple[int, str]:
    reason = exc.args[0] if exc.args else None
    if isinstance(reason, str) and reason in _EXPECTED_CANCEL_REASONS:
        return logging.INFO, reason
    return logging.WARNING, "unknown"


def _classify_stage_failure(exc: Exception) -> tuple[str, bool]:
    if isinstance(exc, UpstreamStageError):
        return exc.code, exc.retryable
    if isinstance(
        exc,
        (
            ConnectionError,
            OSError,
            asyncio.TimeoutError,
            websockets.exceptions.ConnectionClosed,
        ),
    ):
        return "provider_unavailable", True
    if isinstance(exc, (ValueError, json.JSONDecodeError)):
        return "upstream_protocol_error", False
    return "stage_execution_failed", False


def _optional_nonempty_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{key} must be a non-empty string or null")
    return value


def _optional_correlation_string(
    raw: dict[str, Any], key: str
) -> str | None:
    value = _optional_nonempty_string(raw, key)
    if value is not None and not valid_correlation_id(value):
        raise ValueError(f"{key} is not a valid correlation ID")
    return value


def _stage_trace_request_id(payload: dict[str, Any], operation_id: str) -> str:
    raw = payload.get("log_context")
    if raw is None:
        return correlation_id_or_digest(operation_id, prefix="legacy_operation")
    if not isinstance(raw, dict):
        raise ValueError("log_context must be an object")
    explicit = _optional_correlation_string(raw, "request_id")
    return explicit or correlation_id_or_digest(operation_id, prefix="legacy_operation")


def _stage_log_context(
    message: dict[str, Any],
    payload: dict[str, Any],
    *,
    operation_id: str,
    root_session_id: str,
    agent_session_id: str,
) -> dict[str, str]:
    """Merge compatible lineage locations under the authoritative session binding."""

    merged: dict[str, Any] = {}
    for owner, raw in (
        ("payload.log_context", payload.get("log_context")),
        ("log_context", message.get("log_context")),
    ):
        if raw is None:
            continue
        if not isinstance(raw, dict):
            raise ValueError(f"{owner} must be an object")
        merged.update(raw)
    request_id = _optional_correlation_string(merged, "request_id")
    result = {
        "request_id": request_id
        or correlation_id_or_digest(operation_id, prefix="legacy_operation"),
        "root_session_id": root_session_id,
        "agent_session_id": agent_session_id,
    }
    turn_id = _optional_correlation_string(merged, "turn_id")
    if turn_id is not None:
        result["turn_id"] = turn_id
    return result


def _stage_peer(stage: str) -> str:
    if stage == "brain":
        return "omni_task_brain"
    if stage in {"body", "expression"}:
        return "omni_action_worker"
    return "omni_reply_worker"


async def _close_with_error(
    websocket: WebSocket, code: str, detail: str, close_code: int
) -> None:
    try:
        await websocket.send_json({"type": "error", "code": code, "detail": detail})
        await websocket.close(code=close_code)
    except RuntimeError:
        pass


def _json_object(raw: str | bytes) -> dict[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RuntimeError("model stage event must be an object")
    return value


def _string(value: dict[str, Any], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return item


def _integer(value: dict[str, Any], key: str) -> int:
    item = value.get(key)
    if type(item) is not int:
        raise ValueError(f"{key} must be an integer")
    return item


def _one_of(value: dict[str, Any], key: str, allowed: set[str] | frozenset[str]) -> str:
    item = _string(value, key)
    if item not in allowed:
        raise ValueError(f"{key} is unsupported")
    return item


def _plain_reply_chunk(response: dict[str, Any]) -> bool:
    # Only combine plain text. Preserve role, usage, audio and finish events.
    choice = response["choices"][0]
    return (
        response.keys() <= {"id", "object", "created", "model", "choices"}
        and choice.keys() <= {"index", "delta", "finish_reason"}
        and choice.get("finish_reason") is None
        and choice["delta"].keys() == {"content"}
    )


def _same_reply_stream(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(
        left.get(key) == right.get(key) for key in ("id", "object", "created", "model")
    ) and left["choices"][0].get("index") == right["choices"][0].get("index")


def _reply_delta_text(value: object) -> str:
    if not isinstance(value, dict):
        return ""
    choices = value.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        return ""
    content = delta.get("content")
    return content if isinstance(content, str) else ""


class _ReplySpeechTextExtractor:
    def __init__(self, mode: str) -> None:
        self._mode = mode
        self._buffer = ""
        self._started = mode in {
            "plain",
            "plain_with_user_turn_v1",
            "plain_with_user_transcript_v2",
        }
        self._stopped = False

    def feed(self, delta: str) -> tuple[str, ...]:
        if self._mode in {
            "plain_with_user_turn_v1",
            "plain_with_user_transcript_v2",
        }:
            return self._feed_visible_before_metadata(delta)
        if self._started:
            return (delta,) if delta else ()
        self._buffer += delta
        marker = "<<TEXT>>"
        marker_index = self._buffer.find(marker)
        if marker_index >= 0:
            self._started = True
            text = self._buffer[marker_index + len(marker):].lstrip("\r\n")
            self._buffer = ""
            return (text,) if text else ()
        if "\n" not in self._buffer:
            return ()
        _plan, remainder = self._buffer.split("\n", 1)
        normalized = remainder.lstrip("\r\n")
        if len(normalized) < len(marker):
            return ()
        if not normalized.startswith(marker):
            raise ValueError("reply speech envelope marker is invalid")
        self._started = True
        self._buffer = ""
        text = normalized[len(marker):].lstrip("\r\n")
        return (text,) if text else ()

    def finish(self) -> tuple[str, ...]:
        if self._mode == "reply_envelope_v1" and not self._started:
            raise ValueError("reply speech envelope did not contain a text marker")
        if self._mode in {
            "plain_with_user_turn_v1",
            "plain_with_user_transcript_v2",
        } and self._stopped:
            return ()
        if self._started and self._buffer:
            value = self._buffer
            self._buffer = ""
            return (value,)
        return ()

    def _feed_visible_before_metadata(self, delta: str) -> tuple[str, ...]:
        if self._stopped or not delta:
            return ()
        marker = (
            "<user_transcript>"
            if self._mode == "plain_with_user_transcript_v2"
            else "<<USER_TURN_TEXT>>"
        )
        self._buffer += delta
        marker_index = self._buffer.find(marker)
        if marker_index >= 0:
            visible = self._buffer[:marker_index].rstrip("\r\n")
            self._buffer = ""
            self._stopped = True
            return (visible,) if visible else ()
        retained = _marker_prefix_suffix_length(self._buffer, marker)
        emit_length = len(self._buffer) - retained
        while emit_length > 0 and self._buffer[emit_length - 1].isspace():
            emit_length -= 1
        if emit_length <= 0:
            return ()
        visible = self._buffer[:emit_length]
        self._buffer = self._buffer[emit_length:]
        return (visible,)


def _marker_prefix_suffix_length(value: str, marker: str) -> int:
    maximum = min(len(value), len(marker) - 1)
    for length in range(maximum, 0, -1):
        if value.endswith(marker[:length]):
            return length
    return 0


class _ReplySpeechSegmenter:
    """Release natural sentences while bounding punctuation-free buffering."""

    _BOUNDARY = re.compile(r".*?(?:[。！？!?；;]+|\n+)", re.DOTALL)

    def __init__(self, *, max_chars: int) -> None:
        self._max_chars = max_chars
        self._buffer = ""

    def feed(self, delta: str) -> tuple[str, ...]:
        self._buffer += delta
        segments: list[str] = []
        while match := self._BOUNDARY.match(self._buffer):
            segment = match.group(0)
            self._buffer = self._buffer[len(segment):]
            if segment.strip():
                segments.append(segment)
        if len(self._buffer) > self._max_chars:
            split_at = max(
                self._buffer.rfind(mark, 0, self._max_chars + 1)
                for mark in ("，", ",", "：", ":", " ")
            )
            split_at = split_at + 1 if split_at >= 0 else self._max_chars
            segment = self._buffer[:split_at]
            self._buffer = self._buffer[split_at:]
            if segment.strip():
                segments.append(segment)
        return tuple(segments)

    @property
    def has_pending(self) -> bool:
        return bool(self._buffer.strip())

    def flush(self) -> str | None:
        if not self._buffer.strip():
            self._buffer = ""
            return None
        segment = self._buffer
        self._buffer = ""
        return segment

    def finish(self) -> tuple[str, ...]:
        if not self._buffer:
            return ()
        segment = self._buffer
        self._buffer = ""
        return (segment,) if segment.strip() else ()


def _speculative_speech_hash(
    *,
    text: str,
    voice: str,
    instruction: str,
    generation_id: str,
    output_epoch: int,
) -> str:
    text = text.strip()
    text_hash = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    payload = json.dumps(
        {
            "text_hash": text_hash,
            "voice": voice,
            "instruction": instruction,
            "generation_id": generation_id,
            "output_epoch": output_epoch,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()
