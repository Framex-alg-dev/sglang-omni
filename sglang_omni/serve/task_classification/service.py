"""Private authenticated HTTP service for the model-1 turn router."""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from contextlib import nullcontext
from functools import partial
from typing import Any

import msgpack
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask
from starlette.websockets import WebSocketDisconnect

from sglang_omni.profiler.decision_timing import emit_decision_timing
from sglang_omni.serve.route_report import route_report
from sglang_omni.serve.agent_prompt_snapshot import decode_router_prompt_snapshot
from sglang_omni.serve.http_request_logs import install_framex_http_logging
from sglang_omni.serve.request_log_context import (
    RequestLogContext,
    model_request_log,
    payload_request_log_context,
    websocket_request_log,
)
from sglang_omni.serve.runtime_monitor import ClassificationWorkload, DecisionWorkload
from sglang_omni.serve.streaming_request import (
    receive_streamed_request,
    run_until_websocket_disconnect,
)
from sglang_omni.utils.framex_service_logs import emit_service_event, new_request_id
from sglang_omni.utils.model_trace_logs import emit_model_trace

from .contracts import (
    CONTRACT_VERSION,
    DEFAULT_ROUTER_PROFILE,
    SUPPORTED_CONTRACT_VERSIONS,
    SUPPORTED_ROUTER_PROFILES,
    ClassificationMediaRef,
    TaskClassificationRequest,
)
from .pipeline import InvalidRouteOutput, TaskClassificationPipeline

logger = logging.getLogger(__name__)


def create_task_classification_app(
    pipeline: TaskClassificationPipeline,
    *,
    token: str,
    decision_url: str | None = None,
    max_body_bytes: int = 128 * 1024 * 1024,
    decision_workload: DecisionWorkload | None = None,
) -> FastAPI:
    if not token:
        raise ValueError("task-classification service token is required")
    if max_body_bytes <= 0:
        raise ValueError("max_body_bytes must be positive")

    app = FastAPI(
        title="sglang-omni-turn-router",
        version="7",
    )
    install_framex_http_logging(app, service="omni-reply-worker")
    workload = (
        decision_workload.classification
        if decision_workload is not None
        else ClassificationWorkload()
    )
    classify_payload = partial(_classify_payload, workload=workload)

    def authenticate(request: Request) -> None:
        if not hmac.compare_digest(
            request.headers.get("authorization", ""), f"Bearer {token}"
        ):
            raise HTTPException(status_code=404, detail="not found")

    from sglang_omni.serve.prompt_debug import install_router_debug

    install_router_debug(
        app, pipeline=pipeline, authenticate=authenticate, invoke=classify_payload
    )

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        authenticate(request)
        return JSONResponse(
            {
                "ok": True,
                "contract": f"turn-router.v{CONTRACT_VERSION}",
                "contract_version": CONTRACT_VERSION,
                "supported_contract_versions": list(SUPPORTED_CONTRACT_VERSIONS),
                "router_profiles": list(SUPPORTED_ROUTER_PROFILES),
                **({"routes": route_report({"decision": decision_url})}
                   if decision_url is not None else {}),
                "default_router_profile": DEFAULT_ROUTER_PROFILE,
                "monitor": (
                    await decision_workload.monitor()
                    if decision_workload is not None
                    else workload.snapshot().to_monitor("classification_request")
                ),
            }
        )

    @app.post("/v1/task-classification")
    async def classify(request: Request) -> JSONResponse:
        authenticate(request)
        body = await _read_envelope(request, max_body_bytes=max_body_bytes)
        try:
            context = _classification_log_context(body)
            payload = await classify_payload(
                pipeline,
                body,
                transport="http",
                context=context,
            )
            return JSONResponse(
                payload,
                background=BackgroundTask(
                    _emit_response_sent,
                    payload,
                    "http",
                    context,
                ),
            )
        except InvalidRouteOutput as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.websocket("/v1/task-classification/realtime")
    async def classify_realtime(websocket: WebSocket) -> None:
        request_id = new_request_id()
        context = None
        try:
            streamed = await receive_streamed_request(
                websocket,
                expected_authorization=f"Bearer {token}",
                max_media_items=16,
                max_total_bytes=max_body_bytes,
            )
            if streamed is None:
                return
            request_id = streamed.request_id
            body = dict(streamed.payload)
            body["media"] = [
                {
                    "media_id": item.media_id,
                    "kind": item.kind,
                    "start_ms": item.start_ms,
                    "end_ms": item.end_ms,
                    "encoding": item.encoding,
                    "checksum": item.checksum,
                    "payload": item.payload,
                    "evidence_role": item.evidence_role,
                }
                for item in streamed.media
            ]
            context = _classification_log_context(
                body, fallback_request_id=request_id
            )
            async with websocket_request_log(
                "omni-reply-worker",
                "task_classification_realtime",
                context,
                operation_id=request_id,
                logger_name=__name__,
            ):
                result = await run_until_websocket_disconnect(
                    websocket,
                    classify_payload(
                        pipeline,
                        body,
                        transport="websocket",
                        context=context,
                    ),
                )
                await websocket.send_json(
                    {
                        "type": "response.completed",
                        "request_id": streamed.request_id,
                        "response": result,
                    }
                )
                _emit_response_sent(result, "websocket", context)
        except WebSocketDisconnect:
            return
        except (InvalidRouteOutput, ValueError) as exc:
            emit_service_event(
                "omni-reply-worker",
                "ws.request.failed",
                level=logging.WARNING,
                logger_name=__name__,
                request_id=request_id,
                root_session_id=(
                    context.root_session_id if context is not None else None
                ),
                turn_id=context.turn_id if context is not None else None,
                agent_session_id=(
                    context.agent_session_id if context is not None else None
                ),
                operation="task_classification",
                status=400,
                error_type=type(exc).__name__,
            )
            await websocket.send_json(
                {
                    "type": "error",
                    "request_id": request_id,
                    "code": "invalid_request",
                    "detail": str(exc),
                }
            )
            await websocket.close(code=4400)

    return app


async def _classify_payload(
    pipeline: TaskClassificationPipeline,
    body: dict[str, Any],
    *,
    transport: str = "internal",
    context: RequestLogContext | None = None,
    workload: ClassificationWorkload | None = None,
) -> dict[str, Any]:
    context = context or _classification_log_context(body)
    async with model_request_log(
        "omni-reply-worker",
        "task_classification",
        context,
        operation_id=(
            body.get("request_id")
            if isinstance(body.get("request_id"), str)
            else context.request_id
        ),
        logger_name=__name__,
    ):
        return await _classify_payload_with_context(
            pipeline,
            body,
            transport=transport,
            context=context,
            workload=workload,
        )


def _classification_log_context(
    body: dict[str, Any], *, fallback_request_id: str | None = None
) -> RequestLogContext:
    body_request_id = body.get("request_id")
    if isinstance(body_request_id, str):
        fallback_request_id = body_request_id
    elif fallback_request_id is None:
        fallback_request_id = ""
    fallback_session_id = body.get("session_id")
    if not isinstance(fallback_session_id, str):
        fallback_session_id = None
    fallback_turn_id = body.get("turn_id")
    if not isinstance(fallback_turn_id, str):
        fallback_turn_id = None
    return payload_request_log_context(
        body,
        fallback_request_id=fallback_request_id,
        fallback_root_session_id=fallback_session_id,
        fallback_turn_id=fallback_turn_id,
        fallback_agent_session_id=fallback_session_id,
    )


async def _classify_payload_with_context(
    pipeline: TaskClassificationPipeline,
    body: dict[str, Any],
    *,
    transport: str,
    context: RequestLogContext,
    workload: ClassificationWorkload | None = None,
) -> dict[str, Any]:
    classification_request = _request_from_json(body)
    metadata = _timing_metadata(classification_request)
    started = time.perf_counter()
    emit_model_trace(
        "reply",
        "agent.request.received",
        component="turn_router",
        request_id=context.request_id,
        sequence=1,
        root_session_id=context.root_session_id or classification_request.session_id,
        agent_session_id=context.agent_session_id or classification_request.session_id,
        session_id=classification_request.session_id,
        turn_id=context.turn_id or classification_request.turn_id,
        transport=transport,
        agent_request=body,
    )
    emit_decision_timing(
        "decision_request_received",
        request_id=classification_request.request_id,
        metadata=metadata,
        component="turn_router",
        transport=transport,
        input_mode="audio" if classification_request.media else "text",
    )
    try:
        with workload.track() if workload is not None else nullcontext():
            result = await pipeline.classify(classification_request)
    except asyncio.CancelledError:
        emit_decision_timing(
            "decision_response_completed",
            request_id=classification_request.request_id,
            metadata=metadata,
            component="turn_router",
            status="cancelled",
            transport=transport,
            server_total_ms=round(
                (time.perf_counter() - started) * 1000.0,
                3,
            ),
        )
        raise
    except Exception as exc:
        emit_decision_timing(
            "decision_response_completed",
            request_id=classification_request.request_id,
            metadata=metadata,
            component="turn_router",
            status="error",
            error_type=type(exc).__name__,
            transport=transport,
            server_total_ms=round(
                (time.perf_counter() - started) * 1000.0,
                3,
            ),
        )
        raise
    response = {
        "contract_version": result.contract_version,
        "request_id": result.request_id,
        "session_id": result.session_id,
        "turn_id": result.turn_id,
        "identity_epoch": result.identity_epoch,
        "input_revision": result.input_revision,
        "route_token": result.route_token.value,
        "route": result.route.value,
        "route_code": result.route_code,
        "needs_mcp": result.needs_mcp,
        "needs_multimodal": result.needs_multimodal,
        "output_directive": result.output_directive.value,
        "task_directive": result.task_directive.value,
        "media_directive": result.media_directive.value,
        "response_locale": result.response_locale,
        "request_cue": (
            {
                "verb": result.request_cue.verb,
                "object": result.request_cue.object,
                "language": result.request_cue.language,
            }
            if result.request_cue is not None
            else None
        ),
        "model_id": result.model_id,
        "model_version": result.model_version,
    }
    completed_metadata = {
        **metadata,
        "model": result.model_id,
        "model_version": result.model_version,
    }
    server_total_ms = (time.perf_counter() - started) * 1000.0
    emit_decision_timing(
        "decision_response_completed",
        request_id=classification_request.request_id,
        metadata=completed_metadata,
        component="turn_router",
        status="success",
        transport=transport,
        route_code=result.route_code,
        server_total_ms=round(server_total_ms, 3),
    )
    emit_model_trace(
        "reply",
        "router.resolved",
        component="turn_router",
        request_id=context.request_id,
        sequence=5,
        root_session_id=context.root_session_id or classification_request.session_id,
        agent_session_id=context.agent_session_id or classification_request.session_id,
        session_id=classification_request.session_id,
        turn_id=context.turn_id or classification_request.turn_id,
        route_code=result.route_code,
        route=result.route.value,
        route_token=result.route_token.value,
        needs_mcp=result.needs_mcp,
        needs_multimodal=result.needs_multimodal,
        server_total_ms=round(server_total_ms, 3),
    )
    return response


def _timing_metadata(request: TaskClassificationRequest) -> dict[str, Any]:
    return {
        "task": "turn_router",
        "trace_id": request.request_id,
        "operation_id": request.request_id,
        "classification_id": request.request_id,
        "session_id": request.session_id,
        "turn_id": request.turn_id,
        "logical_request_id": request.turn_id,
        "identity_epoch": request.identity_epoch,
        "input_revision": request.input_revision,
        "audio_count": len(request.media),
        "media_count": len(request.media),
        "router_profile": request.router_profile,
        "stage": "router",
    }


def _emit_response_sent(
    response: dict[str, Any],
    transport: str,
    context: RequestLogContext,
) -> None:
    request_id = response.get("request_id")
    if not isinstance(request_id, str) or not request_id:
        return
    metadata = {
        "task": "turn_router",
        "trace_id": request_id,
        "operation_id": request_id,
        "classification_id": request_id,
        "session_id": response.get("session_id"),
        "turn_id": response.get("turn_id"),
        "logical_request_id": response.get("turn_id"),
        "identity_epoch": response.get("identity_epoch"),
        "input_revision": response.get("input_revision"),
        "model": response.get("model_id"),
        "model_version": response.get("model_version"),
        "stage": "router",
    }
    emit_decision_timing(
        "decision_response_sent",
        request_id=request_id,
        metadata=metadata,
        component="turn_router",
        transport=transport,
        response_chunk_count=1,
    )
    emit_model_trace(
        "reply",
        "agent.response.sent",
        component="turn_router",
        request_id=context.request_id,
        sequence=6,
        root_session_id=context.root_session_id or response.get("session_id"),
        agent_session_id=context.agent_session_id or response.get("session_id"),
        session_id=response.get("session_id"),
        turn_id=context.turn_id or response.get("turn_id"),
        transport=transport,
        agent_response=response,
    )


def create_decision_services_app(
    *,
    classifier_app: FastAPI,
    brain_app: FastAPI,
) -> FastAPI:
    """Expose both task contracts while classifier and Brain share one runtime."""

    app = FastAPI(
        title="sglang-omni-decision-services",
        version="7",
    )
    install_framex_http_logging(app, service="omni-reply-worker")
    app.mount("/classifier", classifier_app)
    app.mount("/brain", brain_app)
    return app


async def _read_envelope(request: Request, *, max_body_bytes: int) -> dict[str, Any]:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_body_bytes:
                raise HTTPException(status_code=413, detail="request body too large")
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail="invalid content-length"
            ) from exc
    body = await request.body()
    if len(body) > max_body_bytes:
        raise HTTPException(status_code=413, detail="request body too large")
    try:
        payload = msgpack.unpackb(body, raw=False, strict_map_key=False)
    except (ValueError, msgpack.ExtraData) as exc:
        raise HTTPException(status_code=400, detail="invalid msgpack body") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="request body must be an object")
    return payload


def _request_from_json(raw: dict[str, Any]) -> TaskClassificationRequest:
    required_fields = {
        "contract_version",
        "request_id",
        "session_id",
        "turn_id",
        "identity_epoch",
        "input_revision",
        "text",
        "media",
        "router_history",
        "brain1_capabilities",
        "brain2_capabilities",
        "has_active_agent",
        "pending_confirmation",
        "follow_up_required",
    }
    optional_fields = {
        "router_profile",
        "prompt_snapshot",
        "log_context",
    }
    if not required_fields.issubset(raw) or not set(raw).issubset(
        required_fields | optional_fields
    ):
        raise ValueError("turn-router request fields are invalid")
    media_raw = raw["media"]
    if not isinstance(media_raw, list):
        raise ValueError("media must be an array")
    history = raw["router_history"]
    if not isinstance(history, list) or not all(
        isinstance(item, dict) for item in history
    ):
        raise ValueError("router_history must be an object array")
    return TaskClassificationRequest(
        request_id=_string(raw, "request_id"),
        session_id=_string(raw, "session_id"),
        turn_id=_string(raw, "turn_id"),
        identity_epoch=_integer(raw, "identity_epoch"),
        input_revision=_integer(raw, "input_revision"),
        text=_optional_string(raw, "text"),
        media=tuple(_media_ref(item) for item in media_raw),
        router_history=tuple(dict(item) for item in history),
        brain1_capabilities=_string(raw, "brain1_capabilities"),
        brain2_capabilities=_string(raw, "brain2_capabilities"),
        has_active_agent=_boolean(raw, "has_active_agent"),
        pending_confirmation=_boolean(raw, "pending_confirmation"),
        follow_up_required=_boolean(raw, "follow_up_required"),
        router_profile=(
            _string(raw, "router_profile")
            if "router_profile" in raw
            else DEFAULT_ROUTER_PROFILE
        ),
        prompt_snapshot=(
            decode_router_prompt_snapshot(raw["prompt_snapshot"])
            if "prompt_snapshot" in raw
            else None
        ),
        contract_version=_integer(raw, "contract_version"),
    )


def _media_ref(raw: Any) -> ClassificationMediaRef:
    if not isinstance(raw, dict):
        raise ValueError("media item must be an object")
    return ClassificationMediaRef(
        media_id=_string(raw, "media_id"),
        kind=_string(raw, "kind"),
        start_ms=_integer(raw, "start_ms"),
        end_ms=_integer(raw, "end_ms"),
        encoding=_string(raw, "encoding"),
        checksum=_string(raw, "checksum"),
        payload=_bytes(raw, "payload"),
    )


def _string(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _optional_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be a string or null")
    return value


def _integer(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value


def _boolean(raw: dict[str, Any], key: str) -> bool:
    value = raw.get(key)
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def _bytes(raw: dict[str, Any], key: str) -> bytes:
    value = raw.get(key)
    if not isinstance(value, bytes):
        raise ValueError(f"{key} must be bytes")
    return value
