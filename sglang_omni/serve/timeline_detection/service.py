"""Private WebSocket transport for continuous timeline detection."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
from collections import deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Any

from framex_event_policy.windows import DetectionWindow

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse
from starlette.websockets import WebSocketDisconnect

from sglang_omni.serve.http_request_logs import install_framex_http_logging
from sglang_omni.serve.runtime_monitor import WorkloadSnapshot
from .client_model import ConfirmCancellation, SglangClientTimelineDetectionModel
from .contracts import (
    CONTRACT_VERSION,
    MediaKind,
    TimelineDiscontinuity,
    TimelineMediaChunk,
    TimelineSessionStart,
)
from .session import TimelineDetectionModel, TimelineDetectionSession
from .diagnostics import TimelineIngressDiagnostics
from sglang_omni.utils.framex_service_logs import (
    correlation_id_or_digest,
    adopt_request_id,
    bind_service_log_context,
    emit_service_event,
    new_request_id,
    valid_correlation_id,
)
from sglang_omni.utils.model_trace_logs import emit_model_trace


TimelineModelFactory = Callable[[TimelineSessionStart], TimelineDetectionModel]
CANCELLATION_RETRY_SECONDS = 1.0


@dataclass(frozen=True)
class _MediaWork:
    chunk: TimelineMediaChunk


@dataclass(frozen=True)
class _DiscontinuityWork:
    event: TimelineDiscontinuity
    applied: asyncio.Future[None]


_Work = _MediaWork | _DiscontinuityWork


class _TimelineRequestError(ValueError):
    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code


def create_timeline_detection_app(
    model_factory: TimelineModelFactory,
    *,
    token: str,
    max_chunk_bytes: int = 8 * 1024 * 1024,
    max_pending_chunks: int = 64,
    max_pending_bytes: int = 128 * 1024 * 1024,
    cleanup_failure_ttl_seconds: float = 300,
) -> FastAPI:
    if not token:
        raise ValueError("timeline-detection service token is required")
    if min(max_chunk_bytes, max_pending_chunks, max_pending_bytes) <= 0:
        raise ValueError("timeline service queue limits must be positive")
    if not 0 < cleanup_failure_ttl_seconds < float("inf"):
        raise ValueError("timeline cleanup failure TTL must be positive and finite")
    # Strong references include starting models and models still closing after
    # their socket goes away.
    models: dict[object, TimelineDetectionModel] = {}
    starting_models: set[object] = set()
    cleanup_failed_at: float | None = None
    cleanup_tasks: set[asyncio.Task[None]] = set()
    unconfirmed_cancellations: dict[str, ConfirmCancellation | None] = {}
    cancellation_retry: asyncio.Task[None] | None = None

    async def retry_cancellations() -> None:
        while any(confirm is not None for confirm in unconfirmed_cancellations.values()):
            await asyncio.sleep(CANCELLATION_RETRY_SECONDS)
            for request_id, confirm in tuple(unconfirmed_cancellations.items()):
                if confirm is None:
                    continue
                try:
                    await confirm(request_id)
                except Exception:
                    # Coordinator logs the failed confirmation. Keep this ID
                    # pending so no later poll can infer idle from an empty set.
                    continue
                unconfirmed_cancellations.pop(request_id, None)

    def record_unconfirmed_cancellation(
        request_id: str, confirm: ConfirmCancellation | None
    ) -> None:
        nonlocal cancellation_retry
        unconfirmed_cancellations[request_id] = confirm
        if confirm is not None and (cancellation_retry is None or cancellation_retry.done()):
            cancellation_retry = asyncio.create_task(retry_cancellations())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if cancellation_retry is not None:
                cancellation_retry.cancel()
                await asyncio.gather(cancellation_retry, return_exceptions=True)

    app = FastAPI(title="sglang-omni-timeline-detection", version="1", lifespan=lifespan)
    install_framex_http_logging(app, service="omni-event-worker")

    def cleanup_failure_blocks_monitor() -> bool:
        return cleanup_failed_at is not None and (
            monotonic() - cleanup_failed_at < cleanup_failure_ttl_seconds
            or any(not task.done() for task in cleanup_tasks)
        )

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, f"Bearer {token}"):
            raise HTTPException(status_code=404, detail="not found")
        snapshot = None
        if not unconfirmed_cancellations and not cleanup_failure_blocks_monitor():
            snapshot = _workload_snapshot(models, warming=bool(starting_models))
        return JSONResponse({
            "ok": True,
            "contract_version": CONTRACT_VERSION,
            "monitor": snapshot.to_monitor("window_task") if snapshot is not None else None,
        })

    @app.websocket("/v1/timeline")
    async def timeline(websocket: WebSocket) -> None:
        supplied = websocket.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, f"Bearer {token}"):
            await websocket.close(code=4404)
            return
        await websocket.accept()
        connection_request_id = new_request_id()
        root_session_id: str | None = None
        agent_session_id: str | None = None
        phase = "session_start"
        session: TimelineDetectionSession | None = None
        model: TimelineDetectionModel | None = None
        model_key = object()
        started = False
        close_task: asyncio.Task[None] | None = None
        start_task: asyncio.Task[None] | None = None
        receive_task: asyncio.Task[dict[str, Any]] | None = None
        startup_frames: deque[dict[str, Any]] = deque()
        reported_error: Exception | None = None
        worker: asyncio.Task[None] | None = None
        observation_worker: asyncio.Task[None] | None = None
        diagnostic_worker: asyncio.Task[None] | None = None
        diagnostics: TimelineIngressDiagnostics | None = None
        close_reason = "closed"
        work_queue: asyncio.Queue[_Work] = asyncio.Queue(max_pending_chunks)
        send_lock = asyncio.Lock()
        pending_bytes = 0

        async def close_model() -> None:
            nonlocal close_task, cleanup_failed_at
            if model is None:
                return
            if close_task is None:
                # A later cleanup does not reopen an expired failure interval.
                if not cleanup_failure_blocks_monitor():
                    cleanup_failed_at = None

                async def cleanup() -> None:
                    nonlocal cleanup_failed_at
                    try:
                        # Session.close skips models whose start failed. The app
                        # owns every constructed model, including that case.
                        if started and session is not None:
                            await session.close()
                        else:
                            await model.close()
                    except BaseException:
                        cleanup_failed_at = monotonic()
                        raise
                    finally:
                        models.pop(model_key, None)

                close_task = asyncio.create_task(cleanup())
                cleanup_tasks.add(close_task)
                close_task.add_done_callback(cleanup_tasks.discard)
                # Retrieve failures even if a repeated handler cancellation
                # detaches the waiter; awaiting the task still raises normally.
                close_task.add_done_callback(
                    lambda task: task.exception() if not task.cancelled() else None
                )
            await asyncio.shield(close_task)

        async def send_json(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def receive_frame() -> dict[str, Any]:
            nonlocal receive_task
            if startup_frames:
                return startup_frames.popleft()
            if receive_task is not None:
                frame = await receive_task
                receive_task = None
                return frame
            return await websocket.receive()

        def raise_if_disconnected(frame: dict[str, Any]) -> None:
            if frame["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(frame["code"], frame.get("reason"))

        async def report_model_failure(exc: BaseException) -> None:
            while not work_queue.empty():
                pending = work_queue.get_nowait()
                if (
                    isinstance(pending, _DiscontinuityWork)
                    and not pending.applied.done()
                ):
                    pending.applied.set_exception(exc)
                work_queue.task_done()
            try:
                await send_json(
                    {
                        "type": "error",
                        "code": "model_failure",
                        "detail": "timeline model inference failed",
                    }
                )
                await websocket.close(code=1011)
            except (RuntimeError, WebSocketDisconnect):
                pass

        async def run_model() -> None:
            nonlocal pending_bytes
            assert session is not None
            try:
                while True:
                    work = await work_queue.get()
                    try:
                        if isinstance(work, _MediaWork):
                            await session.append(work.chunk)
                            if diagnostics is not None:
                                diagnostics.processed(work.chunk)
                        else:
                            await session.discontinuity(work.event)
                            if diagnostics is not None:
                                diagnostics.reset(work.event.new_stream_epoch)
                            if not work.applied.done():
                                work.applied.set_result(None)
                    except Exception as exc:
                        if (
                            isinstance(work, _DiscontinuityWork)
                            and not work.applied.done()
                        ):
                            work.applied.set_exception(exc)
                        raise
                    finally:
                        if isinstance(work, _MediaWork):
                            pending_bytes -= len(work.chunk.payload)
                        work_queue.task_done()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await report_model_failure(exc)
                raise

        async def send_observations() -> None:
            assert session is not None
            try:
                while True:
                    window = await session.next_observations()
                    context = session.output_log_context
                    with bind_service_log_context(
                        request_id=context.request_id if context else connection_request_id,
                        root_session_id=start.root_session_id or start.session_id,
                        agent_session_id=start.agent_session_id or start.session_id,
                        turn_id=context.turn_id if context else None,
                    ):
                        payload = window.to_wire()
                        if context is not None:
                            payload["log_context"] = {
                                "request_id": context.request_id,
                                "root_session_id": context.root_session_id,
                                "agent_session_id": (
                                    context.agent_session_id
                                    or start.agent_session_id
                                    or start.session_id
                                ),
                                "turn_id": context.turn_id,
                            }
                        send_started = time.perf_counter()
                        await send_json(payload)
                        response_send_ms = round(
                            (time.perf_counter() - send_started) * 1000.0, 3
                        )
                        emit_model_trace(
                            "diagnostic",
                            "agent.response.sent",
                            component="timeline_detection",
                            request_id=(
                                context.request_id
                                if context is not None
                                else connection_request_id
                            ),
                            invocation_id=(
                                context.request_id
                                if context is not None
                                else connection_request_id
                            ),
                            sequence=6,
                            root_session_id=start.root_session_id
                            or start.session_id,
                            agent_session_id=start.agent_session_id
                            or start.session_id,
                            turn_id=context.turn_id if context else None,
                            transport="websocket",
                            agent_response=payload,
                            response_send_ms=response_send_ms,
                        )
                        emit_service_event(
                            "omni-event-worker",
                            "timeline.window.sent",
                            logger_name=__name__,
                            root_session_id=(
                                start.root_session_id or start.session_id
                            ),
                            operation="timeline_window",
                            operation_id=context.turn_id if context else None,
                            window_id=window.evidence_end_ms,
                            observer_epoch=window.observer_epoch,
                            stream_epoch=window.stream_epoch,
                            status=200,
                            duration_ms=response_send_ms,
                            event_count=len(window.events),
                            model_id=start.model_id,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await report_model_failure(exc)
                raise

        try:
            first = _object(await websocket.receive_json(), "session.start")
            if "request_id" in first:
                connection_request_id = adopt_request_id(first["request_id"])[0]
            legacy_session_id = _log_id(first, "session_id")
            root_session_id = _log_id(first, "root_session_id") or legacy_session_id
            agent_session_id = _log_id(first, "agent_session_id") or legacy_session_id
            start = _start_from_json(first)
            root_session_id = start.root_session_id or start.session_id
            agent_session_id = start.agent_session_id or start.session_id
            emit_service_event(
                "omni-event-worker",
                "ws.connected",
                logger_name=__name__,
                request_id=connection_request_id,
                root_session_id=start.root_session_id or start.session_id,
                agent_session_id=start.agent_session_id or start.session_id,
                connection_type="timeline",
            )
            model = model_factory(start)
            if isinstance(model, SglangClientTimelineDetectionModel):
                model.on_unconfirmed_cancellation = record_unconfirmed_cancellation
            models[model_key] = model
            session = TimelineDetectionSession(start, model)
            starting_models.add(model_key)
            start_task = asyncio.create_task(session.start())
            start_task.add_done_callback(lambda _: starting_models.discard(model_key))
            receive_task = asyncio.create_task(websocket.receive())
            startup_bytes = 0
            while True:
                completed, _ = await asyncio.wait(
                    (start_task, receive_task), return_when=asyncio.FIRST_COMPLETED
                )
                if receive_task in completed:
                    frame = receive_task.result()
                    raise_if_disconnected(frame)
                    # Preserve pipelined frames for the normal protocol parser.
                    startup_bytes += len(frame.get("bytes") or b"") + len(
                        (frame.get("text") or "").encode("utf-8")
                    )
                    if (
                        len(startup_frames) >= max_pending_chunks
                        or startup_bytes > max_pending_bytes
                    ):
                        raise _TimelineRequestError(
                            "media_queue_full", "timeline startup queue is full"
                        )
                    startup_frames.append(frame)
                    receive_task = asyncio.create_task(websocket.receive())
                if start_task in completed:
                    break
            await start_task
            started = True
            diagnostics = TimelineIngressDiagnostics(start)
            diagnostic_worker = asyncio.create_task(
                diagnostics.run(lambda: (work_queue.qsize(), pending_bytes)),
                name=f"timeline-ingress-diagnostics-{start.session_id}",
            )
            worker = asyncio.create_task(
                run_model(),
                name=f"timeline-media-{start.session_id}",
            )
            observation_worker = asyncio.create_task(
                send_observations(),
                name=f"timeline-observations-{start.session_id}",
            )
            await send_json(
                {
                    "type": "session.ready",
                    "session_id": start.session_id,
                    "identity_epoch": start.identity_epoch,
                    "observer_epoch": start.observer_epoch,
                    "stream_epoch": start.stream_epoch,
                    "next_sequence": start.next_sequence,
                    "contract_version": start.contract_version,
                    "root_session_id": start.root_session_id or start.session_id,
                    "agent_session_id": start.agent_session_id or start.session_id,
                    **(
                        {
                            "prompt_release_id": start.prompt_snapshot.release_id,
                            "prompt_bundle_sha256": start.prompt_snapshot.bundle_sha256,
                        }
                        if start.prompt_snapshot is not None else {}
                    ),
                }
            )
            while True:
                phase = "message"
                frame = await receive_frame()
                raise_if_disconnected(frame)
                message = _object(json.loads(frame["text"]), "timeline message")
                message_type = message.get("type")
                if message_type == "media":
                    phase = "media"
                    declared_bytes = _integer(message, "payload_bytes")
                    if declared_bytes <= 0 or declared_bytes > max_chunk_bytes:
                        raise _TimelineRequestError(
                            "media_size_limit", "payload_bytes is outside the service limit"
                        )
                    frame = await receive_frame()
                    raise_if_disconnected(frame)
                    payload = frame["bytes"]
                    if len(payload) != declared_bytes:
                        raise _TimelineRequestError(
                            "media_length_mismatch", "binary payload length does not match header"
                        )
                    if pending_bytes + declared_bytes > max_pending_bytes:
                        raise _TimelineRequestError(
                            "media_pending_byte_limit", "timeline pending media exceeds byte limit"
                        )
                    chunk = _chunk_from_json(message, payload)
                    try:
                        work_queue.put_nowait(_MediaWork(chunk))
                    except asyncio.QueueFull as exc:
                        raise _TimelineRequestError(
                            "media_queue_full", "timeline pending media queue is full"
                        ) from exc
                    pending_bytes += declared_bytes
                    diagnostics.received(chunk)
                    await send_json(
                        {
                            "type": "media.ack",
                            "observer_epoch": start.observer_epoch,
                            "sequence": _integer(message, "sequence"),
                        }
                    )
                elif message_type == "discontinuity":
                    phase = "discontinuity"
                    event = _discontinuity_from_json(message)
                    applied = asyncio.get_running_loop().create_future()
                    await work_queue.put(_DiscontinuityWork(event, applied))
                    await applied
                    await send_json(
                        {
                            "type": "discontinuity.ack",
                            "observer_epoch": start.observer_epoch,
                            "stream_epoch": event.new_stream_epoch,
                        }
                    )
                elif message_type == "session.close":
                    phase = "session_close"
                    # A media ACK means the server accepted ownership. Drain
                    # every accepted item before acknowledging a graceful close.
                    await work_queue.join()
                    if worker is not None and worker.done():
                        await worker
                    if observation_worker is not None:
                        observation_worker.cancel()
                        await asyncio.gather(
                            observation_worker, return_exceptions=True
                        )
                        observation_worker = None
                    if worker is not None:
                        worker.cancel()
                        await asyncio.gather(worker, return_exceptions=True)
                        worker = None
                    await close_model()
                    await send_json(
                        {
                            "type": "session.closed",
                            "observer_epoch": start.observer_epoch,
                        }
                    )
                    await websocket.close(code=1000)
                    await receive_frame()
                    return
                else:
                    raise _TimelineRequestError(
                        "unsupported_message",
                        f"unsupported timeline message type: {message_type!r}",
                    )
        except WebSocketDisconnect:
            close_reason = "peer_disconnected"
            return
        except asyncio.CancelledError:
            close_reason = "server_cancelled"
            raise
        except ValueError as exc:
            reported_error = exc
            close_reason = "invalid_request"
            if isinstance(exc, _TimelineRequestError):
                reason_code = exc.reason_code
            elif isinstance(exc, json.JSONDecodeError):
                reason_code = "invalid_json"
            else:
                reason_code = f"invalid_{phase}"
            emit_service_event(
                "omni-event-worker",
                "ws.request.failed",
                level=logging.WARNING,
                logger_name=__name__,
                request_id=connection_request_id,
                root_session_id=root_session_id,
                agent_session_id=agent_session_id,
                phase=phase,
                reason_code=reason_code,
                close_code=4400,
                error_type=(
                    "ValueError" if isinstance(exc, _TimelineRequestError) else type(exc).__name__
                ),
            )
            try:
                await send_json(
                    {"type": "error", "code": "invalid_request", "detail": str(exc)}
                )
                await websocket.close(code=4400)
            except (RuntimeError, WebSocketDisconnect):
                pass
        except Exception as exc:
            reported_error = exc
            close_reason = "internal_error"
            emit_service_event(
                "omni-event-worker",
                "ws.request.failed",
                level=logging.ERROR,
                logger_name=__name__,
                request_id=connection_request_id,
                root_session_id=root_session_id,
                agent_session_id=agent_session_id,
                phase=phase,
                reason_code="internal_error",
                close_code=1011,
                error_type=type(exc).__name__,
            )
            try:
                await websocket.close(code=1011)
            except (RuntimeError, WebSocketDisconnect):
                pass
        finally:
            try:
                startup_tasks = [
                    task for task in (start_task, receive_task) if task is not None
                ]
                for task in startup_tasks:
                    if not task.done():
                        task.cancel()
                if startup_tasks:
                    await asyncio.gather(*startup_tasks, return_exceptions=True)
                if diagnostic_worker is not None:
                    diagnostic_worker.cancel()
                    await asyncio.gather(diagnostic_worker, return_exceptions=True)
                if diagnostics is not None:
                    diagnostics.report(
                        reason="closed", pending_chunks=work_queue.qsize(),
                        pending_bytes=pending_bytes,
                    )
                if observation_worker is not None:
                    observation_worker.cancel()
                    await asyncio.gather(observation_worker, return_exceptions=True)
                if worker is not None:
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
            finally:
                existing_close_task = close_task
                try:
                    await close_model()
                except Exception as exc:
                    # The graceful close path already reported this task's failure.
                    if existing_close_task is None or exc is not reported_error:
                        raise
            if session is not None:
                emit_service_event(
                    "omni-event-worker",
                    "ws.closed",
                    logger_name=__name__,
                    request_id=connection_request_id,
                    root_session_id=start.root_session_id or start.session_id,
                    reason=close_reason,
                )

    return app


def _workload_snapshot(
    models: dict[object, TimelineDetectionModel],
    *,
    warming: bool = False,
) -> WorkloadSnapshot | None:
    active = pending = 0
    for model in models.values():
        try:
            read = getattr(model, "workload_snapshot", None)
            snapshot = read() if callable(read) else None
        except Exception:
            return None
        if not isinstance(snapshot, WorkloadSnapshot):
            return None
        active += snapshot.active
        pending += snapshot.pending
        warming = warming or snapshot.warming
    return WorkloadSnapshot(active, pending, warming)


def _start_from_json(raw: dict[str, Any]) -> TimelineSessionStart:
    if raw.get("type") != "session.start":
        raise _TimelineRequestError(
            "expected_session_start", "first message must be session.start"
        )
    if "result_mode" in raw:
        raise _TimelineRequestError(
            "legacy_result_mode", "timeline v3 does not accept result_mode"
        )
    from sglang_omni.serve.agent_prompt_snapshot import decode_timeline_prompt_snapshot
    model_id = _string(raw, "model_id")
    session_id = _string(raw, "session_id")
    root_session_id = _optional_string(raw, "root_session_id")
    agent_session_id = _optional_string(raw, "agent_session_id")
    if raw.get("prompt_snapshot") is None:
        raise _TimelineRequestError(
            "prompt_snapshot_missing", "timeline session requires Agent prompt_snapshot"
        )
    from .event1115 import event1115_names_from_agent_snapshot
    try:
        prompt_snapshot = decode_timeline_prompt_snapshot(raw["prompt_snapshot"])
        event1115_names_from_agent_snapshot(
            prompt_snapshot.system_prompt,
            prompt_snapshot.event_registry_json,
            prompt_snapshot.event_codebook_csv,
        )
    except ValueError as exc:
        raise _TimelineRequestError("prompt_snapshot_invalid", str(exc)) from exc
    contract_version = _integer(raw, "contract_version")
    if contract_version != CONTRACT_VERSION:
        raise _TimelineRequestError("contract_version", "unsupported timeline contract version")
    return TimelineSessionStart(
        session_id=session_id,
        identity_epoch=_integer(raw, "identity_epoch"),
        stream_epoch=_integer(raw, "stream_epoch"),
        audio_format=_string(raw, "audio_format"),
        video_format=_string(raw, "video_format"),
        model_id=model_id,
        observer_epoch=_integer(raw, "observer_epoch"),
        next_sequence=_integer(raw, "next_sequence"),
        contract_version=contract_version,
        prompt_snapshot=prompt_snapshot,
        root_session_id=root_session_id or correlation_id_or_digest(
            session_id, prefix="legacy_root"
        ),
        agent_session_id=agent_session_id or correlation_id_or_digest(
            session_id, prefix="legacy_agent"
        ),
    )


def _log_id(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    return value if isinstance(value, str) and valid_correlation_id(value) else None


def _chunk_from_json(raw: dict[str, Any], payload: bytes) -> TimelineMediaChunk:
    return TimelineMediaChunk(
        session_id=_string(raw, "session_id"),
        identity_epoch=_integer(raw, "identity_epoch"),
        stream_epoch=_integer(raw, "stream_epoch"),
        sequence=_integer(raw, "sequence"),
        kind=MediaKind(_string(raw, "kind")),
        start_ms=_integer(raw, "start_ms"),
        end_ms=_integer(raw, "end_ms"),
        encoding=_string(raw, "encoding"),
        payload=payload,
        observer_epoch=_integer(raw, "observer_epoch"),
    )


def _discontinuity_from_json(raw: dict[str, Any]) -> TimelineDiscontinuity:
    return TimelineDiscontinuity(
        session_id=_string(raw, "session_id"),
        identity_epoch=_integer(raw, "identity_epoch"),
        old_stream_epoch=_integer(raw, "old_stream_epoch"),
        new_stream_epoch=_integer(raw, "new_stream_epoch"),
        reason=_string(raw, "reason"),
        observer_epoch=_integer(raw, "observer_epoch"),
    )


def _object(raw: Any, name: str) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    return raw


def _optional_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{key} must be a non-empty string or null")
    return value


def _string(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def _integer(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if type(value) is not int:
        raise ValueError(f"{key} must be an integer")
    return value
