"""Continuous Timeline v3 raw-window detector backed by the Omni client."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from framex_event_policy.windows import DetectionWindow, WindowEvent
from PIL import Image

from sglang_omni.client.types import GenerateRequest
from sglang_omni.serve.model_io import get_model_io_recorder
from sglang_omni.serve.runtime_monitor import WorkloadSnapshot
from sglang_omni.serve.request_log_context import (
    RequestLogContext,
    model_request_log,
)
from sglang_omni.utils.framex_service_logs import (
    correlation_id_or_digest,
    emit_service_event,
    new_request_id,
)
from sglang_omni.utils.model_trace_logs import emit_model_trace

from .artifacts import TimelineArtifactRecorder
from .diagnostics import log_diagnostic
from .contracts import (
    TimelineDiscontinuity,
    TimelineMediaChunk,
    TimelineSessionStart,
)
from .direct_e50 import (
    DirectE50Profile,
    build_direct_e50_prefill_request,
    build_direct_e50_request,
    encode_hc_video_mp4,
    parse_direct_e50_output,
)
from .parser import ModelOutputError, parse_event_output
from .partial30 import PARTIAL30_EVENT_SUMMARIES, PARTIAL30_PROTOCOL
from .event1115 import (
    EVENT1115_PROTOCOL,
    event1115_names,
    event1115_names_from_agent_snapshot,
    parse_event1115_output,
)
from .catalog import EVENT_ID_SET, EVENT_SUMMARIES
from .window import EventDetectionWindow, EventWindowAssembler


logger = logging.getLogger(__name__)

ConfirmCancellation = Callable[[str], Awaitable[None]]

DIRECT_E50_PREFILL_TIMEOUT_SECONDS = 30.0
EVENT1115_INFERENCE_INTERVAL_MS = 500


def resolve_timeline_interval_ms(
    protocol: str, inference_interval_ms: int | None, window_ms: int
) -> int:
    first_hit_1s = protocol == EVENT1115_PROTOCOL
    if inference_interval_ms is None:
        inference_interval_ms = EVENT1115_INFERENCE_INTERVAL_MS if first_hit_1s else 3_000
    allowed_intervals = (EVENT1115_INFERENCE_INTERVAL_MS,) if first_hit_1s else (1_000, 3_000)
    if inference_interval_ms not in allowed_intervals or window_ms != 10_000:
        raise ValueError(
            f"timeline cadence must be one of {list(allowed_intervals)} ms "
            "with a 10000 ms history window"
        )
    return inference_interval_ms


class CompletionClient(Protocol):
    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> Any: ...

    async def prefill_completion_prefix(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
    ) -> bool: ...

    async def abort_and_wait(self, request_id: str) -> None: ...


@dataclass(frozen=True)
class _WindowWork:
    generation: int
    stream_epoch: int
    window: EventDetectionWindow
    enqueued_at: float = field(default_factory=time.perf_counter)
    request_id: str = field(default_factory=new_request_id)


@dataclass(frozen=True)
class _ModelFailure:
    error: BaseException


_DetectionResult = DetectionWindow
_ModelOutput = _DetectionResult | _ModelFailure


@dataclass(frozen=True)
class _QueuedOutput:
    generation: int
    output: _ModelOutput
    log_context: RequestLogContext | None = None


class SglangClientTimelineDetectionModel:
    """Ingest continuously and coalesce event inference to the latest window."""

    def __init__(
        self,
        client: CompletionClient,
        start: TimelineSessionStart,
        *,
        model_version: str,
        serving_model_id: str | None = None,
        direct_profile: DirectE50Profile | None = None,
        max_attempts: int = 2,
        inference_interval_ms: int | None = None,
        window_ms: int = 10_000,
        max_window_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        if not model_version.strip():
            raise ValueError("timeline model_version is required")
        if max_attempts <= 0:
            raise ValueError("timeline max_attempts must be positive")
        resolved_model_id = (serving_model_id or start.model_id).strip()
        if not resolved_model_id:
            raise ValueError("timeline serving_model_id is required")
        if start.prompt_snapshot is not None:
            direct_profile = DirectE50Profile.from_environment(
                start.prompt_snapshot,
                model_id=resolved_model_id,
                model_version=model_version,
            )
            binding = start.prompt_snapshot.binding
            if (
                binding.model_id != resolved_model_id
                or binding.model_version != model_version
            ):
                emit_service_event(
                    "omni-event-worker",
                    "prompt.binding.drift",
                    level=logging.WARNING,
                    logger_name=__name__,
                    root_session_id=start.root_session_id or start.session_id,
                    release_id=start.prompt_snapshot.release_id,
                    bundle_sha256=start.prompt_snapshot.bundle_sha256,
                    bound_model_id=binding.model_id,
                    bound_model_version=binding.model_version,
                    serving_model_id=resolved_model_id,
                    serving_model_version=model_version,
                )
        if direct_profile is None:
            raise ValueError(
                "timeline v3 requires Agent prompt_snapshot or an explicit "
                "debug profile"
            )
        first_hit_1s = direct_profile.protocol == EVENT1115_PROTOCOL
        inference_interval_ms = resolve_timeline_interval_ms(
            direct_profile.protocol, inference_interval_ms, window_ms
        )
        if max_window_bytes <= 0:
            raise ValueError("timeline max_window_bytes must be positive")
        self._client = client
        self._start = start
        self._direct_e50 = direct_profile
        self._inference_interval_ms = inference_interval_ms
        self._event1115_names = (
            event1115_names_from_agent_snapshot(
                direct_profile.system_prompt,
                start.prompt_snapshot.event_registry_json,
                start.prompt_snapshot.event_codebook_csv,
            )
            if first_hit_1s and start.prompt_snapshot is not None
            else event1115_names(direct_profile.system_prompt) if first_hit_1s
            else None
        )
        self.model_id = resolved_model_id
        self.model_version = model_version
        self.prompt_version = self._direct_e50.prompt_version
        self._artifacts = TimelineArtifactRecorder.from_environment(
            start=start,
            model_version=model_version,
            prompt_version=self.prompt_version,
        )
        # V25/R10 was trained with the complete trailing C=(T-3s,T] as the
        # decision range, even though the service is called every second.
        self._attribution_duration_ms = 1_000 if first_hit_1s else 3_000
        self._max_attempts = max_attempts
        self._assembler = EventWindowAssembler(
            audio_format=start.audio_format,
            current_duration_ms=self._attribution_duration_ms,
            history_duration_ms=window_ms - self._attribution_duration_ms,
            current_frame_count=2 if first_hit_1s else 6,
            allow_frame_reuse=True,
            allow_stale_current_frame_fallback=not first_hit_1s,
            window_stride_ms=inference_interval_ms,
            max_buffer_bytes=max_window_bytes,
            window_event_sink=self._artifacts.record_window_event,
        )
        self._decoded_video_frames: OrderedDict[tuple[int, int], Image.Image] = OrderedDict()
        self._windows: asyncio.Queue[_WindowWork] = asyncio.Queue(maxsize=1)
        self._outputs: asyncio.Queue[_QueuedOutput] = asyncio.Queue(maxsize=1)
        self.output_log_context: RequestLogContext | None = None
        self._worker: asyncio.Task[None] | None = None
        self._active_window = False
        self._warming = False
        self._cancel_task: asyncio.Task[None] | None = None
        self._cancellation_unconfirmed = False
        self.on_unconfirmed_cancellation: (
            Callable[[str, ConfirmCancellation | None], None] | None
        ) = None
        self._generation = 0
        self._started = False
        self._closed = False

    async def start(self, request: TimelineSessionStart) -> None:
        if self._closed:
            raise RuntimeError("timeline model is closed")
        if request != self._start:
            raise ValueError("timeline model start contract changed")
        if self._started:
            return
        self._started = True
        self._warming = True
        try:
            await self._prewarm_direct_e50_prefix()
        finally:
            self._warming = False
        self._worker = asyncio.create_task(
            self._run_inference(),
            name=f"timeline-inference-{request.session_id}",
        )

    def workload_snapshot(self) -> WorkloadSnapshot | None:
        """Read on the owning event loop without consuming or renewing work.

        Active spans dequeue through output publication (including retries,
        shared-backend waiting and cancellation cleanup), across generations.
        Prefix prefill is initialization until it needs cancellation cleanup.
        Buffered completed outputs and waiting consumers do not count as work.
        """
        if self._cancellation_unconfirmed:
            return None
        cancelling = self._cancel_task is not None and not self._cancel_task.done()
        return WorkloadSnapshot(
            active=int(self._active_window or cancelling),
            pending=self._windows.qsize(),
            warming=self._warming,
        )

    async def _settle_backend_cancellation(self, request_id: str) -> None:
        # Keep the acknowledgment alive if the task awaiting it is cancelled again.
        self._cancel_task = asyncio.create_task(self._abort_and_confirm(request_id))
        await asyncio.shield(self._cancel_task)

    async def _abort_and_confirm(self, request_id: str) -> None:
        confirm = getattr(self._client, "abort_and_wait", None)
        try:
            if callable(confirm):
                await confirm(request_id)
                return
            abort = getattr(self._client, "abort", None)
            if callable(abort):
                await abort(request_id)
            raise RuntimeError("timeline client does not support confirmed cancellation")
        except (Exception, asyncio.CancelledError):
            if self.on_unconfirmed_cancellation is None:
                self._cancellation_unconfirmed = True
            else:
                self.on_unconfirmed_cancellation(
                    request_id, confirm if callable(confirm) else None
                )
            logger.warning(
                "timeline backend cancellation unconfirmed request_id=%s",
                request_id,
                exc_info=True,
            )

    async def _prewarm_direct_e50_prefix(self) -> bool:
        profile = self._direct_e50
        prefill = getattr(self._client, "prefill_completion_prefix", None)
        if profile is None or not callable(prefill):
            return False
        logical_request_id = (
            f"timeline:{self._start.session_id}:{self._start.observer_epoch}:"
            "prefix-prefill"
        )
        request_id = f"{logical_request_id}:{new_request_id()}"
        request = build_direct_e50_prefill_request(
            profile=profile,
            model_id=self.model_id,
            session_id=self._start.session_id,
            logical_request_id=logical_request_id,
        )
        started = time.perf_counter()
        try:
            ready = bool(
                await asyncio.wait_for(
                    prefill(request, request_id=request_id),
                    timeout=DIRECT_E50_PREFILL_TIMEOUT_SECONDS,
                )
            )
        except asyncio.CancelledError:
            await self._settle_backend_cancellation(request_id)
            raise
        except Exception as exc:
            await self._settle_backend_cancellation(request_id)
            logger.warning(
                "timeline prefix prefill failed session_id=%s request_id=%s "
                "error=%s",
                self._start.session_id,
                request_id,
                type(exc).__name__,
                exc_info=True,
            )
            return False
        logger.info(
            "timeline prefix prefill complete session_id=%s request_id=%s "
            "prompt_version=%s prewarmed=%s elapsed_ms=%.1f",
            self._start.session_id,
            request_id,
            profile.prompt_version,
            ready,
            (time.perf_counter() - started) * 1_000,
        )
        return ready

    async def append(self, chunk: TimelineMediaChunk) -> None:
        if not self._started or self._closed:
            raise RuntimeError("timeline model is not active")
        for window in self._assembler.append(chunk):
            self._replace_pending_window(
                _WindowWork(self._generation, chunk.stream_epoch, window)
            )

    async def next_observations(self) -> _DetectionResult:
        while True:
            queued = await self._outputs.get()
            self._outputs.task_done()
            if queued.generation == self._generation:
                break
        self.output_log_context = queued.log_context
        output = queued.output
        if isinstance(output, _ModelFailure):
            raise RuntimeError("timeline event inference failed") from output.error
        return output

    async def discontinuity(self, event: TimelineDiscontinuity) -> None:
        log_diagnostic(
            "discontinuity", session_id=self._start.session_id,
            observer_epoch=self._start.observer_epoch,
            stream_epoch=event.new_stream_epoch,
            old_stream_epoch=event.old_stream_epoch, reason=event.reason,
            pending_windows=self._windows.qsize(),
        )
        self._artifacts.record_window_event(
            {
                "status": "discontinuity",
                "old_stream_epoch": event.old_stream_epoch,
                "new_stream_epoch": event.new_stream_epoch,
                "reason": event.reason,
            }
        )
        self._generation += 1
        self._assembler.clear()
        self._decoded_video_frames.clear()
        _drain(self._windows)
        _drain(self._outputs)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._assembler.clear()
        self._decoded_video_frames.clear()
        worker = self._worker
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        self._worker = None
        if self._cancel_task is not None:
            await asyncio.shield(self._cancel_task)
        _drain(self._windows)
        _drain(self._outputs)
        await asyncio.to_thread(self._artifacts.close)

    def _replace_pending_window(self, work: _WindowWork) -> None:
        self._log_work("window_enqueued", work)
        try:
            self._windows.put_nowait(work)
            return
        except asyncio.QueueFull:
            replaced = self._windows.get_nowait()
            self._windows.task_done()
            self._log_work(
                "window_skipped", replaced, reason="superseded_before_inference",
                replacement_window_id=work.window.end_ms,
                queue_wait_ms=(time.perf_counter() - replaced.enqueued_at) * 1000,
            )
            self._artifacts.record_window_event(
                {
                    "status": "skipped",
                    "reason": "superseded_before_inference",
                    "stream_epoch": replaced.stream_epoch,
                    "start_ms": replaced.window.start_ms,
                    "current_start_ms": replaced.window.current_start_ms,
                    "end_ms": replaced.window.end_ms,
                }
            )
        self._windows.put_nowait(work)

    async def _run_inference(self) -> None:
        try:
            while True:
                work = await self._windows.get()
                self._active_window = True
                try:
                    self._log_work(
                        "inference_started", work,
                        queue_wait_ms=(time.perf_counter() - work.enqueued_at) * 1000,
                    )
                    observations = await self._detect(work)
                    if work.generation == self._generation:
                        await self._publish_output(work.generation, observations, self._window_log_context(work))
                    else:
                        self._log_work(
                            "inference_result_discarded", work,
                            reason="stream_generation_changed",
                        )
                except asyncio.CancelledError:
                    self._log_work("inference_cancelled", work)
                    raise
                except BaseException as exc:
                    self._log_work(
                        "inference_failed", work, error_type=type(exc).__name__,
                    )
                    if work.generation == self._generation:
                        await self._publish_output(work.generation, _ModelFailure(exc), self._window_log_context(work))
                finally:
                    self._active_window = False
                    self._windows.task_done()
        except asyncio.CancelledError:
            raise

    async def _publish_output(self, generation: int, result: _ModelOutput,
                              context: RequestLogContext | None = None) -> None:
        output = _QueuedOutput(generation, result, context)
        await self._outputs.put(output)

    def _log_work(self, stage: str, work: _WindowWork, **fields: Any) -> None:
        log_diagnostic(
            stage, session_id=self._start.session_id,
            observer_epoch=self._start.observer_epoch, stream_epoch=work.stream_epoch,
            window_id=work.window.end_ms,
            request_id=(
                f"timeline:{self._start.session_id}:{self._start.observer_epoch}:"
                f"{work.stream_epoch}:{work.window.end_ms}"
            ),
            **fields,
        )

    def _window_log_context(self, work: _WindowWork) -> RequestLogContext:
        """A frozen window operation survives retries and the output queue."""
        window_id = (f"timeline:{self._start.session_id}:{self._start.observer_epoch}:"
                     f"{work.stream_epoch}:{work.window.end_ms}")
        return RequestLogContext(
            request_id=work.request_id,
            root_session_id=correlation_id_or_digest(
                self._start.root_session_id or self._start.session_id, prefix="legacy_root"),
            turn_id=correlation_id_or_digest(window_id, prefix="window"),
            agent_session_id=correlation_id_or_digest(
                self._start.agent_session_id or self._start.session_id, prefix="legacy_agent"),
        )

    async def _detect(self, work: _WindowWork) -> _DetectionResult:
        last_error: ModelOutputError | None = None
        logical_request_id = (
            f"timeline:{self._start.session_id}:{self._start.observer_epoch}:"
            f"{work.stream_epoch}:{work.window.end_ms}"
        )
        input_started = time.perf_counter()
        frames = (*work.window.history_frames, *work.window.current_frames)
        video_mp4 = encode_hc_video_mp4(
            frames,
            fps=self._direct_e50.video_fps,
            preset="ultrafast" if self._event1115_names is not None else "veryfast",
            frame_cache=(
                self._decoded_video_frames
                if self._event1115_names is not None
                else None
            ),
        )
        image_jpegs: tuple[bytes, ...] = ()
        input_build_ms = (time.perf_counter() - input_started) * 1_000
        for attempt in range(self._max_attempts):
            request = build_direct_e50_request(
                profile=self._direct_e50,
                model_id=self.model_id,
                session_id=self._start.session_id,
                window=work.window,
                video_mp4=video_mp4,
                retry=attempt > 0,
                logical_request_id=logical_request_id,
                contract_version=self._start.contract_version,
                observer_epoch=self._start.observer_epoch,
                stream_epoch=work.stream_epoch,
            )
            self._log_work(
                "model_request_submitted", work, attempt=attempt + 1,
                prompt_version=self.prompt_version, model_version=self.model_version,
                start_ms=work.window.start_ms,
                current_start_ms=work.window.current_start_ms,
                first_frame_ms=frames[0].start_ms if frames else None,
                last_frame_ms=frames[-1].start_ms if frames else None,
                history_frames=len(work.window.history_frames),
                current_frames=len(work.window.current_frames),
                audio_status=work.window.audio_status.value,
                assembled_audio_start_ms=work.window.audio_start_ms,
                submitted_audio=bool(request.metadata.get("audios")),
                submitted_audio_start_ms=request.metadata.get("audio_start_ms"),
                submitted_videos=len(request.metadata.get("videos", [])),
                submitted_images=len(request.metadata.get("images", [])),
                input_build_ms=round(input_build_ms, 1),
            )
            log_context = self._window_log_context(work)
            emit_model_trace(
                "diagnostic",
                "agent.request.received",
                component="timeline_detection",
                request_id=log_context.request_id,
                invocation_id=work.request_id,
                sequence=1,
                root_session_id=log_context.root_session_id,
                agent_session_id=log_context.agent_session_id,
                turn_id=log_context.turn_id,
                attempt=attempt + 1,
                agent_request={
                    "session_id": self._start.session_id,
                    "observer_epoch": self._start.observer_epoch,
                    "stream_epoch": work.stream_epoch,
                    "window": {
                        "start_ms": work.window.start_ms,
                        "current_start_ms": work.window.current_start_ms,
                        "end_ms": work.window.end_ms,
                        "evidence_mode": work.window.evidence_mode,
                        "audio_status": work.window.audio_status.value,
                    },
                    "media": [
                        {
                            "sequence": frame.sequence,
                            "kind": frame.kind.value,
                            "start_ms": frame.start_ms,
                            "end_ms": frame.end_ms,
                            "encoding": frame.encoding,
                            "payload_bytes": len(frame.payload),
                        }
                        for frame in frames
                    ],
                    "prompt_snapshot": self._start.prompt_snapshot,
                },
            )
            emit_model_trace(
                "diagnostic",
                "model.input.prepared",
                component="timeline_detection",
                request_id=log_context.request_id,
                invocation_id=work.request_id,
                sequence=2,
                root_session_id=log_context.root_session_id,
                agent_session_id=log_context.agent_session_id,
                turn_id=log_context.turn_id,
                attempt=attempt + 1,
                model_id=self.model_id,
                model_version=self.model_version,
                model_input=request,
                input_prepare_ms=round(input_build_ms, 3),
            )
            emit_model_trace(
                "diagnostic",
                "model.request.started",
                component="timeline_detection",
                request_id=log_context.request_id,
                invocation_id=work.request_id,
                sequence=3,
                root_session_id=log_context.root_session_id,
                agent_session_id=log_context.agent_session_id,
                turn_id=log_context.turn_id,
                attempt=attempt + 1,
                model_id=self.model_id,
                model_version=self.model_version,
                input_prepare_ms=round(input_build_ms, 3),
            )
            # Client-supplied session and window coordinates can repeat on reconnect.
            model_operation_id = f"{logical_request_id}:{work.request_id}:{attempt + 1}"
            archive_context = {
                "request_id": log_context.request_id,
                "provider_request_id": model_operation_id,
                "root_session_id": log_context.root_session_id,
                "agent_session_id": log_context.agent_session_id,
                "turn_id": log_context.turn_id,
                "window_id": f"{work.stream_epoch}:{work.window.end_ms}",
                "attempt": attempt + 1,
                "model_id": self.model_id,
                "model_version": self.model_version,
                "release_id": (
                    self._start.prompt_snapshot.release_id
                    if self._start.prompt_snapshot is not None
                    else None
                ),
                "prompt_snapshot_sha256": (
                    self._start.prompt_snapshot.bundle_sha256
                    if self._start.prompt_snapshot is not None
                    else None
                ),
            }
            self._artifacts.record_attempt_input(
                stream_epoch=work.stream_epoch, window=work.window,
                attempt=attempt + 1, request=request,
                video_mp4=video_mp4, image_jpegs=image_jpegs,
            )
            inference_started = time.perf_counter()
            archive_started = time.time()
            try:
                async with model_request_log(
                    "omni-event-worker",
                    "timeline_model_call",
                    log_context,
                    operation_id=model_operation_id,
                    logger_name=__name__,
                    summary_fields={
                        "model_id": self.model_id,
                        "model_version": self.model_version,
                        "prompt_release_id": archive_context["release_id"],
                        "window_id": archive_context["window_id"],
                        "attempt": attempt + 1,
                        "input_prepare_ms": round(input_build_ms, 3),
                    },
                ):
                    try:
                        result = await self._client.completion(
                            request,
                            request_id=model_operation_id,
                        )
                    except (Exception, asyncio.CancelledError):
                        # A failed stage can report before parallel stages
                        # finish handling the coordinator's best-effort abort.
                        await self._settle_backend_cancellation(model_operation_id)
                        raise
            except (Exception, asyncio.CancelledError) as exc:
                get_model_io_recorder("event").record(
                    stage="event",
                    input_value=request,
                    output_value={
                        "error_type": type(exc).__name__,
                        "detail": str(exc),
                    },
                    context=archive_context,
                    status=(
                        "cancelled"
                        if isinstance(exc, asyncio.CancelledError)
                        else "error"
                    ),
                    started_at=archive_started,
                )
                self._artifacts.record_attempt_result(
                    stream_epoch=work.stream_epoch, window=work.window,
                    attempt=attempt + 1,
                    result={
                        "status": "cancelled" if isinstance(exc, asyncio.CancelledError) else "model_failure",
                        "error_type": type(exc).__name__,
                        "request_id": model_operation_id,
                        "raw_output": None,
                    },
                )
                emit_model_trace(
                    "diagnostic",
                    "model.response.received",
                    component="timeline_detection",
                    request_id=log_context.request_id,
                    invocation_id=work.request_id,
                    sequence=4,
                    root_session_id=log_context.root_session_id,
                    agent_session_id=log_context.agent_session_id,
                    turn_id=log_context.turn_id,
                    attempt=attempt + 1,
                    status=(
                        "cancelled"
                        if isinstance(exc, asyncio.CancelledError)
                        else "error"
                    ),
                    model_output={
                        "error_type": type(exc).__name__,
                        "detail": str(exc),
                    },
                    model_inference_ms=round(
                        (time.perf_counter() - inference_started) * 1000.0, 3
                    ),
                )
                raise
            get_model_io_recorder("event").record(
                stage="event",
                input_value=request,
                output_value=result,
                context=archive_context,
                status="success",
                started_at=archive_started,
            )
            inference_ms = (time.perf_counter() - inference_started) * 1_000
            raw_output = str(result.text)
            emit_model_trace(
                "diagnostic",
                "model.response.received",
                component="timeline_detection",
                request_id=log_context.request_id,
                invocation_id=work.request_id,
                sequence=4,
                root_session_id=log_context.root_session_id,
                agent_session_id=log_context.agent_session_id,
                turn_id=log_context.turn_id,
                attempt=attempt + 1,
                status="success",
                model_output=raw_output,
                usage=(
                    result.usage.to_dict()
                    if getattr(result, "usage", None) is not None
                    else None
                ),
                weight_version=getattr(result, "weight_version", None),
                model_inference_ms=round(inference_ms, 3),
            )
            try:
                if self._event1115_names is not None:
                    event_ids = parse_event1115_output(
                        raw_output,
                        allowed_event_ids=frozenset(self._event1115_names),
                    )
                elif self._direct_e50 is not None:
                    event_ids = parse_direct_e50_output(raw_output, allowed_event_ids=self._direct_e50.allowed_event_ids)
                else:
                    event_ids = parse_event_output(raw_output)
            except ModelOutputError as exc:
                last_error = exc
                self._artifacts.record_attempt_result(
                    stream_epoch=work.stream_epoch, window=work.window,
                    attempt=attempt + 1,
                    result={
                        "status": "invalid_output", "raw_output": raw_output,
                        "error_type": type(exc).__name__,
                        "request_id": model_operation_id,
                        "inference_ms": inference_ms,
                    },
                )
                self._log_work(
                    "inference_invalid_output", work, attempt=attempt + 1,
                    raw_output=raw_output[:512], error_type=type(exc).__name__,
                    inference_ms=round(inference_ms, 1),
                )
                logger.warning(
                    "timeline invalid output request_id=%s attempt=%d prompt=%s error=%s",
                    logical_request_id,
                    attempt + 1,
                    self.prompt_version,
                    exc,
                )
                continue
            logger.info(
                "timeline inference complete request_id=%s attempt=%d "
                "input_layout=%s visual_preprocess=%s "
                "history_frames=%d current_frames=%d input_build_ms=%.1f "
                "inference_ms=%.1f total_ms=%.1f raw_output=%r",
                logical_request_id,
                attempt + 1,
                (
                    "single_continuous_hc_native_video"
                    if self._direct_e50 is not None
                    else "ordered_hc_images"
                ),
                (
                    f"dynamic-native-video(max_pixels={self._direct_e50.video_max_pixels})"
                    if self._direct_e50 is not None
                    else f"fixed-images({MODEL_IMAGE_WIDTH}x{MODEL_IMAGE_HEIGHT})"
                ),
                len(work.window.history_frames),
                len(work.window.current_frames),
                input_build_ms,
                inference_ms,
                input_build_ms + inference_ms,
                raw_output,
            )
            events = tuple(
                WindowEvent(
                    event_type=event_id,
                    summary=(
                        self._event1115_names[event_id]
                        if self._event1115_names is not None
                        else PARTIAL30_EVENT_SUMMARIES[event_id]
                        if self._direct_e50.protocol == PARTIAL30_PROTOCOL
                        else EVENT_SUMMARIES[event_id]
                    ),
                )
                for event_id in event_ids
            )
            detection_window = DetectionWindow(
                session_id=self._start.session_id,
                identity_epoch=self._start.identity_epoch,
                observer_epoch=self._start.observer_epoch,
                stream_epoch=work.stream_epoch,
                window_sequence=work.window.end_ms // self._inference_interval_ms,
                evidence_start_ms=work.window.start_ms,
                evidence_end_ms=work.window.end_ms,
                model_id=self.model_id,
                model_version=self.model_version,
                evidence_mode=work.window.evidence_mode,
                audio_status=work.window.audio_status.value,
                events=events,
            )
            artifact_result = {
                "status": "raw_events" if event_ids else "no_event",
                "raw_output": raw_output,
                "parsed_event_ids": event_ids,
                "events": [
                    {"event_type": event.event_type, "summary": event.summary}
                    for event in events
                ],
                "input_build_ms": input_build_ms,
                "inference_ms": inference_ms,
                "total_ms": input_build_ms + inference_ms,
                "usage": (
                    getattr(result, "usage").to_dict()
                    if getattr(result, "usage", None) is not None
                    else None
                ),
                "weight_version": getattr(result, "weight_version", None),
                "window_result": detection_window.to_wire(),
            }
            emit_model_trace(
                "diagnostic",
                "event.resolved",
                component="timeline_detection",
                request_id=log_context.request_id,
                invocation_id=work.request_id,
                sequence=5,
                root_session_id=log_context.root_session_id,
                agent_session_id=log_context.agent_session_id,
                turn_id=log_context.turn_id,
                attempt=attempt + 1,
                event_result=artifact_result,
            )
            self._log_work(
                "inference_result", work, attempt=attempt + 1,
                status=artifact_result["status"], raw_output=raw_output[:512],
                parsed_event_ids=event_ids,
                events=artifact_result["events"],
                input_build_ms=round(input_build_ms, 1),
                inference_ms=round(inference_ms, 1),
                total_ms=round(input_build_ms + inference_ms, 1),
                enqueued_to_result_ms=round(
                    (time.perf_counter() - work.enqueued_at) * 1000, 1
                ),
            )
            if self._artifacts.record_all:
                self._artifacts.record_attempt_result(
                    stream_epoch=work.stream_epoch, window=work.window,
                    attempt=attempt + 1, result=artifact_result,
                )
            elif event_ids:
                try:
                    self._artifacts.record_event_call(
                        stream_epoch=work.stream_epoch,
                        window=work.window,
                        attempt=attempt + 1,
                        request=request,
                        video_mp4=video_mp4,
                        image_jpegs=image_jpegs,
                        audio_wav=(
                            base64.b64decode(request.metadata["audios"][0].split(",", 1)[1])
                            if request.metadata.get("audios")
                            else None
                        ),
                        result=artifact_result,
                    )
                except Exception:
                    logger.exception(
                        "timeline event artifact enqueue failed "
                        "request_id=%s attempt=%d",
                        logical_request_id,
                        attempt + 1,
                    )
            return detection_window
        raise ModelOutputError(
            f"model did not return usable event JSON after {self._max_attempts} "
            f"attempts: {last_error}"
        )

def _drain(queue: asyncio.Queue[Any]) -> None:
    while True:
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        queue.task_done()
