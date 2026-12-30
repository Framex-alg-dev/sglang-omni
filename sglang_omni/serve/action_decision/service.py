"""Authenticated Action Omni service with exact two-token decoding."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from enum import Enum
from threading import Lock
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import JSONResponse

from sglang_omni.client.types import GenerateRequest, Message, SamplingParams
from sglang_omni.serve.http_request_logs import install_framex_http_logging
from sglang_omni.serve.model_io import get_model_io_recorder
from sglang_omni.serve.streaming_request import (
    ACTION_RECALL_DECISION_MODE,
    CONFIRMED_STREAM_CANCEL,
    StreamedMedia,
    StreamedRequest,
    StreamedRequestAlreadyCancelled,
    StreamedRequestCancelFailed,
    media_data_uri,
    serve_streamed_requests,
)
from sglang_omni.utils.structured_logs import emit_structured_log
from sglang_omni.utils.model_trace_logs import emit_model_trace, sample_cls_model_trace
from sglang_omni.utils.framex_service_logs import (
    adopt_request_id,
    bind_service_log_context,
    correlation_id_or_digest,
    emit_service_event,
    valid_correlation_id,
)

from . import r14_audio
from .catalog import ActionCatalogRegistry, ActionEntry, ResolvedCatalog
from .contracts import ActionDecision, ActionDecisionRequest, DecisionChannel
from .prompt import build_system_prompt
from .speech_window import PERSONA_PROFILES
from .speech_audio import ACTION_AUDIO_ROLES, AVATAR_FOCUS_ROLE, is_exact_silence
from .model_input import user_message_content
from .requested_action import parse_requested_action
from .recall_audit import input_snapshot, recall_variant
from .simple_audio import MAX_RECALL_AUDIO_BYTES, parse_simple_audio_request


_STARTUP_WARMUP_PROMPT = (
    "This is an internal startup warmup request. Return one legal code from "
    "the supplied catalog. The result is discarded and is not an Agent decision."
)
_BINDING_WARNING_INTERVAL_SECONDS = 60.0
_BINDING_WARNING_MAX_KEYS = 128
_binding_warnings: OrderedDict[tuple[str, ...], tuple[float, int]] = OrderedDict()
_binding_warnings_lock = Lock()


class CompletionClient(Protocol):
    async def completion(
        self,
        request: GenerateRequest,
        *,
        request_id: str,
        audio_format: str = "wav",
    ) -> Any: ...

    async def abort(self, request_id: str) -> Any: ...

    async def abort_and_wait(self, request_id: str) -> None: ...


def _action_agent_request(request: ActionDecisionRequest) -> dict[str, Any]:
    return {
        "contract_version": 1,
        "request_id": request.request_id,
        "session_id": request.session_id,
        "turn_id": request.turn_id,
        "source_turn_id": request.trace_turn_id,
        "decision_point_id": request.decision_point_id,
        "channel": request.channel.value,
        "text": request.text,
        "language": request.language,
        "character_prompt": request.character_prompt,
        "session_prompt": request.session_prompt,
        "reply_prefix": request.reply_prefix,
        "avatar_current_text": request.avatar_current_text,
        "avatar_history_text": request.avatar_history_text,
        "runtime_context": request.runtime_context,
        "allowed_candidate_ids": list(request.allowed_candidate_ids),
        "excluded_candidate_ids": list(request.excluded_candidate_ids),
        "channel_enabled": request.channel_enabled,
        "prohibited": request.prohibited,
        "turn_origin": request.turn_origin,
        "requested_action": request.requested_action,
        "prompt_snapshot": request.prompt_snapshot,
        "media": [item.header() for item in request.media],
    }


def _emit_action_agent_request(
    request: ActionDecisionRequest, *, operation: str, transport: str
) -> None:
    emit_model_trace(
        "action",
        "agent.request.received",
        component="action_decision",
        request_id=request.trace_request_id or request.request_id,
        invocation_id=request.request_id,
        sequence=1,
        operation=operation,
        transport=transport,
        root_session_id=request.root_session_id or request.session_id,
        agent_session_id=request.agent_session_id,
        turn_id=request.trace_turn_id or request.turn_id,
        agent_request=_action_agent_request(request),
        **_action_trace_fields(request),
    )


def _emit_action_agent_response(
    request: ActionDecisionRequest,
    response: dict[str, Any],
    *,
    operation: str,
    transport: str,
    total_ms: float,
) -> None:
    emit_model_trace(
        "action",
        "agent.response.sent",
        component="action_decision",
        request_id=request.trace_request_id or request.request_id,
        invocation_id=request.request_id,
        sequence=6,
        operation=operation,
        transport=transport,
        root_session_id=request.root_session_id or request.session_id,
        agent_session_id=request.agent_session_id,
        turn_id=request.trace_turn_id or request.turn_id,
        agent_response=response,
        total_ms=round(total_ms, 3),
        **_action_trace_fields(request),
    )


def _action_trace_fields(request: ActionDecisionRequest) -> dict[str, str]:
    fields = {"channel": request.channel.value}
    if request.trace_action_batch_id is not None:
        fields["action_batch_id"] = request.trace_action_batch_id
    return fields


async def _decide_with_service_log(
    engine: "ActionDecisionEngine",
    request: ActionDecisionRequest,
    *,
    operation: str,
) -> ActionDecision:
    trace_request_id = request.trace_request_id or adopt_request_id(
        request.request_id
    )[0]
    root_session_id = request.root_session_id or correlation_id_or_digest(
        request.session_id, prefix="legacy_root"
    )
    agent_session_id = request.agent_session_id or correlation_id_or_digest(
        request.session_id, prefix="legacy_agent"
    )
    turn_id = correlation_id_or_digest(
        request.trace_turn_id or request.turn_id, prefix="legacy_turn"
    )
    operation_id = correlation_id_or_digest(
        request.request_id, prefix="legacy_operation"
    )
    decision_point_id = correlation_id_or_digest(
        request.decision_point_id, prefix="legacy_decision"
    )
    started = time.perf_counter()
    with bind_service_log_context(
        request_id=trace_request_id,
        root_session_id=root_session_id,
        agent_session_id=agent_session_id,
        turn_id=turn_id,
    ):
        if sample_cls_model_trace(root_session_id, trace_request_id):
            emit_service_event(
                "omni-action-worker",
                "inference.started",
                logger_name=__name__,
                operation=operation,
                operation_id=operation_id,
                decision_point_id=decision_point_id,
                agent_session_id=agent_session_id,
                **_action_trace_fields(request),
            )
        try:
            decision = await engine.decide(request)
        except asyncio.CancelledError:
            emit_service_event(
                "omni-action-worker",
                "inference.cancelled",
                level=logging.WARNING,
                logger_name=__name__,
                operation=operation,
                status=499,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                operation_id=operation_id,
                decision_point_id=decision_point_id,
                **_action_trace_fields(request),
            )
            raise
        except Exception as exc:
            emit_service_event(
                "omni-action-worker",
                "inference.failed",
                level=logging.ERROR,
                logger_name=__name__,
                operation=operation,
                status=500,
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                operation_id=operation_id,
                decision_point_id=decision_point_id,
                error_type=type(exc).__name__,
                **_action_trace_fields(request),
            )
            raise
        emit_service_event(
            "omni-action-worker",
            "inference.completed",
            logger_name=__name__,
            operation=operation,
            status=200,
            duration_ms=decision.elapsed_ms,
            operation_id=operation_id,
            decision_point_id=decision_point_id,
            outcome=decision.outcome,
            candidate_id=decision.candidate_id,
            model_id=decision.model_id,
            model_version=decision.model_version,
            **_action_trace_fields(request),
        )
        return decision


@dataclass(frozen=True)
class ActionDecisionConfig:
    token: str
    model_id: str
    model_version: str
    mapping_path: str
    full_mapping_path: str
    product_catalog_path: str
    agent_policy_path: str | None = None
    max_body_bytes: int = 128 * 1024 * 1024
    idempotency_cache_size: int = 2048

    def __post_init__(self) -> None:
        required = (
            self.token,
            self.model_id,
            self.model_version,
            self.mapping_path,
            self.full_mapping_path,
            self.product_catalog_path,
        )
        if not all(str(value).strip() for value in required):
            raise ValueError("action-decision configuration fields are required")
        if self.max_body_bytes <= 0 or self.idempotency_cache_size <= 0:
            raise ValueError("action-decision limits must be positive")


class _CancellationOutcome(Enum):
    CONFIRMED = "confirmed"
    UNCONFIRMED = "unconfirmed"
    FAILED = "failed"


@dataclass(frozen=True)
class _RequestCancellation:
    confirm_cleanup: bool
    task: asyncio.Task


class ActionDecisionEngine:
    def __init__(
        self,
        client: CompletionClient,
        *,
        config: ActionDecisionConfig,
        registry: ActionCatalogRegistry | None = None,
        prompt_snapshot: dict[str, str] | None = None,
        record_model_io: bool = True,
    ) -> None:
        self._prompt_snapshot = dict(prompt_snapshot) if prompt_snapshot is not None else None
        self._client = client
        self._record_model_io = record_model_io
        self.config = config
        self.registry = registry or ActionCatalogRegistry(
            mapping_path=config.mapping_path,
            full_mapping_path=config.full_mapping_path,
            product_catalog_path=config.product_catalog_path,
            agent_policy_path=config.agent_policy_path,
        )
        self._lock = asyncio.Lock()
        self._completed: OrderedDict[str, tuple[str, ActionDecision]] = OrderedDict()
        self._inflight: dict[str, tuple[str, asyncio.Task[ActionDecision]]] = {}
        self._cancelling: dict[str, _RequestCancellation] = {}
        self._cancelled: OrderedDict[str, _CancellationOutcome] = OrderedDict()

    async def warmup(self, *, timeout_s: float = 30.0) -> dict[str, Any]:
        """Compile the exact Action decision path before accepting traffic."""
        if timeout_s <= 0:
            raise ValueError("action decision warmup timeout must be positive")
        started = time.perf_counter()
        warmup_engine = ActionDecisionEngine(
            self._client,
            config=self.config,
            registry=self.registry,
            prompt_snapshot={"system_prompt": _STARTUP_WARMUP_PROMPT},
            record_model_io=False,
        )
        channels: dict[str, dict[str, Any]] = {}
        for channel in (DecisionChannel.BODY, DecisionChannel.EXPRESSION):
            request_id = f"startup-action-warmup-{channel.value}"
            request = ActionDecisionRequest(
                request_id=request_id,
                session_id="startup-action-warmup",
                turn_id=f"startup-action-warmup-{channel.value}",
                decision_point_id=f"startup-action-warmup-{channel.value}",
                channel=channel,
                text="warmup",
            )
            remaining_s = timeout_s - (time.perf_counter() - started)
            if remaining_s <= 0:
                channels[channel.value] = {
                    "ready": False,
                    "error_type": "TimeoutError",
                }
                break
            try:
                decision = await asyncio.wait_for(
                    warmup_engine.decide(request), timeout=remaining_s
                )
            except TimeoutError:
                await warmup_engine.cancel(request_id)
                channels[channel.value] = {
                    "ready": False,
                    "error_type": "TimeoutError",
                }
                break
            except Exception as exc:
                channels[channel.value] = {
                    "ready": False,
                    "error_type": type(exc).__name__,
                    "detail": str(exc),
                }
            else:
                channels[channel.value] = {
                    "ready": True,
                    "elapsed_ms": decision.elapsed_ms,
                    "candidate_id": decision.candidate_id,
                }
        ready = all(
            channels.get(channel.value, {}).get("ready") is True
            for channel in (DecisionChannel.BODY, DecisionChannel.EXPRESSION)
        )
        return {
            "enabled": True,
            "ready": ready,
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "channels": channels,
        }

    def _effective_prompt_snapshot(self, request):
        if request.prompt_snapshot is not None:
            return dict(request.prompt_snapshot.rules)
        if self._prompt_snapshot is not None:
            return self._prompt_snapshot
        raise ValueError("action decision requires Agent prompt_snapshot")

    async def decide(self, request: ActionDecisionRequest) -> ActionDecision:
        if request.prompt_snapshot is None and self._prompt_snapshot is None:
            raise ValueError("action decision requires Agent prompt_snapshot")
        digest = _request_digest(request)
        async with self._lock:
            cancellation = self._cancellation_state(request.request_id)
            if cancellation is None:
                completed = self._completed.get(request.request_id)
                if completed is not None:
                    if completed[0] != digest:
                        raise ValueError("request_id was reused with different input")
                    self._completed.move_to_end(request.request_id)
                    emit_structured_log(
                        "action",
                        "action_decision_idempotent_replay",
                        component="action_decision",
                        request_id=request.request_id,
                        session_id=request.session_id,
                        turn_id=request.trace_turn_id or request.turn_id,
                        decision_point_id=request.decision_point_id,
                        channel=request.channel.value,
                    )
                    return completed[1]
                inflight = self._inflight.get(request.request_id)
                if inflight is not None:
                    if inflight[0] != digest:
                        raise ValueError("request_id was reused with different input")
                    task = inflight[1]
                else:
                    task = asyncio.create_task(
                        self._decide_once(request),
                        name=f"action-decision:{request.channel.value}:{request.request_id}",
                    )
                    self._inflight[request.request_id] = (digest, task)
                    task.add_done_callback(
                        lambda finished, current=request, current_digest=digest: (
                            asyncio.create_task(
                                self._settle(current, current_digest, finished)
                            )
                        )
                    )
        await self._raise_cancellation(cancellation)
        try:
            decision = await asyncio.shield(task)
        except asyncio.CancelledError:
            emit_structured_log(
                "action",
                "action_decision_waiter_cancelled",
                component="action_decision",
                request_id=request.request_id,
                session_id=request.session_id,
                turn_id=request.trace_turn_id or request.turn_id,
                decision_point_id=request.decision_point_id,
                channel=request.channel.value,
            )
            if not asyncio.current_task().cancelling():
                await self._raise_cancellation(self._cancellation_state(request.request_id))
            raise
        except Exception as exc:
            await self._raise_cancellation(self._cancellation_state(request.request_id))
            emit_structured_log(
                "error",
                "action_decision_failed",
                component="action_decision",
                request_id=request.request_id,
                session_id=request.session_id,
                turn_id=request.trace_turn_id or request.turn_id,
                decision_point_id=request.decision_point_id,
                channel=request.channel.value,
                error_type=type(exc).__name__,
                detail=str(exc),
            )
            raise
        await self._settle(request, digest, task)
        await self._raise_cancellation(self._cancellation_state(request.request_id))
        return decision

    def _cancellation_state(self, request_id: str) -> _RequestCancellation | _CancellationOutcome | None:
        return self._cancelling.get(request_id) or self._cancelled.get(request_id)

    @staticmethod
    async def _raise_cancellation(state: _RequestCancellation | _CancellationOutcome | None) -> None:
        if state is None:
            return
        if isinstance(state, _RequestCancellation):
            try:
                await asyncio.shield(state.task)
            except Exception as exc:
                raise StreamedRequestCancelFailed("recall cleanup failed") from exc
            state = _CancellationOutcome.CONFIRMED if state.confirm_cleanup else _CancellationOutcome.UNCONFIRMED
        if state is _CancellationOutcome.CONFIRMED:
            raise StreamedRequestAlreadyCancelled("recall request was cancelled")
        if state is _CancellationOutcome.FAILED:
            raise StreamedRequestCancelFailed("recall cleanup failed")
        raise asyncio.CancelledError("logical_body_request_cancelled")

    async def cancel(self, request_id: str, *, confirm_cleanup: bool = False) -> None:
        """All waiters on this logical request share one cleanup operation."""
        while True:
            async with self._lock:
                if self._cancelled.get(request_id) is _CancellationOutcome.CONFIRMED:
                    return
                pending = self._cancelling.get(request_id)
                if pending is None:
                    self._completed.pop(request_id, None)
                    inflight = self._inflight.get(request_id)
                    model_task = inflight[1] if inflight is not None else None
                    task = asyncio.create_task(self._cancel_request(request_id, model_task, confirm_cleanup))
                    task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
                    pending = _RequestCancellation(confirm_cleanup, task)
                    self._cancelling[request_id] = pending
            if not confirm_cleanup or pending.confirm_cleanup:
                await asyncio.shield(pending.task)
                return
            # A transport disconnect can start best-effort cleanup first. An
            # explicit cancellation must still collect physical confirmations.
            await asyncio.gather(asyncio.shield(pending.task), return_exceptions=True)

    async def _cancel_request(
        self, request_id: str, model_task: asyncio.Task | None, confirm_cleanup: bool,
    ) -> None:
        outcome = _CancellationOutcome.FAILED
        if not confirm_cleanup and model_task is not None:
            model_task.cancel("logical_body_request_cancelled")
        try:
            try:
                if confirm_cleanup:
                    await self._client.abort_and_wait(request_id)
                else:
                    await self._client.abort(request_id)
            finally:
                if model_task is not None:
                    if not model_task.done():
                        model_task.cancel("logical_body_request_cancelled")
                    await asyncio.gather(model_task, return_exceptions=True)
            outcome = _CancellationOutcome.CONFIRMED if confirm_cleanup else _CancellationOutcome.UNCONFIRMED
        finally:
            async with self._lock:
                self._cancelled[request_id] = outcome
                self._cancelled.move_to_end(request_id)
                while len(self._cancelled) > self.config.idempotency_cache_size:
                    self._cancelled.popitem(last=False)
                self._cancelling.pop(request_id)
        emit_structured_log("action", "action_decision_cancel_terminal",
                            component="action_decision", request_id=request_id,
                            api_waiter_removed=True, model_abort_requested=True,
                            model_cleanup_confirmed=confirm_cleanup)

    async def _settle(
        self,
        request: ActionDecisionRequest,
        digest: str,
        task: asyncio.Task[ActionDecision],
    ) -> None:
        async with self._lock:
            current = self._inflight.get(request.request_id)
            if current is not None and current[1] is task:
                self._inflight.pop(request.request_id, None)
            if (task.cancelled() or task.exception() is not None
                    or self._cancellation_state(request.request_id) is not None):
                return
            self._completed[request.request_id] = (digest, task.result())
            self._completed.move_to_end(request.request_id)
            while len(self._completed) > self.config.idempotency_cache_size:
                self._completed.popitem(last=False)

    async def _decide_once(self, request: ActionDecisionRequest) -> ActionDecision:
        started = time.perf_counter()
        catalog = self.registry.resolve(request)
        use_r14 = r14_audio.selected(request, self.config.model_id, self.config.model_version)
        # Validate patches even on deterministic paths that skip model generation.
        patched_prompt = None
        if request.prompt_snapshot and request.prompt_snapshot.catalog_patch:
            if not use_r14:
                raise ValueError("catalog patches require R14")
            patched_prompt = r14_audio.system_prompt(request, catalog)
        emit_structured_log(
            "action",
            "action_decision_started",
            component="action_decision",
            request_id=request.trace_request_id or request.request_id,
            invocation_id=request.request_id,
            root_session_id=request.root_session_id or request.session_id,
            agent_session_id=request.agent_session_id,
            session_id=request.session_id,
            turn_id=request.trace_turn_id or request.turn_id,
            decision_point_id=request.decision_point_id,
            channel=request.channel.value,
            candidate_count=len(catalog.entries),
            recall_variant=recall_variant(request),
            requested_action=request.requested_action,
            media_count=len(request.media),
            model_id=self.config.model_id,
            model_version=self.config.model_version,
            catalog_version=catalog.catalog_version,
            mapping_version=catalog.mapping_version,
        )
        if not request.channel_enabled or request.prohibited:
            entry = self.registry.control(request.channel)
            reason = "channel_disabled" if not request.channel_enabled else "channel_prohibited"
            return self._decision(
                request, catalog, entry, started, deterministic=True, reason_code=reason
            )
        persona_window = request.runtime_context.get("prompt_profile") in PERSONA_PROFILES
        if catalog.hard_bound is not None and not persona_window:
            return self._decision(
                request,
                catalog,
                catalog.hard_bound,
                started,
                deterministic=True,
                reason_code="required_action_binding",
            )

        # A service health check may send an exactly-zero avatar reply clip.
        # It contains no semantic evidence for model selection.  Some
        # constrained backends stop after the shared first token of a legal
        # action code on this degenerate input (for example ``_g``), which is
        # only a prefix and must never escape as a model_error.  Use the
        # catalog's neutral gaze action for the body channel.  Low-volume or
        # near-silent speech still follows normal model inference.
        focus = next(
            (item for item in request.media if item.evidence_role == AVATAR_FOCUS_ROLE),
            None,
        )
        neutral_gaze = catalog.by_candidate_id.get("138")
        if (
            request.channel is DecisionChannel.BODY
            and request.runtime_context.get("decision_mode") == "speech_window"
            and request.requested_action is None
            and focus is not None
            and is_exact_silence(focus)
            and neutral_gaze is not None
        ):
            return self._decision(
                request,
                catalog,
                neutral_gaze,
                started,
                deterministic=True,
                reason_code="silent_avatar_audio_safe_body",
            )

        if use_r14:
            system_prompt = patched_prompt or r14_audio.system_prompt(request, catalog)
            content = r14_audio.user_content(request)
        else:
            content = user_message_content(request, catalog)
            system_prompt = build_system_prompt(
                request, catalog, prompt_snapshot=self._effective_prompt_snapshot(request)
            )
        snapshot = await asyncio.to_thread(input_snapshot, request, catalog, system_prompt, content)
        input_prepare_ms = (time.perf_counter() - started) * 1000.0
        emit_structured_log("action", "action_recall_model_input", component="action_decision",
                            request_id=request.trace_request_id or request.request_id,
                            invocation_id=request.request_id,
                            root_session_id=request.root_session_id or request.session_id,
                            agent_session_id=request.agent_session_id,
                            session_id=request.session_id,
                            turn_id=request.trace_turn_id or request.turn_id,
                            channel=request.channel.value,
                            model_id=self.config.model_id, model_version=self.config.model_version,
                            **snapshot)
        metadata: dict[str, Any] = {
            "task": "action_direct",
            "task_role": request.channel.value,
            "logical_request_id": request.decision_point_id,
            "session_instance_id": request.session_id,
            "contract_version": 1,
            "session_id": request.session_id,
            "turn_id": request.turn_id,
            "channel": request.channel.value,
            "output_modalities": ["text"],
        }
        if use_r14:
            prompt = request.prompt_snapshot
            scope = [prompt.release_id, prompt.bundle_sha256, request.channel.value]
            metadata["r14_scope_digest"] = hashlib.sha256(json.dumps(scope).encode()).hexdigest()
        from sglang_omni.utils.turn_media_scope import turn_media_scope
        media_owner = turn_media_scope(
            request.session_id, request.turn_id,
            request.runtime_context.get("identity_epoch"),
            request.runtime_context.get("input_revision"),
        )
        if media_owner is not None:
            metadata["media_cache_owner"] = media_owner
        audios = [media_data_uri(item) for item in request.media if item.kind == "audio"]
        images = [
            media_data_uri(item)
            for item in request.media
            if item.kind in {"image", "video"}
        ]
        if audios:
            metadata["audios"] = audios
        if images:
            metadata["images"] = images
            metadata["image_roles"] = [
                item.evidence_role
                for item in request.media
                if item.kind in {"image", "video"}
            ]
        legal_codes = (catalog.hard_bound.code,) if catalog.hard_bound is not None else tuple(entry.code for entry in catalog.entries)
        grammar = "(?:" + "|".join(re.escape(code) for code in legal_codes) + ")"
        generate_request = GenerateRequest(
            model=self.config.model_id,
            messages=[
                Message(role="system", content=system_prompt),
                Message(role="user", content=content),
            ],
            sampling=SamplingParams(
                temperature=0.0,
                top_p=1.0,
                seed=0,
                max_new_tokens=2,
                min_new_tokens=2,
                ignore_eos=True,
                regex=grammar,
            ),
            stream=False,
            max_tokens=2,
            output_modalities=["text"],
            metadata=metadata,
        )
        emit_model_trace(
            "action",
            "model.input.prepared",
            component="action_decision",
            request_id=request.trace_request_id or request.request_id,
            invocation_id=request.request_id,
            sequence=2,
            root_session_id=request.root_session_id or request.session_id,
            agent_session_id=request.agent_session_id,
            session_id=request.session_id,
            turn_id=request.trace_turn_id or request.turn_id,
            model_id=self.config.model_id,
            model_version=self.config.model_version,
            model_input={
                "system_prompt": system_prompt,
                "user_content": content,
                "sampling": generate_request.sampling,
                "max_tokens": generate_request.max_tokens,
                "output_modalities": generate_request.output_modalities,
                "media": [item.header() for item in request.media],
            },
            input_prepare_ms=round(input_prepare_ms, 3),
            **_action_trace_fields(request),
        )
        archive_started = time.time()
        archive_context = {
            "request_id": request.trace_request_id or request.request_id,
            "provider_request_id": request.request_id,
            "root_session_id": request.root_session_id or request.session_id,
            "agent_session_id": request.agent_session_id,
            "turn_id": request.trace_turn_id or request.turn_id,
            "provider_turn_id": request.turn_id,
            "source_turn_id": request.trace_turn_id,
            "decision_point_id": request.decision_point_id,
            **_action_trace_fields(request),
            "model_id": self.config.model_id,
            "model_version": self.config.model_version,
            "release_id": (
                request.prompt_snapshot.release_id
                if request.prompt_snapshot is not None
                else None
            ),
            "prompt_snapshot_sha256": (
                request.prompt_snapshot.bundle_sha256
                if request.prompt_snapshot is not None
                else request.runtime_context.get("expected_prompt_sha256")
            ),
        }
        model_started = time.perf_counter()
        emit_model_trace(
            "action",
            "model.request.started",
            component="action_decision",
            request_id=request.trace_request_id or request.request_id,
            invocation_id=request.request_id,
            sequence=3,
            root_session_id=request.root_session_id or request.session_id,
            agent_session_id=request.agent_session_id,
            session_id=request.session_id,
            turn_id=request.trace_turn_id or request.turn_id,
            model_id=self.config.model_id,
            model_version=self.config.model_version,
            input_prepare_ms=round(input_prepare_ms, 3),
            **_action_trace_fields(request),
        )
        try:
            result = await self._client.completion(
                generate_request,
                request_id=request.request_id,
            )
        except asyncio.CancelledError:
            if self._record_model_io:
                get_model_io_recorder("action").record(
                    stage="action",
                    input_value=generate_request,
                    output_value={"error_type": "CancelledError"},
                    context=archive_context,
                    status="cancelled",
                    started_at=archive_started,
                )
            emit_model_trace(
                "action",
                "model.response.received",
                component="action_decision",
                request_id=request.trace_request_id or request.request_id,
                invocation_id=request.request_id,
                sequence=4,
                root_session_id=request.root_session_id or request.session_id,
                agent_session_id=request.agent_session_id,
                turn_id=request.trace_turn_id or request.turn_id,
                status="cancelled",
                model_inference_ms=round(
                    (time.perf_counter() - model_started) * 1000.0, 3
                ),
                model_output={"error_type": "CancelledError"},
                **_action_trace_fields(request),
            )
            raise
        except Exception as exc:
            if self._record_model_io:
                get_model_io_recorder("action").record(
                    stage="action",
                    input_value=generate_request,
                    output_value={"error_type": type(exc).__name__, "detail": str(exc)},
                    context=archive_context,
                    status="error",
                    started_at=archive_started,
                )
            emit_model_trace(
                "action",
                "model.response.received",
                component="action_decision",
                request_id=request.trace_request_id or request.request_id,
                invocation_id=request.request_id,
                sequence=4,
                root_session_id=request.root_session_id or request.session_id,
                agent_session_id=request.agent_session_id,
                turn_id=request.trace_turn_id or request.turn_id,
                status="error",
                model_inference_ms=round(
                    (time.perf_counter() - model_started) * 1000.0, 3
                ),
                model_output={
                    "error_type": type(exc).__name__,
                    "detail": str(exc),
                },
                **_action_trace_fields(request),
            )
            raise
        model_inference_ms = (time.perf_counter() - model_started) * 1000.0
        if self._record_model_io:
            get_model_io_recorder("action").record(
                stage="action",
                input_value=generate_request,
                output_value=result,
                context=archive_context,
                status="success",
                started_at=archive_started,
            )
        code = str(result.text)
        emit_model_trace(
            "action",
            "model.response.received",
            component="action_decision",
            request_id=request.trace_request_id or request.request_id,
            invocation_id=request.request_id,
            sequence=4,
            root_session_id=request.root_session_id or request.session_id,
            agent_session_id=request.agent_session_id,
            status="success",
            session_id=request.session_id,
            turn_id=request.trace_turn_id or request.turn_id,
            model_output=code,
            usage=result.usage.to_dict() if result.usage is not None else None,
            weight_version=result.weight_version,
            model_inference_ms=round(model_inference_ms, 3),
            **_action_trace_fields(request),
        )
        resolve_started = time.perf_counter()
        # Constrained backends normally return the assigned two-token code, but
        # some deployments decode control tokens to their canonical candidate
        # ID (for example ``IB0``). Both identify the same catalog entry.
        entry = catalog.by_code.get(code) or catalog.by_candidate_id.get(code)
        reason_code = "model_selected"
        if entry is None and re.fullmatch(r"_[A-Za-z]", code):
            # Affected SGLang constrained decoders can occasionally return the
            # first token of a legal two-token code even with min_new_tokens=2
            # and ignore_eos=True.  Preserve that model-selected action family
            # and complete it with the first registered real action in the
            # resolved catalog.  Catalog order is frozen with the release, so
            # this fallback is deterministic and never expands the candidates.
            prefix_entries = [
                candidate
                for candidate in catalog.entries
                if candidate.code.startswith(code) and candidate.kind == "action"
            ]
            if prefix_entries:
                entry = prefix_entries[0]
                reason_code = "model_prefix_completed"
                emit_structured_log(
                    "action",
                    "action_model_prefix_completed",
                    component="action_decision",
                    request_id=request.request_id,
                    channel=request.channel.value,
                    returned_prefix=code,
                    completed_code=entry.code,
                    candidate_id=entry.candidate_id,
                    matching_candidate_count=len(prefix_entries),
                )
        if entry is None or entry.code not in legal_codes:
            raise RuntimeError(f"action model returned code outside constrained catalog: {code!r}")
        usage = result.usage.to_dict() if result.usage is not None else None
        return self._decision(
            request,
            catalog,
            entry,
            started,
            deterministic=False,
            reason_code=reason_code,
            weight_version=result.weight_version,
            usage=usage,
            model_output=code,
            input_prepare_ms=input_prepare_ms,
            model_inference_ms=model_inference_ms,
            resolve_ms=(time.perf_counter() - resolve_started) * 1000.0,
        )

    def _decision(
        self,
        request: ActionDecisionRequest,
        catalog: ResolvedCatalog,
        entry: ActionEntry,
        started: float,
        *,
        deterministic: bool,
        reason_code: str,
        weight_version: str | None = None,
        usage: dict[str, Any] | None = None,
        model_output: str | None = None,
        input_prepare_ms: float | None = None,
        model_inference_ms: float | None = None,
        resolve_ms: float | None = None,
    ) -> ActionDecision:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        outcome = _outcome(request.channel, entry.candidate_id)
        decision = ActionDecision(
            contract_version=1,
            request_id=request.request_id,
            session_id=request.session_id,
            turn_id=request.turn_id,
            decision_point_id=request.decision_point_id,
            channel=request.channel,
            outcome=outcome,
            candidate_id=entry.candidate_id,
            action_id=entry.action_id,
            code=entry.code,
            token_ids=entry.token_ids,
            label=entry.label,
            occupies_channels=entry.occupies_channels,
            deterministic=deterministic,
            model_invoked=not deterministic,
            reason_code=reason_code,
            model_id=self.config.model_id,
            model_version=self.config.model_version,
            weight_version=weight_version,
            catalog_version=catalog.catalog_version,
            catalog_hash=catalog.catalog_hash,
            mapping_version=catalog.mapping_version,
            mapping_hash=catalog.mapping_hash,
            candidate_count=len(catalog.entries),
            elapsed_ms=round(elapsed_ms, 3),
            usage=usage,
        )
        decision_log = decision.to_dict()
        decision_log["provider_request_id"] = decision.request_id
        decision_log["request_id"] = request.trace_request_id or decision.request_id
        decision_log["root_session_id"] = request.root_session_id or request.session_id
        decision_log["agent_session_id"] = request.agent_session_id
        decision_log["provider_turn_id"] = decision.turn_id
        decision_log["turn_id"] = request.trace_turn_id or decision.turn_id
        decision_log.update(_action_trace_fields(request))
        emit_structured_log(
            "action",
            "action_decision_completed",
            component="action_decision",
            recall_variant=recall_variant(request),
            **decision_log,
        )
        emit_model_trace(
            "action",
            "action.resolved",
            component="action_decision",
            request_id=request.trace_request_id or request.request_id,
            invocation_id=request.request_id,
            sequence=5,
            root_session_id=request.root_session_id or request.session_id,
            agent_session_id=request.agent_session_id,
            session_id=request.session_id,
            turn_id=request.trace_turn_id or request.turn_id,
            model_output=model_output,
            resolved_action={
                "candidate_id": decision.candidate_id,
                "action_id": decision.action_id,
                "code": decision.code,
                "label": decision.label,
                "outcome": decision.outcome,
                "reason_code": decision.reason_code,
                "occupies_channels": list(decision.occupies_channels),
            },
            catalog_version=decision.catalog_version,
            catalog_hash=decision.catalog_hash,
            mapping_version=decision.mapping_version,
            mapping_hash=decision.mapping_hash,
            **_action_trace_fields(request),
            input_prepare_ms=(
                round(input_prepare_ms, 3) if input_prepare_ms is not None else None
            ),
            model_inference_ms=(
                round(model_inference_ms, 3)
                if model_inference_ms is not None
                else None
            ),
            resolve_ms=round(resolve_ms, 3) if resolve_ms is not None else None,
            total_ms=decision.elapsed_ms,
        )
        return decision


def create_action_decision_app(
    client: CompletionClient,
    *,
    config: ActionDecisionConfig,
) -> FastAPI:
    engine = ActionDecisionEngine(client, config=config)
    app = FastAPI(title="sglang-omni-action-decision", version="1")
    install_framex_http_logging(app, service="omni-action-worker")
    app.state.action_decision_engine = engine


    def authenticate(request: Request) -> None:
        if not hmac.compare_digest(
            request.headers.get("authorization", ""), f"Bearer {config.token}"
        ):
            raise HTTPException(status_code=404, detail="not found")

    from sglang_omni.serve.prompt_debug import install_action_debug
    install_action_debug(app, engine=engine, authenticate=authenticate,
                         parser=lambda raw, *, media: _parse_request(
                             raw, media=media, config=config,
                             require_prompt_snapshot=False,
                         ),
                         factory=lambda capture, snapshot: ActionDecisionEngine(capture, config=config, registry=engine.registry, prompt_snapshot=snapshot))

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        authenticate(request)
        runtime: dict[str, Any] = {}
        admission_load = getattr(client, "action_scoring_load", None)
        if callable(admission_load):
            runtime["workload_admission"] = admission_load()
        pipeline_health = getattr(client, "health", None)
        if callable(pipeline_health):
            runtime["pipeline"] = pipeline_health()
        startup_warmup = getattr(app.state, "action_decision_warmup", None)
        if startup_warmup is not None:
            runtime["startup_warmup"] = startup_warmup
        ready = not (
            isinstance(startup_warmup, dict)
            and startup_warmup.get("enabled") is True
            and startup_warmup.get("ready") is not True
        )
        return JSONResponse(
            {
                "ok": ready,
                "contract": "action-decision.v1",
                "channels": ["body", "expression"],
                "model_id": config.model_id,
                "model_version": config.model_version,
                "catalog_version": engine.registry.catalog_version,
                "mapping_version": engine.registry.mapping_version,
                **r14_audio.catalog_capabilities(
                    config.model_id, config.model_version, engine.registry.mapping_hash
                ),
                "runtime": runtime,
            },
            status_code=200 if ready else 503,
        )

    @app.post("/v1/action-recall")
    async def recall_audio(request: Request) -> JSONResponse:
        request_started = time.perf_counter()
        authenticate(request)
        body = await request.body()
        if len(body) > config.max_body_bytes:
            raise HTTPException(status_code=413, detail="request body too large")
        try:
            raw = json.loads(body)
            if isinstance(raw, dict):
                _adopt_stream_log_request_id(
                    raw,
                    request.state.framex_request_id,
                    root_session_id=request.state.framex_root_session_id,
                )
            decision_request, public_id = parse_recall(
                raw, transport="http", action_batch_id=request.headers.get("X-Action-Batch-Id")
            )
            decision = await _decide_with_service_log(
                engine, decision_request, operation="action_recall"
            )
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        response = _recall_response(public_id, decision, decision_request)
        _emit_action_agent_response(
            decision_request,
            response,
            operation="action_recall",
            transport="http",
            total_ms=(time.perf_counter() - request_started) * 1000.0,
        )
        return JSONResponse(response)

    def parse_recall(
        payload: Any,
        media: tuple[StreamedMedia, ...] = (),
        *,
        transport: str = "internal",
        action_batch_id: str | None = None,
    ):
        decision_request, public_id = parse_simple_audio_request(
            {key: value for key, value in payload.items() if key != "log_context"}
            if isinstance(payload, dict) else payload,
            engine.registry, media=media,
            model_id=config.model_id, model_version=config.model_version,
        )
        if not isinstance(payload, dict):
            raise ValueError("action recall payload must be an object")
        (
            trace_request_id,
            root_session_id,
            agent_session_id,
            trace_turn_id,
        ) = _parse_log_context(
            payload, default_session_id=decision_request.session_id
        )
        if not valid_correlation_id(action_batch_id):
            # Malformed optional telemetry must never reject an inference request.
            action_batch_id = _action_batch_from_context(payload)
        decision_request = replace(
            decision_request,
            trace_request_id=trace_request_id,
            root_session_id=root_session_id,
            agent_session_id=agent_session_id,
            trace_turn_id=trace_turn_id,
            trace_action_batch_id=action_batch_id,
        )
        _emit_prompt_binding_drift(decision_request, config)
        mode = payload.get("mode")
        target_text = (
            payload.get("user_input", {}).get("text")
            if mode == "action_request"
            and isinstance(payload.get("user_input"), dict)
            else None
        )
        emit_structured_log(
            "action", "action_recall_received", component="action_decision",
            request_id=decision_request.trace_request_id or decision_request.request_id,
            invocation_id=decision_request.request_id,
            root_session_id=decision_request.root_session_id,
            agent_session_id=decision_request.agent_session_id,
            turn_id=decision_request.trace_turn_id or decision_request.turn_id,
            public_request_id=public_id,
            recall_variant=recall_variant(decision_request), input_mode=mode,
            target_text_present=bool(target_text),
            target_text_chars=len(target_text) if isinstance(target_text, str) else 0,
            **_action_trace_fields(decision_request),
        )
        _emit_action_agent_request(
            decision_request, operation="action_recall", transport=transport
        )
        return decision_request, public_id

    @app.websocket("/v1/action-recall")
    async def recall_audio_realtime(websocket: WebSocket) -> None:
        sent_requests: dict[str, ActionDecisionRequest] = {}

        async def recall(streamed: StreamedRequest) -> dict[str, Any]:
            payload = dict(streamed.payload)
            payload.setdefault("request_id", streamed.request_id)
            _adopt_stream_log_request_id(payload, streamed.request_id, preserve_trace_id=True)
            native = payload.get("mode") == ACTION_RECALL_DECISION_MODE
            if native:
                decision_request = _parse_request(payload, media=streamed.media, config=config)
                public_id = decision_request.request_id
                _emit_action_agent_request(
                    decision_request, operation="action_recall", transport="websocket"
                )
            else:
                decision_request, public_id = parse_recall(
                    payload, streamed.media, transport="websocket"
                )
            try:
                decision = await _decide_with_service_log(
                    engine, decision_request, operation="action_recall"
                )
            except asyncio.CancelledError as exc:
                if asyncio.current_task().cancelling():
                    await engine.cancel(
                        decision_request.request_id,
                        confirm_cleanup=exc.args == (CONFIRMED_STREAM_CANCEL,),
                    )
                    raise
                raise ValueError("recall request was cancelled") from None
            sent_requests[streamed.request_id] = decision_request
            if native:
                return _with_prompt_receipt(decision.to_dict(), decision_request)
            return _recall_response(public_id, decision, decision_request)

        def response_sent(
            streamed: StreamedRequest, event: dict[str, Any], total_ms: float
        ) -> None:
            decision_request = sent_requests.pop(streamed.request_id, None)
            response = event.get("response")
            if decision_request is None or not isinstance(response, dict):
                return
            _emit_action_agent_response(
                decision_request,
                response,
                operation="action_recall",
                transport="websocket",
                total_ms=total_ms,
            )

        def cancel_settled(request_id: str) -> None:
            sent_requests.pop(request_id, None)

        await serve_streamed_requests(
            websocket, recall, expected_authorization=f"Bearer {config.token}",
            max_requests=4, max_media_items=3, max_item_bytes=MAX_RECALL_AUDIO_BYTES,
            max_total_bytes=config.max_body_bytes,
            allowed_audio_roles=ACTION_AUDIO_ROLES | {"assistant_spoken"},
            media_limits=lambda payload: (64, 32 * 1024 * 1024)
            if payload.get("mode") == ACTION_RECALL_DECISION_MODE else (3, MAX_RECALL_AUDIO_BYTES),
            on_response_sent=response_sent,
            on_cancel_settled=cancel_settled,
        )

    return app


def _recall_response(
    request_id: str,
    decision: ActionDecision,
    request: ActionDecisionRequest,
) -> dict[str, Any]:
    return _with_prompt_receipt({
        "request_id": request_id,
        "channel": decision.channel.value,
        "candidate_id": decision.candidate_id,
        "code": decision.code,
        "label": decision.label,
        "outcome": decision.outcome,
        "occupies_channels": list(decision.occupies_channels),
    }, request)


def _with_prompt_receipt(
    payload: dict[str, Any], request: ActionDecisionRequest,
) -> dict[str, Any]:
    snapshot = request.prompt_snapshot
    if snapshot is None:
        return payload
    return {
        **payload,
        "prompt_release_id": snapshot.release_id,
        "prompt_bundle_sha256": snapshot.bundle_sha256,
    }


def _emit_prompt_binding_drift(
    request: ActionDecisionRequest,
    config: ActionDecisionConfig,
) -> None:
    snapshot = request.prompt_snapshot
    if snapshot is None or (
        snapshot.binding.model_id == config.model_id
        and snapshot.binding.model_version == config.model_version
    ):
        return
    key = (
        snapshot.release_id,
        snapshot.bundle_sha256,
        snapshot.binding.model_id,
        snapshot.binding.model_version,
        config.model_id,
        config.model_version,
    )
    with _binding_warnings_lock:
        now = time.monotonic()
        last_report, suppressed = _binding_warnings.pop(key, (float("-inf"), 0))
        if now - last_report < _BINDING_WARNING_INTERVAL_SECONDS:
            _binding_warnings[key] = (last_report, suppressed + 1)
            return
        _binding_warnings[key] = (now, 0)
        if len(_binding_warnings) > _BINDING_WARNING_MAX_KEYS:
            _binding_warnings.popitem(last=False)
    emit_service_event(
        "omni-action-worker",
        "prompt.binding.drift",
        level=logging.WARNING,
        logger_name=__name__,
        request_id=request.trace_request_id or request.request_id,
        root_session_id=request.root_session_id or request.session_id,
        turn_id=request.trace_turn_id or request.turn_id,
        release_id=snapshot.release_id,
        bundle_sha256=snapshot.bundle_sha256,
        bound_model_id=snapshot.binding.model_id,
        bound_model_version=snapshot.binding.model_version,
        serving_model_id=config.model_id,
        serving_model_version=config.model_version,
        suppressed_since_last_report=suppressed,
        **_action_trace_fields(request),
    )


def _parse_request(
    raw: Any,
    *,
    media: tuple[StreamedMedia, ...],
    config: ActionDecisionConfig,
    require_prompt_snapshot: bool = True,
) -> ActionDecisionRequest:
    if not isinstance(raw, dict):
        raise ValueError("action decision payload must be an object")
    channel = DecisionChannel(_required_string(raw, "channel"))
    request_id = _required_string(raw, "request_id")
    if any(item.evidence_role == "assistant_spoken" for item in media) and not (
        channel is DecisionChannel.BODY and raw.get("turn_origin") == "assistant"
    ):
        raise ValueError("assistant audio requires an assistant body-action request")
    runtime_context = _object_field(raw, "runtime_context")
    (
        trace_request_id,
        root_session_id,
        agent_session_id,
        trace_turn_id,
    ) = _parse_log_context(
        raw, default_session_id=_required_string(raw, "session_id")
    )
    from sglang_omni.serve.agent_prompt_snapshot import decode_action_prompt_snapshot
    if require_prompt_snapshot and raw.get("prompt_snapshot") is None:
        raise ValueError("action decision requires Agent prompt_snapshot")
    prompt_snapshot = (
        decode_action_prompt_snapshot(raw["prompt_snapshot"])
        if raw.get("prompt_snapshot") is not None
        else None
    )
    request = ActionDecisionRequest(
        request_id=request_id,
        session_id=_required_string(raw, "session_id"),
        turn_id=_required_string(raw, "turn_id"),
        decision_point_id=_required_string(raw, "decision_point_id"),
        channel=channel,
        text=_optional_string(raw, "text"),
        language=_optional_string(raw, "language") or "zh-CN",
        character_prompt=_optional_string(raw, "character_prompt"),
        session_prompt=_optional_string(raw, "session_prompt"),
        reply_prefix=_optional_string(raw, "reply_prefix"),
        runtime_context=runtime_context,
        allowed_candidate_ids=_string_array(raw, "allowed_candidate_ids"),
        excluded_candidate_ids=_string_array(raw, "excluded_candidate_ids"),
        channel_enabled=_boolean(raw, "channel_enabled", True),
        prohibited=_boolean(raw, "prohibited", False),
        turn_origin=_optional_string(raw, "turn_origin") or "user",
        media=media,
        requested_action=parse_requested_action(raw.get("requested_action")),
        prompt_snapshot=prompt_snapshot,
        # User-reaction media has no executor timeline. Match the frozen r1
        # text/audio/image renderer without exposing transport frame ordinals
        # as meaningful millisecond evidence. Speech windows retain timing.
        simple_audio=(runtime_context.get("prompt_profile") == "persona-audio-window-v2"
                      and runtime_context.get("decision_mode") == "user_request"),
        trace_request_id=trace_request_id,
        root_session_id=root_session_id,
        agent_session_id=agent_session_id,
        trace_turn_id=trace_turn_id,
        trace_action_batch_id=_action_batch_from_context(raw),
    )
    _emit_prompt_binding_drift(request, config)
    return request


def _action_batch_from_context(raw: dict[str, Any]) -> str | None:
    value = raw.get("log_context", {}).get("action_batch_id")
    return value if valid_correlation_id(value) else None


def _parse_log_context(
    raw: dict[str, Any], *, default_session_id: str
) -> tuple[str | None, str, str, str | None]:
    context = raw.get("log_context", {})
    if not isinstance(context, dict):
        raise ValueError("log_context must be an object")
    trace_request_id = _optional_string(context, "request_id")
    root_session_id = _optional_string(
        context, "root_session_id"
    ) or _optional_string(raw, "root_session_id")
    agent_session_id = _optional_string(
        context, "agent_session_id"
    ) or _optional_string(raw, "agent_session_id")
    turn_id = _optional_string(context, "turn_id")
    for name, value in (
        ("request_id", trace_request_id),
        ("root_session_id", root_session_id),
        ("agent_session_id", agent_session_id),
        ("turn_id", turn_id),
    ):
        if value is not None and not valid_correlation_id(value):
            raise ValueError(f"log_context.{name} is not a valid correlation ID")
    root_session_id = root_session_id or correlation_id_or_digest(
        default_session_id, prefix="legacy_root"
    )
    agent_session_id = agent_session_id or correlation_id_or_digest(
        default_session_id, prefix="legacy_agent"
    )
    return trace_request_id, root_session_id, agent_session_id, turn_id


def _adopt_stream_log_request_id(
    payload: dict[str, Any],
    request_id: str,
    *,
    root_session_id: str | None = None,
    preserve_trace_id: bool = False,
) -> None:
    context = payload.get("log_context")
    if context is None:
        context = {}
    if not isinstance(context, dict):
        raise ValueError("log_context must be an object")
    context = dict(context)
    if not preserve_trace_id or context.get("request_id") is None:
        context["request_id"] = request_id
    if root_session_id is not None:
        context.setdefault("root_session_id", root_session_id)
    payload["log_context"] = context


def _required_string(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _optional_string(raw: dict[str, Any], key: str) -> str | None:
    value = raw.get(key)
    if value is not None and not isinstance(value, str):
        raise ValueError(f"{key} must be a string or null")
    return value


def _object_field(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return dict(value)


def _string_array(raw: dict[str, Any], key: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be a string array")
    return tuple(value)


def _boolean(raw: dict[str, Any], key: str, default: bool) -> bool:
    value = raw.get(key, default)
    if type(value) is not bool:
        raise ValueError(f"{key} must be a boolean")
    return value


def _outcome(channel: DecisionChannel, candidate_id: str) -> str:
    if candidate_id == "000":
        return "unsupported"
    if channel is DecisionChannel.BODY:
        return "no_action" if candidate_id == "IB0" else "execute"
    return "keep" if candidate_id == "IF0" else "apply"


def _request_digest(request: ActionDecisionRequest) -> str:
    value = {
        "request": {
            key: (
                item.value if isinstance(item, DecisionChannel)
                else {
                    "release_id": item.release_id,
                    "bundle_sha256": item.bundle_sha256,
                    "system_prompt_sha256": item.system_prompt_sha256,
                    **({"catalog_patch": item.catalog_patch} if item.catalog_patch else {}),
                } if key == "prompt_snapshot" and item is not None
                else item
            )
            for key, item in request.__dict__.items()
            if key not in {
                "media",
                "trace_request_id",
                "root_session_id",
                "agent_session_id",
                "trace_turn_id",
                "trace_action_batch_id",
            }
        },
        "media": [
            {
                "media_id": item.media_id,
                "kind": item.kind,
                "checksum": item.checksum,
                "start_ms": item.start_ms,
                "end_ms": item.end_ms,
                "evidence_role": item.evidence_role,
            }
            for item in request.media
        ],
    }
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()
