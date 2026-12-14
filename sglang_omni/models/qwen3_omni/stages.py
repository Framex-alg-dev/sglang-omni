# SPDX-License-Identifier: Apache-2.0
"""Stage factories for Qwen3-Omni pipelines.

Each factory returns either:
- A callable (compute_fn) for simple stages
- An OmniScheduler for AR stages
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from sglang_omni.models.qwen3_omni.action_timing import record_action_stage_timing
from sglang_omni.models.qwen3_omni.bootstrap import create_thinker_scheduler
from sglang_omni.models.qwen3_omni.components.audio_encoder import Qwen3OmniAudioEncoder
from sglang_omni.models.qwen3_omni.components.image_encoder import Qwen3OmniImageEncoder
from sglang_omni.models.qwen3_omni.components.preprocessor import Qwen3OmniPreprocessor
from sglang_omni.models.qwen3_omni.components.streaming_detokenizer import (
    create_streaming_detokenize_scheduler,
)
from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.models.qwen3_omni.request_builders import (
    apply_encoder_result,
    build_encoder_request,
)
from sglang_omni.profiler.event_recorder import emit as _emit_event
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.generation_batch_policy import (
    build_generation_batch_overrides,
    validate_generation_batch_policy,
)
from sglang_omni.scheduling.sglang_backend import (
    apply_encoder_mem_reserve,
    build_sglang_server_args,
)
from sglang_omni.scheduling.stage_cache import StageOutputCache
from sglang_omni.utils.gpu_memory import format_bytes_gib, get_process_gpu_memory_bytes
from sglang_omni.utils.misc import avail_gpu_mem

IMAGE_STAGE = "image_encoder"
AUDIO_STAGE = "audio_encoder"
THINKER_STAGE = "thinker"

logger = logging.getLogger(__name__)

# Image-encoder batching budget; the multiplier accounts for transient activations.
QWEN3_IMAGE_ENCODER_BATCH_BUDGET_BYTES = 10 * 1024**3
QWEN3_IMAGE_ENCODER_ACTIVATION_MULTIPLIER = 5

# CPU LRU cap for repeated-media encoder outputs.
QWEN3_ENCODER_CACHE_MAX_BYTES = 4 * 1024**3
QWEN3_ENCODER_CACHE_MAX_ENTRIES = 64


@dataclass(frozen=True)
class _ArMemoryContract:
    mem_fraction_static_pinned: bool
    effective_total_gpu_memory_fraction: float | None
    applied_encoder_mem_reserve: float


def _apply_qwen_thinker_encoder_reserve(
    server_args: Any,
    *,
    has_explicit_mem_fraction_static: bool,
    encoder_mem_reserve: float,
) -> bool:
    if has_explicit_mem_fraction_static:
        return False
    apply_encoder_mem_reserve(server_args, encoder_mem_reserve)
    return True


def _apply_colocated_ar_memory_contract(
    overrides: dict[str, Any],
    *,
    stage_name: str,
    total_gpu_memory_fraction: float | None,
    encoder_mem_reserve: float = 0.0,
) -> _ArMemoryContract:
    """Derive or validate SGLang AR memory args for a colocated stage."""

    if total_gpu_memory_fraction is None:
        return _ArMemoryContract(
            mem_fraction_static_pinned=overrides.get("mem_fraction_static") is not None,
            effective_total_gpu_memory_fraction=None,
            applied_encoder_mem_reserve=0.0,
        )

    explicit_mem_fraction = overrides.get("mem_fraction_static")
    if explicit_mem_fraction is not None:
        if encoder_mem_reserve:
            raise ValueError(
                f"Stage {stage_name} cannot apply encoder_mem_reserve when "
                "runtime.sglang_server_args.mem_fraction_static is explicitly set."
            )
        if abs(float(explicit_mem_fraction) - total_gpu_memory_fraction) > 1e-3:
            raise ValueError(
                f"Stage {stage_name} sets conflicting colocated memory "
                "contracts: runtime.resources.total_gpu_memory_fraction="
                f"{total_gpu_memory_fraction:.3f} and "
                "runtime.sglang_server_args.mem_fraction_static="
                f"{float(explicit_mem_fraction):.3f}. Use one value or make "
                "the explicit SGLang override match the stage total budget."
            )
        return _ArMemoryContract(
            mem_fraction_static_pinned=True,
            effective_total_gpu_memory_fraction=total_gpu_memory_fraction,
            applied_encoder_mem_reserve=0.0,
        )

    effective_total_gpu_memory_fraction = _apply_colocated_encoder_mem_reserve(
        total_gpu_memory_fraction,
        encoder_mem_reserve,
    )
    overrides["mem_fraction_static"] = effective_total_gpu_memory_fraction
    applied_encoder_mem_reserve = (
        encoder_mem_reserve
        if effective_total_gpu_memory_fraction != total_gpu_memory_fraction
        else 0.0
    )
    return _ArMemoryContract(
        mem_fraction_static_pinned=True,
        effective_total_gpu_memory_fraction=effective_total_gpu_memory_fraction,
        applied_encoder_mem_reserve=applied_encoder_mem_reserve,
    )


def _apply_colocated_encoder_mem_reserve(
    total_gpu_memory_fraction: float,
    encoder_mem_reserve: float,
) -> float:
    if not 0.0 <= encoder_mem_reserve < 1.0:
        raise ValueError("encoder_mem_reserve must be in [0, 1)")
    if encoder_mem_reserve == 0:
        return total_gpu_memory_fraction

    effective_total_gpu_memory_fraction = (
        total_gpu_memory_fraction - encoder_mem_reserve
    )
    if effective_total_gpu_memory_fraction < 0.1:
        raise ValueError(
            f"colocated total_gpu_memory_fraction {total_gpu_memory_fraction:.3f} "
            f"minus encoder_mem_reserve {encoder_mem_reserve:.3f} = "
            f"{effective_total_gpu_memory_fraction:.3f} is below the safe floor "
            "0.1; lower encoder_mem_reserve or increase the thinker stage budget."
        )
    return round(effective_total_gpu_memory_fraction, 3)


def load_state(payload: StagePayload) -> Qwen3OmniPipelineState:
    return Qwen3OmniPipelineState.from_dict(payload.data)


def store_state(payload: StagePayload, state: Qwen3OmniPipelineState) -> StagePayload:
    payload.data = state.to_dict()
    return payload


def _run_single_encoder_payload(
    payload: StagePayload,
    *,
    stage_name: str,
    model: Any,
    cache: StageOutputCache | None = None,
    reuse_audio_prefix: bool = True,
) -> StagePayload:
    started = time.perf_counter()
    model_ms = 0.0
    state = load_state(payload)
    request = build_encoder_request(state, stage_name=stage_name)
    if request.skip_result is not None:
        result = request.skip_result
        cache_status = "skip"
    else:
        result = _lookup_cached_encoder_output(
            request=request,
            request_id=payload.request_id,
            stage_name=stage_name,
            cache=cache,
        )
        if result is None:
            model_started = time.perf_counter()
            with torch.no_grad():
                incremental = (
                    _encode_audio_suffix_from_cache(request, model=model, cache=cache)
                    if stage_name == AUDIO_STAGE and reuse_audio_prefix
                    else None
                )
                result = (
                    incremental
                    if incremental is not None
                    else model(**request.model_inputs)
                )
            model_ms = (time.perf_counter() - model_started) * 1000.0
            cache_status = "incremental" if incremental is not None else "compute"
            _store_cached_encoder_output(
                request=request,
                request_id=payload.request_id,
                stage_name=stage_name,
                cache=cache,
                result=result,
            )
        else:
            cache_status = "hit"
    _log_action_media_event(
        payload,
        encoder_stage=stage_name,
        event="encoder_completed",
        cache_status=cache_status,
        cache_key=_short_cache_key(request.cache_key),
        input_bytes=_nested_tensor_bytes(request.model_inputs),
        output_bytes=_nested_tensor_bytes(result),
        wall_ms=round((time.perf_counter() - started) * 1000.0, 3),
        model_ms=round(model_ms, 3),
        batch_size=1,
    )
    record_action_stage_timing(
        payload,
        stage_name,
        cache_status=cache_status,
        cache_key=_short_cache_key(request.cache_key),
        model_ms=round(model_ms, 3),
    )
    apply_encoder_result(state, stage_name=stage_name, result=result)
    return store_state(payload, state)


def _image_request_is_batchable(request: Any) -> bool:
    if request.skip_result is not None:
        return False
    input_dict = request.model_inputs
    for key in (
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
    ):
        value = input_dict.get(key)
        if value is not None and not isinstance(value, torch.Tensor):
            return False
    return True


def _split_visual_features(
    tensor: torch.Tensor | None,
    *,
    start: int,
    end: int,
) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor[start:end]


def _split_visual_multiscale(
    tensors: list[torch.Tensor] | None,
    *,
    start: int,
    end: int,
) -> list[torch.Tensor] | None:
    if tensors is None:
        return None
    return [tensor[start:end] for tensor in tensors]


def _create_image_encoder_request_cost_fn(model: Qwen3OmniImageEncoder):
    merge = int(model.spatial_merge_size) ** 2
    hidden = int(model.out_hidden_size)
    output_layers = 1 + int(model.deepstack_layers)
    dtype_bytes = int(model.visual_dtype_bytes)

    def _cost(payload: StagePayload) -> int:
        state = load_state(payload)
        request = build_encoder_request(state, stage_name=IMAGE_STAGE)
        if request.skip_result is not None:
            return 0
        model_inputs = request.model_inputs
        raw_bytes = _tensor_bytes(model_inputs.get("pixel_values"))
        raw_bytes += _tensor_bytes(model_inputs.get("pixel_values_videos"))
        visual_tokens = _grid_visual_tokens(model_inputs.get("image_grid_thw"), merge)
        visual_tokens += _grid_visual_tokens(
            model_inputs.get("video_grid_thw"),
            merge,
        )
        output_bytes = visual_tokens * hidden * dtype_bytes * output_layers
        return (raw_bytes + output_bytes) * QWEN3_IMAGE_ENCODER_ACTIVATION_MULTIPLIER

    return _cost


def _tensor_bytes(value: Any) -> int:
    if not isinstance(value, torch.Tensor):
        return 0
    return int(value.numel() * value.element_size())


def _nested_tensor_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return _tensor_bytes(value)
    if isinstance(value, dict):
        return sum(_nested_tensor_bytes(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_nested_tensor_bytes(item) for item in value)
    return 0


def _encoder_cache_trace_enabled() -> bool:
    value = os.getenv("SGLANG_OMNI_TRACE_ENCODER_CACHE", "")
    return value.lower() not in ("", "0", "false", "no")
def _action_media_context(payload: StagePayload) -> dict[str, Any] | None:
    """Return safe correlation fields for action-media diagnostics."""
    request = getattr(payload, "request", None)
    metadata = getattr(request, "metadata", None)
    if (
        not isinstance(metadata, dict)
        or metadata.get("task") not in {"action_suffix_scoring", "action_direct"}
    ):
        return None
    logical_request_id = metadata.get("logical_request_id")
    logical_request_id = (
        str(logical_request_id) if logical_request_id is not None else None
    )
    turn_id = metadata.get("turn_id")
    if logical_request_id:
        match = re.search(r"-turn-(.+?)-action-", logical_request_id)
        if match:
            turn_id = match.group(1)
    return {
        "session_id": metadata.get("session_id"),
        "turn_id": turn_id,
        "action_stage": metadata.get("action_stage") or metadata.get("channel"),
        "logical_request_id": logical_request_id,
    }


def _log_action_media_event(
    payload: StagePayload,
    *,
    encoder_stage: str,
    event: str,
    **fields: Any,
) -> None:
    """Log action media processing without logging raw audio or image data."""
    context = _action_media_context(payload)
    if context is None:
        return
    record = {
        "event": event,
        "request_id": payload.request_id,
        "encoder_stage": encoder_stage,
        **context,
        **fields,
    }
    logger.info("action_media %s", json.dumps(record, ensure_ascii=False, default=str))



def _short_cache_key(cache_key: str | None) -> str:
    if not cache_key:
        return "-"
    if len(cache_key) <= 32:
        return cache_key
    return f"{cache_key[:16]}...{cache_key[-8:]}"


def _trace_encoder_cache(
    stage_name: str,
    action: str,
    *,
    request_id: str,
    cache_key: str | None,
    input_bytes: int | None = None,
    output_bytes: int | None = None,
    detail: str | None = None,
) -> None:
    if not _encoder_cache_trace_enabled():
        return
    parts = [
        f"stage={stage_name}",
        f"action={action}",
        f"req={request_id}",
        f"key={_short_cache_key(cache_key)}",
    ]
    if input_bytes is not None:
        parts.append(f"input_bytes={input_bytes}")
    if output_bytes is not None:
        parts.append(f"output_bytes={output_bytes}")
    if detail:
        parts.append(detail)
    logger.info("encoder_cache %s", " ".join(parts))


def _lookup_cached_encoder_output(
    *,
    request: Any,
    request_id: str,
    stage_name: str,
    cache: StageOutputCache | None,
) -> Any | None:
    if cache is None or request.cache_key is None:
        return None
    cached = cache.get(request.cache_key)
    if cached is None:
        _trace_encoder_cache(
            stage_name,
            "miss",
            request_id=request_id,
            cache_key=request.cache_key,
            input_bytes=_nested_tensor_bytes(request.model_inputs),
        )
        return None
    _trace_encoder_cache(
        stage_name,
        "hit",
        request_id=request_id,
        cache_key=request.cache_key,
        input_bytes=_nested_tensor_bytes(request.model_inputs),
        output_bytes=_nested_tensor_bytes(cached),
    )
    return cached


def _store_cached_encoder_output(
    *,
    request: Any,
    request_id: str,
    stage_name: str,
    cache: StageOutputCache | None,
    result: Any,
) -> None:
    if cache is None or request.cache_key is None:
        return
    cache.put(request.cache_key, result)
    _trace_encoder_cache(
        stage_name,
        "store",
        request_id=request_id,
        cache_key=request.cache_key,
        input_bytes=_nested_tensor_bytes(request.model_inputs),
        output_bytes=_nested_tensor_bytes(result),
    )


def _encode_audio_suffix_from_cache(request, *, model, cache):
    """Reuse a previous audio-list prefix and encode only newly appended rows."""
    keys = request.audio_prefix_cache_keys
    inputs = request.model_inputs
    features = inputs.get("input_features")
    mask = inputs.get("feature_attention_mask")
    lengths = inputs.get("audio_feature_lengths")
    if (
        cache is None
        or not isinstance(keys, list)
        or not isinstance(features, torch.Tensor)
        or not isinstance(lengths, torch.Tensor)
        or features.ndim != 3
        or lengths.ndim != 1
        or features.shape[0] != lengths.numel()
        or (
            mask is not None
            and (not isinstance(mask, torch.Tensor) or mask.shape[0] != lengths.numel())
        )
        or len(keys) != lengths.numel()
    ):
        return None
    for prefix_rows in range(len(keys) - 1, 0, -1):
        previous = cache.get(keys[prefix_rows - 1])
        if not isinstance(previous, dict):
            continue
        old_lengths = previous.get("audio_feature_lengths")
        old_output_lengths = previous.get("audio_output_lengths")
        old_embeds = previous.get("audio_embeds")
        if (
            not isinstance(old_lengths, torch.Tensor)
            or not isinstance(old_output_lengths, torch.Tensor)
            or not isinstance(old_embeds, torch.Tensor)
            or old_lengths.numel() != prefix_rows
            or old_output_lengths.numel() != prefix_rows
            or not torch.equal(old_lengths.cpu(), lengths[:prefix_rows].cpu())
            or int(old_output_lengths.sum().item()) != old_embeds.shape[0]
        ):
            continue
        suffix = model(
            input_features=features[prefix_rows:],
            feature_attention_mask=mask[prefix_rows:] if mask is not None else None,
            audio_feature_lengths=lengths[prefix_rows:],
        )
        new_embeds = suffix["audio_embeds"]
        new_lengths = suffix["audio_feature_lengths"]
        new_output_lengths = suffix["audio_output_lengths"]
        return {
            "audio_embeds": torch.cat(
                [old_embeds.to(device=new_embeds.device, dtype=new_embeds.dtype), new_embeds],
                dim=0,
            ),
            "audio_feature_lengths": torch.cat(
                [old_lengths.to(device=new_lengths.device, dtype=new_lengths.dtype), new_lengths],
                dim=0,
            ),
            "audio_output_lengths": torch.cat(
                [
                    old_output_lengths.to(
                        device=new_output_lengths.device,
                        dtype=new_output_lengths.dtype,
                    ),
                    new_output_lengths,
                ],
                dim=0,
            ),
        }
    return None


def _grid_visual_tokens(grid: Any, merge: int) -> int:
    if not isinstance(grid, torch.Tensor) or grid.numel() == 0:
        return 0
    return int((grid.to(dtype=torch.long).prod(dim=-1) // merge).sum().item())


def _batch_image_encoder_payloads(
    payloads: list[StagePayload],
    *,
    model: Any,
    cache: StageOutputCache | None = None,
) -> list[StagePayload]:
    results: list[StagePayload | None] = [None] * len(payloads)
    active: list[tuple[int, StagePayload, Any, Any]] = []
    duplicate_waiters: dict[str, list[tuple[int, StagePayload, Any]]] = {}
    active_cache_keys: set[str] = set()
    active_cache_leaders: dict[str, str] = {}

    for idx, payload in enumerate(payloads):
        state = load_state(payload)
        request = build_encoder_request(state, stage_name=IMAGE_STAGE)
        if request.skip_result is not None:
            results[idx] = _run_single_encoder_payload(
                payload,
                stage_name=IMAGE_STAGE,
                model=model,
                cache=cache,
            )
            continue

        cached = _lookup_cached_encoder_output(
            request=request,
            request_id=payload.request_id,
            stage_name=IMAGE_STAGE,
            cache=cache,
        )
        if cached is not None:
            _log_action_media_event(
                payload,
                encoder_stage=IMAGE_STAGE,
                event="encoder_completed",
                cache_status="hit",
                cache_key=_short_cache_key(request.cache_key),
                input_bytes=_nested_tensor_bytes(request.model_inputs),
                output_bytes=_nested_tensor_bytes(cached),
                model_ms=0.0,
                batch_size=1,
            )
            apply_encoder_result(state, stage_name=IMAGE_STAGE, result=cached)
            results[idx] = store_state(payload, state)
            continue

        if not _image_request_is_batchable(request):
            results[idx] = _run_single_encoder_payload(
                payload,
                stage_name=IMAGE_STAGE,
                model=model,
                cache=cache,
            )
            continue

        cache_key = request.cache_key
        if cache_key is not None and cache_key in active_cache_keys:
            duplicate_waiters.setdefault(cache_key, []).append((idx, payload, state))
            _trace_encoder_cache(
                IMAGE_STAGE,
                "dedup_same_batch",
                request_id=payload.request_id,
                cache_key=cache_key,
                input_bytes=_nested_tensor_bytes(request.model_inputs),
                detail=f"leader={active_cache_leaders[cache_key]}",
            )
            continue

        active.append((idx, payload, state, request))
        if cache_key is not None:
            active_cache_keys.add(cache_key)
            active_cache_leaders[cache_key] = payload.request_id

    if not active:
        return [result for result in results if result is not None]

    image_pixels: list[torch.Tensor] = []
    image_grids: list[torch.Tensor] = []
    video_pixels: list[torch.Tensor] = []
    video_grids: list[torch.Tensor] = []
    metas: list[dict[str, Any]] = []
    merge = model.spatial_merge_size**2

    for idx, payload, state, request in active:
        input_dict = request.model_inputs
        image_grid = input_dict.get("image_grid_thw")
        video_grid = input_dict.get("video_grid_thw")
        image_rows = (
            int(image_grid.shape[0]) if isinstance(image_grid, torch.Tensor) else 0
        )
        video_rows = (
            int(video_grid.shape[0]) if isinstance(video_grid, torch.Tensor) else 0
        )
        image_token_counts = (
            (image_grid.prod(-1) // merge).to(dtype=torch.long)
            if isinstance(image_grid, torch.Tensor)
            else None
        )
        video_token_counts = (
            (video_grid.prod(-1) // merge).to(dtype=torch.long)
            if isinstance(video_grid, torch.Tensor)
            else None
        )
        image_token_total = (
            int(image_token_counts.sum().item())
            if isinstance(image_token_counts, torch.Tensor)
            else 0
        )
        video_token_total = (
            int(video_token_counts.sum().item())
            if isinstance(video_token_counts, torch.Tensor)
            else 0
        )
        if isinstance(input_dict.get("pixel_values"), torch.Tensor):
            image_pixels.append(input_dict["pixel_values"])
            image_grids.append(image_grid)
        if isinstance(input_dict.get("pixel_values_videos"), torch.Tensor):
            video_pixels.append(input_dict["pixel_values_videos"])
            video_grids.append(video_grid)
        metas.append(
            {
                "idx": idx,
                "payload": payload,
                "state": state,
                "request": request,
                "image_rows": image_rows,
                "video_rows": video_rows,
                "image_token_total": image_token_total,
                "video_token_total": video_token_total,
            }
        )

    batched_inputs: dict[str, Any] = {}
    if image_pixels:
        batched_inputs["pixel_values"] = torch.cat(image_pixels, dim=0)
        batched_inputs["image_grid_thw"] = torch.cat(image_grids, dim=0)
    if video_pixels:
        batched_inputs["pixel_values_videos"] = torch.cat(video_pixels, dim=0)
        batched_inputs["video_grid_thw"] = torch.cat(video_grids, dim=0)

    model_started = time.perf_counter()
    with torch.no_grad():
        combined = model(**batched_inputs)
    model_ms = (time.perf_counter() - model_started) * 1000.0

    image_grid_all = combined.get("image_grid_thw")
    image_counts_all = combined.get("image_token_counts")
    image_embeds_all = combined.get("image_embeds")
    image_multiscale_all = combined.get("deepstack_visual_embeds_image")
    video_grid_all = combined.get("video_grid_thw")
    video_counts_all = combined.get("video_token_counts")
    video_embeds_all = combined.get("video_embeds")
    video_multiscale_all = combined.get("deepstack_visual_embeds_video")

    image_row_cursor = 0
    image_token_cursor = 0
    video_row_cursor = 0
    video_token_cursor = 0
    computed_by_cache_key: dict[str, dict[str, Any]] = {}
    for meta in metas:
        stage_result: dict[str, Any] = {}
        if meta["image_rows"] > 0:
            row_end = image_row_cursor + meta["image_rows"]
            token_end = image_token_cursor + meta["image_token_total"]
            stage_result["image_embeds"] = _split_visual_features(
                image_embeds_all, start=image_token_cursor, end=token_end
            )
            stage_result["image_grid_thw"] = image_grid_all[image_row_cursor:row_end]
            stage_result["image_token_counts"] = image_counts_all[
                image_row_cursor:row_end
            ]
            stage_result["deepstack_visual_embeds_image"] = _split_visual_multiscale(
                image_multiscale_all,
                start=image_token_cursor,
                end=token_end,
            )
            image_row_cursor = row_end
            image_token_cursor = token_end
        if meta["video_rows"] > 0:
            row_end = video_row_cursor + meta["video_rows"]
            token_end = video_token_cursor + meta["video_token_total"]
            stage_result["video_embeds"] = _split_visual_features(
                video_embeds_all, start=video_token_cursor, end=token_end
            )
            stage_result["video_grid_thw"] = video_grid_all[video_row_cursor:row_end]
            stage_result["video_token_counts"] = video_counts_all[
                video_row_cursor:row_end
            ]
            stage_result["deepstack_visual_embeds_video"] = _split_visual_multiscale(
                video_multiscale_all,
                start=video_token_cursor,
                end=token_end,
            )
            video_row_cursor = row_end
            video_token_cursor = token_end
        request = meta["request"]
        _store_cached_encoder_output(
            request=request,
            request_id=meta["payload"].request_id,
            stage_name=IMAGE_STAGE,
            cache=cache,
            result=stage_result,
        )
        if request.cache_key is not None:
            computed_by_cache_key[request.cache_key] = stage_result
        apply_encoder_result(meta["state"], stage_name=IMAGE_STAGE, result=stage_result)
        results[meta["idx"]] = store_state(meta["payload"], meta["state"])
        _log_action_media_event(
            meta["payload"],
            encoder_stage=IMAGE_STAGE,
            event="encoder_completed",
            cache_status="compute",
            cache_key=_short_cache_key(request.cache_key),
            input_bytes=_nested_tensor_bytes(request.model_inputs),
            output_bytes=_nested_tensor_bytes(stage_result),
            wall_ms=round(model_ms, 3),
            model_ms=round(model_ms, 3),
            batch_size=len(active),
        )

    for cache_key, waiters in duplicate_waiters.items():
        stage_result = computed_by_cache_key.get(cache_key)
        if stage_result is None:
            continue
        for idx, payload, state in waiters:
            apply_encoder_result(state, stage_name=IMAGE_STAGE, result=stage_result)
            results[idx] = store_state(payload, state)

    return [result for result in results if result is not None]


def _audio_request_is_batchable(request: Any) -> bool:
    if request.skip_result is not None:
        return False
    input_dict = request.model_inputs
    features = input_dict.get("input_features")
    if not isinstance(features, torch.Tensor):
        return False
    lengths = input_dict.get("audio_feature_lengths")
    mask = input_dict.get("feature_attention_mask")
    return (lengths is None or isinstance(lengths, torch.Tensor)) and (
        mask is None or isinstance(mask, torch.Tensor)
    )


def _normalize_audio_request_tensors(
    request: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_dict = request.model_inputs
    features = input_dict["input_features"]
    if features.ndim == 2:
        features = features.unsqueeze(0)

    lengths = input_dict.get("audio_feature_lengths")
    mask = input_dict.get("feature_attention_mask")
    if isinstance(lengths, torch.Tensor):
        lengths = lengths.to(dtype=torch.long).view(-1)
    elif isinstance(mask, torch.Tensor):
        lengths = mask.to(dtype=torch.long).sum(dim=1).view(-1)
    else:
        raise ValueError("audio_feature_lengths or feature_attention_mask is required")

    time_dim = features.shape[-1]
    if isinstance(mask, torch.Tensor):
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        mask = mask.to(dtype=torch.bool)
    else:
        steps = torch.arange(time_dim, dtype=torch.long).unsqueeze(0)
        mask = steps < lengths.unsqueeze(1)

    return features, mask, lengths


def _pad_audio_features(features: torch.Tensor, target_time: int) -> torch.Tensor:
    pad = target_time - int(features.shape[-1])
    if pad <= 0:
        return features
    return F.pad(features, (0, pad))


def _pad_audio_mask(mask: torch.Tensor, target_time: int) -> torch.Tensor:
    pad = target_time - int(mask.shape[-1])
    if pad <= 0:
        return mask
    return F.pad(mask, (0, pad), value=False)


def _batch_audio_encoder_payloads(
    payloads: list[StagePayload],
    *,
    model: Any,
    cache: StageOutputCache | None = None,
    reuse_audio_prefix: bool = True,
) -> list[StagePayload]:
    results: list[StagePayload | None] = [None] * len(payloads)
    active: list[tuple[int, StagePayload, Any, Any]] = []
    active_cache_keys: set[str] = set()
    duplicate_waiters: dict[str, list[tuple[int, StagePayload, Any]]] = {}

    for idx, payload in enumerate(payloads):
        state = load_state(payload)
        request = build_encoder_request(state, stage_name=AUDIO_STAGE)
        if request.skip_result is not None:
            results[idx] = _run_single_encoder_payload(
                payload,
                stage_name=AUDIO_STAGE,
                model=model,
                cache=cache,
                reuse_audio_prefix=reuse_audio_prefix,
            )
            continue

        cached = _lookup_cached_encoder_output(
            request=request,
            request_id=payload.request_id,
            stage_name=AUDIO_STAGE,
            cache=cache,
        )
        if cached is not None:
            _log_action_media_event(
                payload,
                encoder_stage=AUDIO_STAGE,
                event="encoder_completed",
                cache_status="hit",
                cache_key=_short_cache_key(request.cache_key),
                input_bytes=_nested_tensor_bytes(request.model_inputs),
                output_bytes=_nested_tensor_bytes(cached),
                model_ms=0.0,
                batch_size=1,
            )
            apply_encoder_result(state, stage_name=AUDIO_STAGE, result=cached)
            results[idx] = store_state(payload, state)
            record_action_stage_timing(
                payload,
                AUDIO_STAGE,
                cache_status="hit",
                cache_key=_short_cache_key(request.cache_key),
                model_ms=0.0,
            )
            continue

        if not _audio_request_is_batchable(request):
            results[idx] = _run_single_encoder_payload(
                payload,
                stage_name=AUDIO_STAGE,
                model=model,
                cache=cache,
                reuse_audio_prefix=reuse_audio_prefix,
            )
            continue

        if request.cache_key is not None and request.cache_key in active_cache_keys:
            duplicate_waiters.setdefault(request.cache_key, []).append(
                (idx, payload, state)
            )
            continue
        if request.cache_key is not None:
            active_cache_keys.add(request.cache_key)
        active.append((idx, payload, state, request))

    if not active:
        return [result for result in results if result is not None]

    normalized = []
    max_time = 0
    for idx, payload, state, request in active:
        features, mask, lengths = _normalize_audio_request_tensors(request)
        max_time = max(max_time, int(features.shape[-1]))
        normalized.append(
            {
                "idx": idx,
                "payload": payload,
                "state": state,
                "features": features,
                "mask": mask,
                "lengths": lengths,
                "count": int(lengths.shape[0]),
                "request": request,
            }
        )

    batched_features = torch.cat(
        [_pad_audio_features(item["features"], max_time) for item in normalized], dim=0
    )
    batched_mask = torch.cat(
        [_pad_audio_mask(item["mask"], max_time) for item in normalized], dim=0
    )
    batched_lengths = torch.cat([item["lengths"] for item in normalized], dim=0)
    model_started = time.perf_counter()

    with torch.no_grad():
        combined = model(
            input_features=batched_features,
            feature_attention_mask=batched_mask,
            audio_feature_lengths=batched_lengths,
        )
    model_ms = (time.perf_counter() - model_started) * 1000.0

    output_lengths = combined["audio_output_lengths"]
    embeds = combined["audio_embeds"]
    row_cursor = 0
    token_cursor = 0
    computed_by_cache_key: dict[str, dict[str, Any]] = {}
    for item in normalized:
        row_end = row_cursor + item["count"]
        req_output_lengths = output_lengths[row_cursor:row_end]
        token_end = token_cursor + int(req_output_lengths.sum().item())
        stage_result = {
            "audio_embeds": embeds[token_cursor:token_end],
            "audio_feature_lengths": combined["audio_feature_lengths"][
                row_cursor:row_end
            ],
            "audio_output_lengths": req_output_lengths,
        }
        _store_cached_encoder_output(
            request=item["request"],
            request_id=item["payload"].request_id,
            stage_name=AUDIO_STAGE,
            cache=cache,
            result=stage_result,
        )
        apply_encoder_result(item["state"], stage_name=AUDIO_STAGE, result=stage_result)
        results[item["idx"]] = store_state(item["payload"], item["state"])
        if item["request"].cache_key is not None:
            computed_by_cache_key[item["request"].cache_key] = stage_result
        row_cursor = row_end
        token_cursor = token_end
        _log_action_media_event(
            item["payload"],
            encoder_stage=AUDIO_STAGE,
            event="encoder_completed",
            cache_status="compute",
            cache_key=_short_cache_key(item["request"].cache_key),
            input_bytes=_nested_tensor_bytes(item["request"].model_inputs),
            output_bytes=_nested_tensor_bytes(stage_result),
            wall_ms=round(model_ms, 3),
            model_ms=round(model_ms, 3),
            batch_size=len(normalized),
        )
        record_action_stage_timing(
            item["payload"],
            AUDIO_STAGE,
            cache_status="compute",
            cache_key=_short_cache_key(item["request"].cache_key),
            model_ms=round(model_ms, 3),
        )

    for cache_key, waiters in duplicate_waiters.items():
        stage_result = computed_by_cache_key.get(cache_key)
        if stage_result is None:
            continue
        for idx, payload, state in waiters:
            apply_encoder_result(state, stage_name=AUDIO_STAGE, result=stage_result)
            results[idx] = store_state(payload, state)
            record_action_stage_timing(
                payload,
                AUDIO_STAGE,
                cache_status="shared",
                cache_key=_short_cache_key(cache_key),
                model_ms=0.0,
            )

    return [result for result in results if result is not None]


# ---------------------------------------------------------------------------
# Simple stages — return SimpleScheduler
# ---------------------------------------------------------------------------


def create_preprocessing_executor(
    model_path: str,
    *,
    thinker_max_seq_len: int | None = None,
    video_fps: float | None = None,
    video_max_frames: int | None = None,
    video_min_pixels: int | None = None,
    video_max_pixels: int | None = None,
    video_total_pixels: int | None = None,
):
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    preprocessor = Qwen3OmniPreprocessor(
        model_path=model_path,
        max_seq_len=thinker_max_seq_len,
        video_fps=video_fps,
        video_max_frames=video_max_frames,
        video_min_pixels=video_min_pixels,
        video_max_pixels=video_max_pixels,
        video_total_pixels=video_total_pixels,
    )

    async def _preprocess(payload: StagePayload) -> StagePayload:
        return await preprocessor(payload)

    return SimpleScheduler(_preprocess, release_session_callback=preprocessor.release_session)


def create_aggregate_executor():
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    def _identity(payload: StagePayload) -> StagePayload:
        return payload

    return SimpleScheduler(_identity)


def create_action_score_executor():
    """Terminal pass-through for the Thinker-produced action score result."""
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    def _identity(payload: StagePayload) -> StagePayload:
        return payload

    return SimpleScheduler(_identity)


def create_encoder_prefetch_executor():
    """A terminal sink after image encoding, without invoking the Thinker."""
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    def _ack(payload: StagePayload) -> StagePayload:
        # The image encoder has already populated its owner-scoped cache.
        # Never return the merged state: it contains torch.Tensor values and
        # terminal results cross the coordinator's msgpack boundary.
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={"prefetched": True},
        )

    return SimpleScheduler(_ack)



def _encoder_completion_recorder(device: str) -> Callable[[], torch.cuda.Event] | None:
    if torch.device(device).type != "cuda":
        return None

    def record() -> torch.cuda.Event:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        return event

    return record


def create_image_encoder_executor(
    model_path: str,
    *,
    device: str = "cuda",
    dtype: str | None = None,
    max_batch_wait_ms: int = 50,
    max_batch_size: int = 32,
):
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    if (
        isinstance(max_batch_size, bool)
        or not isinstance(max_batch_size, int)
        or max_batch_size < 1
    ):
        raise ValueError("image encoder max_batch_size must be a positive integer")

    model = Qwen3OmniImageEncoder(model_path=model_path, device=device, dtype=dtype)
    cache = StageOutputCache(
        max_size=QWEN3_ENCODER_CACHE_MAX_ENTRIES,
        max_bytes=QWEN3_ENCODER_CACHE_MAX_BYTES,
        # Keep visual features on the encoder device to avoid blocking D2H
        # copies of the main embedding and three DeepStack feature tensors.
        cache_device=device,
        ttl_seconds=60,
        max_owner_bytes=512 << 20,
        owner_fn=lambda key: key.rsplit("|owner=", 1)[-1] if "|owner=" in key else None,
    )

    def _encode(payload: StagePayload) -> StagePayload:
        started = time.perf_counter()
        _emit_event(
            request_id=payload.request_id,
            stage=None,
            event_name="encoder_start",
            metadata={"modality": "image", "batch_size": 1},
        )
        try:
            return _run_single_encoder_payload(
                payload,
                stage_name=IMAGE_STAGE,
                model=model,
                cache=cache,
            )
        finally:
            _emit_event(
                request_id=payload.request_id,
                stage=None,
                event_name="encoder_end",
                metadata={"modality": "image", "batch_size": 1},
            )
            record_action_stage_timing(
                payload,
                IMAGE_STAGE,
                wall_ms=round((time.perf_counter() - started) * 1000.0, 3),
                batch_size=1,
            )

    def _encode_batch(payloads: list[StagePayload]) -> list[StagePayload]:
        started = time.perf_counter()
        for p in payloads:
            _emit_event(
                request_id=p.request_id,
                stage=None,
                event_name="encoder_start",
                metadata={"modality": "image", "batch_size": len(payloads)},
            )
        try:
            return _batch_image_encoder_payloads(
                payloads,
                model=model,
                cache=cache,
            )
        finally:
            for p in payloads:
                _emit_event(
                    request_id=p.request_id,
                    stage=None,
                    event_name="encoder_end",
                    metadata={"modality": "image", "batch_size": len(payloads)},
                )
                record_action_stage_timing(
                    p,
                    IMAGE_STAGE,
                    wall_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    batch_size=len(payloads),
                )

    # Preserve the calibrated image-encoder batching shape and add a small
    # batch_wait so video benchmarks at concurrency=16 batch together.
    return SimpleScheduler(
        _encode,
        batch_compute_fn=_encode_batch,
        release_session_callback=cache.release_owner,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        request_cost_fn=_create_image_encoder_request_cost_fn(model),
        max_batch_cost=QWEN3_IMAGE_ENCODER_BATCH_BUDGET_BYTES,
        record_device_completion=_encoder_completion_recorder(device),
    )


def create_audio_encoder_executor(
    model_path: str,
    *,
    device: str = "cuda",
    dtype: str | None = None,
    max_batch_wait_ms: int = 50,
    reuse_audio_prefix: bool = True,
):
    from sglang_omni.scheduling.simple_scheduler import SimpleScheduler

    logger.info("Audio encoder prefix reuse enabled=%s", reuse_audio_prefix)
    model = Qwen3OmniAudioEncoder(model_path=model_path, device=device, dtype=dtype)
    cache = StageOutputCache(
        max_size=QWEN3_ENCODER_CACHE_MAX_ENTRIES,
        max_bytes=QWEN3_ENCODER_CACHE_MAX_BYTES,
        cache_device="cpu",
        ttl_seconds=60,
        max_owner_bytes=512 << 20,
        owner_fn=lambda key: key.rsplit("|owner=", 1)[-1] if "|owner=" in key else None,
    )

    def _encode(payload: StagePayload) -> StagePayload:
        started = time.perf_counter()
        _emit_event(
            request_id=payload.request_id,
            stage=None,
            event_name="encoder_start",
            metadata={"modality": "audio", "batch_size": 1},
        )
        try:
            return _run_single_encoder_payload(
                payload,
                stage_name=AUDIO_STAGE,
                model=model,
                cache=cache,
                reuse_audio_prefix=reuse_audio_prefix,
            )
        finally:
            _emit_event(
                request_id=payload.request_id,
                stage=None,
                event_name="encoder_end",
                metadata={"modality": "audio", "batch_size": 1},
            )
            record_action_stage_timing(
                payload,
                AUDIO_STAGE,
                wall_ms=round((time.perf_counter() - started) * 1000.0, 3),
                batch_size=1,
            )

    def _encode_batch(payloads: list[StagePayload]) -> list[StagePayload]:
        started = time.perf_counter()
        for p in payloads:
            _emit_event(
                request_id=p.request_id,
                stage=None,
                event_name="encoder_start",
                metadata={"modality": "audio", "batch_size": len(payloads)},
            )
        try:
            return _batch_audio_encoder_payloads(
                payloads,
                model=model,
                cache=cache,
                reuse_audio_prefix=reuse_audio_prefix,
            )
        finally:
            for p in payloads:
                _emit_event(
                    request_id=p.request_id,
                    stage=None,
                    event_name="encoder_end",
                    metadata={"modality": "audio", "batch_size": len(payloads)},
                )
                record_action_stage_timing(
                    p,
                    AUDIO_STAGE,
                    wall_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    batch_size=len(payloads),
                )

    return SimpleScheduler(
        _encode,
        batch_compute_fn=_encode_batch,
        release_session_callback=cache.release_owner,
        max_batch_size=32,
        max_batch_wait_ms=max_batch_wait_ms,
        record_device_completion=_encoder_completion_recorder(device),
    )


def create_decode_executor(model_path: str, cpu_num_threads: int | None = None):
    # In colocated pipelines this stage is created after Thinker, whose model
    # runner resets the process-wide intra-op pool. Apply an explicit override
    # here, matching the validated deployment hook; preserve defaults otherwise.
    if cpu_num_threads is not None and (
        isinstance(cpu_num_threads, bool)
        or not isinstance(cpu_num_threads, int)
        or cpu_num_threads < 1
    ):
        raise ValueError("cpu_num_threads must be a positive integer")
    scheduler = create_streaming_detokenize_scheduler(model_path)
    if cpu_num_threads is not None:
        previous = torch.get_num_threads()
        torch.set_num_threads(cpu_num_threads)
        logger.info("CPU intra-op threads after decoder initialization: %s -> %s",
                    previous, torch.get_num_threads())
    return scheduler


# ---------------------------------------------------------------------------
# AR stages — return OmniScheduler
# ---------------------------------------------------------------------------


def create_sglang_thinker_executor_from_config(
    model_path: str,
    *,
    gpu_id: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    thinker_max_seq_len: int = 8192,
    server_args_overrides: dict[str, Any] | None = None,
    encoder_mem_reserve: float = 0.05,
    speech_enabled: bool = False,
    total_gpu_memory_fraction: float | None = None,
    enable_async_decode: bool = True,
    async_decode_min_batch_size: int = 2,
    prefill_coalesce_requests: int = 0,
    prefill_coalesce_wait_ms: float = 60.0,
    prefill_coalesce_when_idle: bool = False,
):
    """Returns OmniScheduler for thinker."""
    # note (luojiaxuan):
    # The thinker runs prefill XOR decode per scheduler step, so under
    # concurrent streaming a large fraction of steps are prefill-only while
    # in-flight decodes stall (measured on Qwen3-Omni-30B TP=2, 32 streams:
    # ~98% of prefill steps had decode-ready reqs in running_batch passed over,
    # ~18/step). Mixed-chunk folds those running decodes into the chunk-prefill
    # (extend) step, restoring the decode duty cycle: +14% throughput and ~6%
    # lower computation-aware latency at quality parity, with no low-concurrency
    # regression and robustness to chunked_prefill_size (#760). Defaults here so
    # the streaming-SST thinker path benefits out of the box; either key can be
    # overridden via server_args_overrides (set enable_mixed_chunk=False to opt
    # out). Note: mixed-chunk only engages when chunked_prefill_size > 0.
    overrides = build_generation_batch_overrides(
        max_running_requests=64,
        server_args_overrides=server_args_overrides,
        disable_cuda_graph=False,
        enable_mixed_chunk=True,
        chunked_prefill_size=8192,
        sampling_backend="pytorch",
    )
    overrides["tp_size"] = tp_size
    has_explicit_colocated_mem_fraction = (
        total_gpu_memory_fraction is not None
        and overrides.get("mem_fraction_static") is not None
    )
    colocated_encoder_mem_reserve = (
        encoder_mem_reserve
        if total_gpu_memory_fraction is not None
        and not has_explicit_colocated_mem_fraction
        else 0.0
    )
    memory_contract = _apply_colocated_ar_memory_contract(
        overrides,
        stage_name="thinker",
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        encoder_mem_reserve=colocated_encoder_mem_reserve,
    )
    server_args = build_sglang_server_args(
        model_path,
        context_length=thinker_max_seq_len,
        **overrides,
    )
    validate_generation_batch_policy(
        model_name="Qwen3-Omni thinker",
        server_args=server_args,
    )
    if total_gpu_memory_fraction is None:
        encoder_reserve_applied = _apply_qwen_thinker_encoder_reserve(
            server_args,
            has_explicit_mem_fraction_static=(
                memory_contract.mem_fraction_static_pinned
            ),
            encoder_mem_reserve=encoder_mem_reserve,
        )
        effective_total_gpu_memory_fraction = total_gpu_memory_fraction
        applied_encoder_reserve = (
            encoder_mem_reserve if encoder_reserve_applied else 0.0
        )
    else:
        effective_total_gpu_memory_fraction = (
            memory_contract.effective_total_gpu_memory_fraction
        )
        applied_encoder_reserve = memory_contract.applied_encoder_mem_reserve

    pre_load_avail_mem = avail_gpu_mem(gpu_id)
    pre_load_process_mem = get_process_gpu_memory_bytes(gpu_id)
    logger.info(
        f"sglang_ar_startup stage=thinker gpu_id={gpu_id} tp_rank={tp_rank}/{tp_size} "
        f"context_length={thinker_max_seq_len} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction} "
        f"effective_total_gpu_memory_fraction={effective_total_gpu_memory_fraction} "
        f"mem_fraction_static={server_args.mem_fraction_static} "
        f"encoder_mem_reserve={applied_encoder_reserve} "
        f"pre_load_avail_mem={pre_load_avail_mem} "
        f"pid={os.getpid()} "
        f"pre_load_process_mem={format_bytes_gib(pre_load_process_mem)}"
    )
    scheduler = create_thinker_scheduler(
        server_args,
        gpu_id,
        speech_enabled=speech_enabled,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
        total_gpu_memory_fraction=effective_total_gpu_memory_fraction,
        enable_async_decode=enable_async_decode,
        async_decode_min_batch_size=async_decode_min_batch_size,
        prefill_coalesce_requests=prefill_coalesce_requests,
        prefill_coalesce_wait_ms=prefill_coalesce_wait_ms,
        prefill_coalesce_when_idle=prefill_coalesce_when_idle,
    )
    post_load_process_mem = get_process_gpu_memory_bytes(gpu_id)
    logger.info(
        f"sglang_ar_started stage=thinker gpu_id={gpu_id} tp_rank={tp_rank}/{tp_size} "
        f"context_length={thinker_max_seq_len} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction} "
        f"effective_total_gpu_memory_fraction={effective_total_gpu_memory_fraction} "
        f"mem_fraction_static={server_args.mem_fraction_static} "
        f"pre_load_avail_mem={pre_load_avail_mem} "
        f"post_load_avail_mem={avail_gpu_mem(gpu_id)} "
        f"pid={os.getpid()} "
        f"pre_load_process_mem={format_bytes_gib(pre_load_process_mem)}"
        f" post_load_process_mem={format_bytes_gib(post_load_process_mem)}"
    )
    return scheduler


def create_talker_ar_executor_from_config(
    model_path: str,
    *,
    gpu_id: int = 0,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    talker_max_seq_len: int = 4096,
    server_args_overrides: dict[str, Any] | None = None,
    speech_enabled: bool = True,
    feedback_enabled: bool = True,
    weight_prefix: str = "talker.",
    total_gpu_memory_fraction: float | None = None,
    enable_partial_start: bool = False,
    partial_start_min_chunks: int = 5,
):
    """Returns OmniScheduler for talker."""
    from sglang_omni.models.qwen3_omni.bootstrap import create_talker_scheduler

    # Note (Xuesong, Chenyang): cuda_graph defaults to ON for the talker
    # after #384, which routed talker MoE through `self.experts` (FusedMoE)
    # — the `fused_experts (full graph)` backend picked in #344. Caller can
    # override via factory_args or the `--talker-cuda-graph off` CLI flag.
    # Note (Xuesong): pytorch backend works around an sglang upstream gap —
    # Sampler.forward doesn't forward seed to flashinfer, so
    # under cuda graph the captured RNG is boot-dependent and ~5% of prompts
    # trigger degenerate AR loops (see #408). Revert once upstream lands.
    overrides = build_generation_batch_overrides(
        max_running_requests=32,
        server_args_overrides=server_args_overrides,
        disable_cuda_graph=False,
        sampling_backend="pytorch",
    )
    overrides["tp_size"] = tp_size
    _apply_colocated_ar_memory_contract(
        overrides,
        stage_name="talker_ar",
        total_gpu_memory_fraction=total_gpu_memory_fraction,
    )
    server_args = build_sglang_server_args(
        model_path,
        context_length=talker_max_seq_len,
        **overrides,
    )
    validate_generation_batch_policy(
        model_name="Qwen3-Omni talker_ar",
        server_args=server_args,
    )
    pre_load_avail_mem = avail_gpu_mem(gpu_id)
    pre_load_process_mem = get_process_gpu_memory_bytes(gpu_id)
    logger.info(
        f"sglang_ar_startup stage=talker_ar gpu_id={gpu_id} tp_rank={tp_rank}/{tp_size} "
        f"context_length={talker_max_seq_len} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction} "
        f"mem_fraction_static={server_args.mem_fraction_static} "
        f"pre_load_avail_mem={pre_load_avail_mem} "
        f"pid={os.getpid()} "
        f"pre_load_process_mem={format_bytes_gib(pre_load_process_mem)}"
    )
    scheduler = create_talker_scheduler(
        server_args,
        gpu_id,
        weight_prefix=weight_prefix,
        speech_enabled=speech_enabled,
        feedback_enabled=feedback_enabled,
        tp_rank=tp_rank,
        nccl_port=nccl_port,
        total_gpu_memory_fraction=total_gpu_memory_fraction,
        enable_partial_start=enable_partial_start,
        partial_start_min_chunks=partial_start_min_chunks,
    )
    post_load_process_mem = get_process_gpu_memory_bytes(gpu_id)
    logger.info(
        f"sglang_ar_started stage=talker_ar gpu_id={gpu_id} tp_rank={tp_rank}/{tp_size} "
        f"context_length={talker_max_seq_len} "
        f"total_gpu_memory_fraction={total_gpu_memory_fraction} "
        f"mem_fraction_static={server_args.mem_fraction_static} "
        f"pre_load_avail_mem={pre_load_avail_mem} "
        f"post_load_avail_mem={avail_gpu_mem(gpu_id)} "
        f"pid={os.getpid()} "
        f"pre_load_process_mem={format_bytes_gib(pre_load_process_mem)}"
        f" post_load_process_mem={format_bytes_gib(post_load_process_mem)}"
    )
    return scheduler
