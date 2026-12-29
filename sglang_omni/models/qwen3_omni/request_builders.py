# SPDX-License-Identifier: Apache-2.0
"""Engine request/response helpers for Qwen3-Omni stages."""

from __future__ import annotations

import copy
import functools
import hashlib
import logging
import os
import threading
import time
import uuid
from array import array
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
import xxhash

from sglang_omni.models.qwen3_omni.action_scoring import (
    ActionScoreCandidate,
    ActionSuffixScoreRequest,
    build_multimodal_cache_identity,
    tokenize_suffixes,
    validate_action_suffix_request,
)
from sglang_omni.models.qwen3_omni.components.talker_prefill import TalkerPrefillBuilder
from sglang_omni.models.qwen3_omni.payload_types import (
    Qwen3OmniPipelineState,
    ThinkerOutput,
)
from sglang_omni.models.qwen3_omni.pending_text_queue import (
    PendingTextTensorQueue,
    coerce_pending_text_queue,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.messages import OutgoingMessage
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.scheduling.types import ARRequestData

logger = logging.getLogger(__name__)

IMAGE_STAGE = "image_encoder"
AUDIO_STAGE = "audio_encoder"
THINKER_STAGE = "thinker"
DECODE_STAGE = "decode"
TALKER_STAGE = "talker_ar"
CODE2WAV_STAGE = "code2wav"
MM_AGGREGATE_STAGE = "mm_aggregate"
ACTION_SCORE_STAGE = "action_score"
ACTION_SCORE_TASK = "action_suffix_scoring"
ACTION_DIRECT_TASK = "action_direct"
ENCODER_PREFETCH_STAGE = "encoder_prefetch_done"
IMAGE_ENCODER_PREFETCH_TASK = "image_encoder_prefetch"
TURN_INTENT_TASK = "session_turn_intent"
TURN_ROUTER_TASK = "turn_router"
VISUAL_PROBE_TASKS = frozenset(
    {"session_visual_gesture_probe", "session_visual_arithmetic_probe"}
)
_ACTION_SELECTION_TOKEN_VALIDATION_LOCK = threading.Lock()
_VALIDATED_ACTION_SELECTION_TOKEN_MAPS: set[tuple[int, str]] = set()

# Note(Chenchen Hong): PyTorch sampling_seed must fit a positive int32.
MAX_INT32_POSITIVE = 0x7FFFFFFF


def _resolve_seed(params: dict[str, Any]) -> int | None:
    """Resolve random seed from request params (accepts both ``seed`` and ``sampling_seed``)."""
    for key in ("seed", "sampling_seed"):
        value = params.get(key)
        if value is not None:
            return int(value)
    return None


def is_action_scoring_request(request_or_payload: OmniRequest | StagePayload | None) -> bool:
    request = (
        request_or_payload.request
        if isinstance(request_or_payload, StagePayload)
        else request_or_payload
    )
    return bool(
        request is not None
        and isinstance(request.metadata, dict)
        and request.metadata.get("task") == ACTION_SCORE_TASK
    )


def is_image_encoder_prefetch_request(
    request_or_payload: OmniRequest | StagePayload | None,
) -> bool:
    request = (
        request_or_payload.request
        if isinstance(request_or_payload, StagePayload)
        else request_or_payload
    )
    return bool(
        request is not None
        and isinstance(request.metadata, dict)
        and request.metadata.get("task") == IMAGE_ENCODER_PREFETCH_TASK
    )


def realtime_latency_priority_plan(
    request_or_payload: OmniRequest | StagePayload | None,
) -> dict[str, Any] | None:
    """Return bounded scheduler hints for trusted realtime request classes.

    These hints affect admission order only; they do not alter prompts,
    sampling, candidates, or model outputs.  Turn intent gets an eighteen-token
    decode window: that covers the longest current visual-answer field and the
    canonical COPY route plus its required body target.  Visual probes only
    need prompt admission priority after that authoritative prefix selects the
    visual route.
    """

    request = (
        request_or_payload.request
        if isinstance(request_or_payload, StagePayload)
        else request_or_payload
    )
    metadata = getattr(request, "metadata", None)
    if not isinstance(metadata, dict):
        return None
    task = metadata.get("task")
    logical_request_id = metadata.get("logical_request_id")
    if metadata.get("runtime_workload_class") == "tool_transition":
        return {"stage": "reply_tool_transition", "logical_request_id": logical_request_id,
                "prefill_priority_s": .25, "decode_protect_steps": 4, "decode_protect_s": .1}
    if task == TURN_INTENT_TASK:
        return {
            "stage": "turn_intent_route",
            "logical_request_id": logical_request_id,
            "prefill_priority_s": 0.25,
            "decode_protect_steps": 18,
            "decode_protect_s": 0.20,
        }
    if task == TURN_ROUTER_TASK:
        return {
            "stage": "turn_router",
            "logical_request_id": logical_request_id,
            "prefill_priority_s": 0.25,
            "decode_protect_steps": 1,
            "decode_protect_s": 0.05,
        }
    if task == ACTION_DIRECT_TASK:
        return {
            "stage": "action_direct",
            "logical_request_id": logical_request_id,
            "prefill_priority_s": 0.25,
            "decode_protect_steps": 2,
            "decode_protect_s": 0.10,
        }
    if task in VISUAL_PROBE_TASKS and metadata.get("private_output") is True:
        return {
            "stage": "visual_probe",
            "logical_request_id": logical_request_id,
            "prefill_priority_s": 0.25,
            "decode_protect_steps": 0,
            "decode_protect_s": 0.0,
        }
    return None


def output_modalities(request: OmniRequest | None) -> set[str] | None:
    if request is None:
        return None
    metadata = request.metadata
    if not isinstance(metadata, dict):
        return None
    modalities = metadata.get("output_modalities")
    if modalities is None:
        return None
    if isinstance(modalities, str):
        values = (modalities,)
    elif isinstance(modalities, (list, tuple, set)):
        values = modalities
    else:
        return None
    return {str(modality).lower() for modality in values}


def should_generate_audio_output(
    payload_or_request: StagePayload | OmniRequest | None,
) -> bool:
    request = (
        payload_or_request.request
        if isinstance(payload_or_request, StagePayload)
        else payload_or_request
    )
    modalities = output_modalities(request)
    return modalities is None or "audio" in modalities


def resolve_thinker_next_stages(
    request_id: str, output: StagePayload
) -> str | list[str]:
    if is_action_scoring_request(output):
        return ACTION_SCORE_STAGE
    del request_id, output
    return DECODE_STAGE


def resolve_mm_aggregate_next_stages(
    request_id: str, output: StagePayload
) -> str | list[str]:
    del request_id
    if is_image_encoder_prefetch_request(output):
        return ENCODER_PREFETCH_STAGE
    if is_action_scoring_request(output):
        return THINKER_STAGE
    if should_generate_audio_output(output):
        return [THINKER_STAGE, TALKER_STAGE]
    return THINKER_STAGE


def resolve_thinker_stream_done_targets(
    request_id: str, output: StagePayload
) -> list[str]:
    del request_id
    if is_action_scoring_request(output):
        return []
    if should_generate_audio_output(output):
        return [TALKER_STAGE, DECODE_STAGE]
    return [DECODE_STAGE]


def resolve_terminal_stages(request: OmniRequest) -> list[str]:
    if is_image_encoder_prefetch_request(request):
        return [ENCODER_PREFETCH_STAGE]
    if is_action_scoring_request(request):
        return [ACTION_SCORE_STAGE]
    if should_generate_audio_output(request):
        return [DECODE_STAGE, CODE2WAV_STAGE]
    return [DECODE_STAGE]


def resolve_preprocessing_next_stages(
    request_id: str, output: StagePayload
) -> list[str]:
    del request_id
    state = Qwen3OmniPipelineState.from_dict(output.data)
    return [
        *_encoder_stages_with_model_inputs(state.encoder_inputs),
        MM_AGGREGATE_STAGE,
    ]


def resolve_mm_aggregate_wait_sources(
    request_id: str,
    from_stage: str,
    payload: StagePayload,
) -> list[str] | None:
    del request_id
    if from_stage != "preprocessing":
        return None
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    return ["preprocessing", *_active_encoder_stages(state.encoder_inputs)]


def project_thinker_to_action_score(payload: StagePayload) -> StagePayload:
    """Project the scheduler-produced score as the terminal response payload."""
    # The action-aware Thinker result adapter already converts the scheduler
    # data into the public score dictionary.  Keep this branch explicit so the
    # terminal stage never attempts to decode or run speech generation.
    if isinstance(payload.data, dict) and "scores" in payload.data:
        return payload

    # Keep a compatibility path for payloads produced by older adapters that
    # stored the result in the regular pipeline state.
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    thinker_out = state.thinker_out if isinstance(state.thinker_out, dict) else {}
    extra = thinker_out.get("extra_model_outputs", {})
    result = extra.get("action_scoring_result") if isinstance(extra, dict) else None
    if not isinstance(result, dict):
        raise RuntimeError("Thinker did not produce an action scoring result")
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=result,
    )


def project_thinker_to_decode(payload: StagePayload) -> StagePayload:
    """Keep decode payload focused on text detokenization state."""
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    state.thinker_inputs = {}
    state.stream_state = _copy_mutable_containers(state.stream_state)

    if isinstance(state.thinker_out, dict):
        thinker_out = dict(state.thinker_out)
        if "extra_model_outputs" in thinker_out:
            thinker_out["extra_model_outputs"] = {}
        state.thinker_out = thinker_out

    if state.engine_outputs:
        engine_outputs = dict(state.engine_outputs)
        thinker_engine_out = engine_outputs.get(THINKER_STAGE)
        if isinstance(thinker_engine_out, dict):
            thinker_engine_out = dict(thinker_engine_out)
            if "extra_model_outputs" in thinker_engine_out:
                thinker_engine_out["extra_model_outputs"] = {}
            engine_outputs[THINKER_STAGE] = thinker_engine_out
        state.engine_outputs = engine_outputs

    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=state.to_dict(),
    )


def project_talker_to_code2wav(payload: StagePayload) -> StagePayload:
    """Keep code2wav payload as a request latch; code tensors arrive by stream."""
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data={},
    )


@dataclass(slots=True)
class EncoderRequestData:
    """Typed encoder request data for pre-thinker stages."""

    model_inputs: dict[str, Any]
    cache_key: str | None = None
    skip_result: dict[str, Any] | None = None
    audio_prefix_cache_keys: list[str] | None = None


def build_encoder_request(
    state: Qwen3OmniPipelineState, *, stage_name: str
) -> EncoderRequestData:
    inputs = state.encoder_inputs.get(stage_name)
    if not isinstance(inputs, dict) or not inputs:
        return EncoderRequestData(model_inputs={}, skip_result={})
    if inputs.get("_skip"):
        skip_result = inputs.get("_result")
        return EncoderRequestData(
            model_inputs={},
            skip_result=skip_result if isinstance(skip_result, dict) else {},
        )
    cache_key = inputs.get("cache_key")
    model_inputs = {
        k: v for k, v in inputs.items()
        if k not in ("cache_key", "_active", "audio_prefix_cache_keys", "audio_item_cache_keys")
    }
    return EncoderRequestData(
        model_inputs=model_inputs,
        cache_key=str(cache_key) if cache_key is not None else None,
        audio_prefix_cache_keys=inputs.get("audio_prefix_cache_keys"),
    )


def apply_encoder_result(
    state: Qwen3OmniPipelineState,
    *,
    stage_name: str,
    result: Any,
) -> None:
    if isinstance(result, EncoderRequestData):
        encoder_out = result.skip_result if result.skip_result is not None else {}
    else:
        encoder_out = result if isinstance(result, dict) else {"result": result}

    state.encoder_outs[stage_name] = encoder_out
    state.engine_outputs[stage_name] = encoder_out


def build_lightweight_mm_inputs(mm_inputs: dict[str, Any]) -> dict[str, Any]:
    mm_image = mm_inputs.get("image", {})
    mm_audio = mm_inputs.get("audio", {})
    mm_video = mm_inputs.get("video", {})
    return {
        "image": _select_present_fields(mm_image, ("image_grid_thw",)),
        "audio": _select_present_fields(
            mm_audio,
            ("feature_attention_mask", "audio_feature_lengths"),
        ),
        "video": _select_present_fields(
            mm_video,
            ("video_grid_thw", "video_second_per_grid", "use_audio_in_video"),
        ),
    }


def project_preprocessing_to_image_encoder(payload: StagePayload) -> StagePayload:
    return _project_preprocessing_to_encoder(payload, stage_name=IMAGE_STAGE)


def project_preprocessing_to_audio_encoder(payload: StagePayload) -> StagePayload:
    return _project_preprocessing_to_encoder(payload, stage_name=AUDIO_STAGE)


def project_preprocessing_to_mm_aggregate(payload: StagePayload) -> StagePayload:
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    projected = Qwen3OmniPipelineState(
        prompt=dict(state.prompt) if isinstance(state.prompt, dict) else None,
        mm_inputs=build_lightweight_mm_inputs(state.mm_inputs),
        encoder_inputs=_project_encoder_input_metadata(state.encoder_inputs),
        stream_state=dict(state.stream_state),
    )
    return _payload_with_state(payload, projected)


def project_encoder_to_mm_aggregate(payload: StagePayload) -> StagePayload:
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    stage_name = _single_encoder_stage_name(state)
    encoder_out = state.encoder_outs.get(stage_name, {})
    projected = Qwen3OmniPipelineState(encoder_outs={stage_name: encoder_out})
    return _payload_with_state(payload, projected)


# note (Yue Yin): the talker prefill uses only image/video/audio embeds, never deepstack.
_TALKER_UNUSED_MODEL_INPUT_KEYS = (
    "image_deepstack_visual_embeds",
    "video_deepstack_visual_embeds",
    "deepstack_visual_embeds",
)


def project_mm_aggregate_to_talker_ar(payload: StagePayload) -> StagePayload:
    """Early-submit projection: ship prompt + thinker_inputs to the talker."""
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    thinker_inputs = (
        dict(state.thinker_inputs) if isinstance(state.thinker_inputs, dict) else {}
    )
    model_inputs = thinker_inputs.get("model_inputs")
    if isinstance(model_inputs, dict):
        thinker_inputs["model_inputs"] = {
            k: v
            for k, v in model_inputs.items()
            if k not in _TALKER_UNUSED_MODEL_INPUT_KEYS
        }
    projected = Qwen3OmniPipelineState(
        prompt=dict(state.prompt) if isinstance(state.prompt, dict) else None,
        thinker_inputs=thinker_inputs,
    )
    return _payload_with_state(payload, projected)


def _project_preprocessing_to_encoder(
    payload: StagePayload,
    *,
    stage_name: str,
) -> StagePayload:
    state = Qwen3OmniPipelineState.from_dict(payload.data)
    projected = Qwen3OmniPipelineState(
        encoder_inputs=_select_encoder_inputs(
            state.encoder_inputs, stage_name=stage_name
        )
    )
    return _payload_with_state(payload, projected)


def _payload_with_state(
    payload: StagePayload, state: Qwen3OmniPipelineState
) -> StagePayload:
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data=state.to_dict(),
    )


def _copy_mutable_containers(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        return {key: _copy_mutable_containers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_mutable_containers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_mutable_containers(item) for item in value)
    if isinstance(value, set):
        return {_copy_mutable_containers(item) for item in value}
    if isinstance(value, bytearray):
        return bytearray(value)
    return value


def _select_encoder_inputs(
    encoder_inputs: dict[str, dict[str, Any]],
    *,
    stage_name: str,
) -> dict[str, dict[str, Any]]:
    stage_inputs = encoder_inputs.get(stage_name)
    if not isinstance(stage_inputs, dict):
        return {}
    # Local fan-out requires disjoint mutable containers. Keep the read-only
    # feature tensors by reference; isolate the per-request lists of keys.
    if stage_name == AUDIO_STAGE and stage_inputs.get("audio_prefix_cache_keys"):
        return {stage_name: _copy_mutable_containers(stage_inputs)}
    return {stage_name: dict(stage_inputs)}


def _project_encoder_input_metadata(
    encoder_inputs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    projected: dict[str, dict[str, Any]] = {}
    for stage_name, stage_inputs in encoder_inputs.items():
        if not isinstance(stage_inputs, dict):
            continue
        stage_metadata: dict[str, Any] = {}
        cache_key = stage_inputs.get("cache_key")
        if cache_key is not None:
            stage_metadata["cache_key"] = cache_key
        if stage_name == AUDIO_STAGE and stage_inputs.get("audio_item_cache_keys"):
            stage_metadata["audio_item_cache_keys"] = list(stage_inputs["audio_item_cache_keys"])
        if stage_inputs.get("_skip"):
            stage_metadata["_skip"] = True
        elif _is_active_encoder_branch(stage_name, stage_inputs):
            stage_metadata["_active"] = True
        if stage_metadata:
            projected[stage_name] = stage_metadata
    return projected


def _encoder_stages_with_model_inputs(
    encoder_inputs: dict[str, dict[str, Any]],
) -> list[str]:
    return [
        stage_name
        for stage_name in (IMAGE_STAGE, AUDIO_STAGE)
        if _has_encoder_model_input(stage_name, encoder_inputs.get(stage_name))
    ]


def _active_encoder_stages(
    encoder_inputs: dict[str, dict[str, Any]],
) -> list[str]:
    return [
        stage_name
        for stage_name in (IMAGE_STAGE, AUDIO_STAGE)
        if _is_active_encoder_branch(stage_name, encoder_inputs.get(stage_name))
    ]


def _is_active_encoder_branch(stage_name: str, stage_inputs: Any) -> bool:
    if not isinstance(stage_inputs, dict) or stage_inputs.get("_skip"):
        return False
    active_marker = stage_inputs.get("_active")
    if active_marker is not None:
        return active_marker is True
    return _has_encoder_model_input(stage_name, stage_inputs)


def _has_encoder_model_input(stage_name: str, stage_inputs: Any) -> bool:
    if not isinstance(stage_inputs, dict) or stage_inputs.get("_skip"):
        return False
    if stage_inputs.get("_active") is False:
        return False
    if stage_name == IMAGE_STAGE:
        return (
            stage_inputs.get("pixel_values") is not None
            or stage_inputs.get("pixel_values_videos") is not None
        )
    if stage_name == AUDIO_STAGE:
        return stage_inputs.get("input_features") is not None
    return False


def _select_present_fields(
    source: dict[str, Any],
    keys: tuple[str, ...],
) -> dict[str, Any]:
    selected: dict[str, Any] = {}
    for key in keys:
        value = source.get(key)
        if value is not None:
            selected[key] = value
    return selected


def _single_encoder_stage_name(state: Qwen3OmniPipelineState) -> str:
    if len(state.encoder_outs) != 1:
        raise ValueError(
            f"Expected exactly one encoder output in payload, got {sorted(state.encoder_outs)}"
        )
    return next(iter(state.encoder_outs))


def build_thinker_request(
    state: Qwen3OmniPipelineState,
    *,
    params: dict[str, Any],
) -> ARRequestData:
    prompt = state.prompt
    input_ids = prompt["input_ids"]
    attention_mask = prompt.get("attention_mask")
    thinker_inputs = state.thinker_inputs or {}

    model_inputs = dict(thinker_inputs.get("model_inputs", {}))
    if not model_inputs:
        model_inputs = {
            k: v for k, v in thinker_inputs.items() if k != "capture_model_output_keys"
        }

    capture_keys = thinker_inputs.get("capture_model_output_keys", ())
    if "attention_mask" in model_inputs:
        model_inputs.pop("attention_mask", None)

    return ARRequestData(
        input_ids=input_ids.to(dtype=torch.long),
        attention_mask=(
            attention_mask if isinstance(attention_mask, torch.Tensor) else None
        ),
        model_inputs=model_inputs,
        capture_model_output_keys=tuple(capture_keys) if capture_keys else (),
        max_new_tokens=params.get("max_new_tokens"),
        temperature=params.get("temperature", 0.0),
    )


def _compute_mrope_positions(
    input_ids: torch.Tensor,
    model_inputs: dict[str, Any],
    thinker_config: Any,
) -> torch.Tensor | None:
    """Compute M-RoPE positions for multimodal inputs."""
    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

    image_grid_thw = model_inputs.get("image_grid_thw")
    video_grid_thw = model_inputs.get("video_grid_thw")
    spatial_merge_size = thinker_config.vision_config.spatial_merge_size
    image_token_id = thinker_config.image_token_id
    video_token_id = thinker_config.video_token_id
    vision_start_token_id = thinker_config.vision_start_token_id
    tokens_per_second = thinker_config.vision_config.tokens_per_second
    audio_token_id = thinker_config.audio_token_id
    audio_start_token_id = thinker_config.audio_start_token_id
    position_id_per_seconds = thinker_config.position_id_per_seconds
    use_audio_in_video = model_inputs.get("use_audio_in_video", False)
    audio_feature_lengths = model_inputs.get("audio_feature_lengths")

    ids_2d = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids

    # Move all tensors to CPU — get_rope_index creates CPU tensors internally
    ids_2d = ids_2d.cpu()
    if isinstance(image_grid_thw, torch.Tensor):
        image_grid_thw = image_grid_thw.cpu()
    if isinstance(video_grid_thw, torch.Tensor):
        video_grid_thw = video_grid_thw.cpu()
    second_per_grid_ts = model_inputs.get("video_second_per_grid")
    if isinstance(second_per_grid_ts, torch.Tensor):
        second_per_grid_ts = second_per_grid_ts.cpu()
    if isinstance(audio_feature_lengths, torch.Tensor):
        audio_feature_lengths = audio_feature_lengths.cpu()

    kwargs: dict[str, Any] = {
        "audio_token_id": audio_token_id,
        "audio_start_token_id": audio_start_token_id,
        "position_id_per_seconds": position_id_per_seconds,
        "use_audio_in_video": use_audio_in_video,
        "audio_seqlens": audio_feature_lengths,
    }

    mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index(
        spatial_merge_size=spatial_merge_size,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        vision_start_token_id=vision_start_token_id,
        model_type="qwen3_omni_moe",
        tokens_per_second=tokens_per_second,
        input_ids=ids_2d,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=second_per_grid_ts,
        **kwargs,
    )
    # mrope_positions: [3, 1, seq_len] -> [3, seq_len]
    return mrope_positions.squeeze(1), mrope_position_delta


def build_sglang_thinker_request(
    state: Qwen3OmniPipelineState,
    *,
    params: dict[str, Any],
    tokenizer: Any,
    vocab_size: int,
    request_id: str | None = None,
    thinker_config: Any = None,
) -> "SGLangARRequestData":
    """Build SGLangARRequestData from pipeline state.

    Constructs a SGLang Req with normalized SamplingParams, then wraps it
    in SGLangARRequestData (which inherits ARRequestData).
    """
    from sglang.srt.managers.schedule_batch import MultimodalInputs, Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    # SGLangARRequestData already imported at module level

    prompt = state.prompt
    input_ids = prompt["input_ids"]
    original_input_ids = input_ids

    attention_mask = prompt.get("attention_mask")
    thinker_inputs = state.thinker_inputs or {}

    model_inputs = dict(thinker_inputs.get("model_inputs", {}))
    if not model_inputs:
        model_inputs = {
            k: v
            for k, v in thinker_inputs.items()
            if k not in (
                "capture_model_output_keys",
                "media_cache_keys",
                "audio_cache_segments",
            )
        }
    capture_keys = thinker_inputs.get("capture_model_output_keys", ())
    media_cache_keys = thinker_inputs.get("media_cache_keys", {})
    audio_segments = thinker_inputs.get("audio_cache_segments")
    pad_values: dict[str, int] = {}
    audio_pad_values: list[int] | None = None
    if isinstance(audio_segments, dict) and thinker_config is not None:
        segment_keys = audio_segments.get("keys")
        segment_lengths = audio_segments.get("lengths")
        if (
            isinstance(segment_keys, list)
            and segment_keys
            and all(isinstance(key, str) and key for key in segment_keys)
            and isinstance(segment_lengths, torch.Tensor)
            and segment_lengths.numel() == len(segment_keys)
        ):
            lengths = [int(value) for value in segment_lengths.tolist()]
            audio_positions = torch.where(input_ids == thinker_config.audio_token_id)[0]
            if all(length > 0 for length in lengths) and sum(lengths) == audio_positions.numel():
                input_ids = input_ids.clone()
                audio_pad_values = []
                cursor = 0
                for key, length in zip(segment_keys, lengths):
                    pad_val = vocab_size + xxhash.xxh3_64(key.encode()).intdigest() % (1 << 62)
                    input_ids[audio_positions[cursor : cursor + length]] = pad_val
                    audio_pad_values.append(pad_val)
                    cursor += length
    if media_cache_keys and thinker_config is not None:
        token_id_map: dict[int, int] = {}
        for modality, orig_token_id in [
            ("image", thinker_config.image_token_id),
            ("video", thinker_config.video_token_id),
            ("audio", thinker_config.audio_token_id),
        ]:
            cache_key = media_cache_keys.get(modality)
            if cache_key is None or (modality == "audio" and audio_pad_values is not None):
                continue
            h = xxhash.xxh3_64(cache_key.encode()).intdigest()
            pad_val = vocab_size + h % (1 << 62)
            pad_values[modality] = pad_val
            token_id_map[orig_token_id] = pad_val
        if token_id_map:
            input_ids = input_ids.clone()
            for orig_id, pad_val in token_id_map.items():
                input_ids[input_ids == orig_id] = pad_val
        if pad_values:
            model_inputs["pad_values"] = pad_values
    if audio_pad_values is not None:
        model_inputs["audio_pad_values"] = audio_pad_values
    if "attention_mask" in model_inputs:
        model_inputs.pop("attention_mask", None)
    input_ids_list = input_ids.to(dtype=torch.long).tolist()

    max_new_tokens = params.get("max_new_tokens", 2048)
    temperature = params.get("temperature", 0.0)
    top_p = params.get("top_p", 1.0)
    top_k = params.get("top_k", -1)
    min_p = params.get("min_p", 0.0)
    repetition_penalty = params.get("repetition_penalty", 1.0)
    stop = params.get("stop") or []
    stop_token_ids = params.get("stop_token_ids") or []
    min_new_tokens = params.get("min_new_tokens", 0)
    ignore_eos = params.get("ignore_eos", False)
    regex = params.get("regex")
    json_schema = params.get("json_schema")
    seed = _resolve_seed(params)

    # Build SGLang SamplingParams and normalize
    sampling_params = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        stop=stop,
        stop_token_ids=stop_token_ids,
        min_new_tokens=min_new_tokens,
        ignore_eos=ignore_eos,
        regex=regex,
        json_schema=json_schema,
        sampling_seed=seed,
    )
    sampling_params.normalize(tokenizer)
    sampling_params.verify(vocab_size)

    top_logprobs_num = params.get("top_logprobs_num", 0)
    if isinstance(top_logprobs_num, bool) or not isinstance(top_logprobs_num, int):
        raise ValueError("top_logprobs_num must be an integer")
    if not 0 <= top_logprobs_num <= 20:
        raise ValueError("top_logprobs_num must be between 0 and 20")
    return_logprob = bool(
        params.get("return_logprob")
        or top_logprobs_num > 0
        or isinstance(params.get("action_scoring"), dict)
    )

    # Build SGLang Req
    rid = request_id or "req-0"
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=input_ids_list,
        sampling_params=sampling_params,
        return_logprob=return_logprob,
        top_logprobs_num=top_logprobs_num,
        vocab_size=vocab_size,
    )
    req.tokenizer = tokenizer
    if return_logprob:
        # GenerateRequest exposes output-token logprobs only.  Req defaults
        # logprob_start_len to zero, which asks SGLang for prompt logprobs and
        # consequently caps radix-prefix matching at zero tokens.  Start at
        # the end of the prompt so output confidence remains available while
        # static text before dynamic audio/images can reuse its cached KV.
        req.logprob_start_len = len(input_ids_list)
    if prompt.get("cache_owner"):
        req.extra_key = "qwen3-omni-private:owner:" + str(prompt["cache_owner"])

    # Compute M-RoPE positions and attach multimodal_inputs to Req
    if thinker_config is not None and model_inputs:
        mrope_result = _compute_mrope_positions(
            original_input_ids.to(dtype=torch.long), model_inputs, thinker_config
        )
        if mrope_result is not None:
            mrope_positions, mrope_position_delta = mrope_result
            mm_inputs = MultimodalInputs(mm_items=[])
            mm_inputs.mrope_positions = mrope_positions
            mm_inputs.mrope_position_delta = mrope_position_delta
            req.multimodal_inputs = mm_inputs

    # Ordinary action generation opts into the same verified scoped radix
    # cache as suffix scoring. Only the rendered system-message boundary is
    # public; current text, media and generated tokens remain request-private.
    prompt_cache = prompt.get("action_scoring_cache")
    if (
        os.environ.get("SGLANG_OMNI_SCOPED_RADIX_CACHE") == "1"
        and isinstance(prompt_cache, dict)
        and not getattr(req, "lora_id", None)
    ):
        positions = getattr(
            getattr(req, "multimodal_inputs", None),
            "mrope_positions",
            None,
        )
        scope_boundaries = _verified_scope_boundaries(
            prompt_cache,
            positions,
            len(input_ids_list),
        )
        if scope_boundaries is not None:
            from sglang_omni.scheduling.sglang_backend.scoped_cache import (
                PrefixScopes,
            )

            public_end, session_end = scope_boundaries
            if (
                public_end
                and os.environ.get("SGLANG_OMNI_ACTION_STABLE_PAIRS") == "1"
                and ":r14:" in prompt_cache["scope_family"]
            ):
                # A release can serve several personas and catalogs. Include
                # the verified system tokens in the scheduler's warm hint.
                # Actual KV ownership is still decided by PrefixScopes below.
                req._omni_action_prefix_end = public_end
                req._omni_action_prefix_hash = xxhash.xxh3_64(
                    array("q", input_ids_list[:public_end])
                ).intdigest()
            req.extra_key = PrefixScopes(
                family=prompt_cache["scope_family"],
                public_end=public_end,
                session_end=session_end,
                session=prompt_cache["scope_session"],
                request=prompt_cache["scope_request"],
            ).encode()

    req.omni_model_inputs = model_inputs if model_inputs else None
    req._omni_consumed = None
    req._codec_suppress_tokens = None

    # Build SGLangARRequestData — output_ids points to req.output_ids
    data = SGLangARRequestData(
        input_ids=input_ids.to(dtype=torch.long),
        attention_mask=(
            attention_mask if isinstance(attention_mask, torch.Tensor) else None
        ),
        model_inputs=model_inputs,
        capture_model_output_keys=tuple(capture_keys) if capture_keys else (),
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        output_ids=req.output_ids,
        req=req,
    )
    data.return_logprob = bool(params.get("return_logprob") or top_logprobs_num > 0)
    data.top_logprobs_num = top_logprobs_num
    action_spec = params.get("action_scoring")
    if isinstance(action_spec, dict):
        return _prepare_action_scoring_request(
            data,
            state=state,
            action_spec=action_spec,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            thinker_config=thinker_config,
            request_id=rid,
        )
    return data


def _extend_action_mrope_positions(positions: Any, suffix_len: int) -> Any:
    """Extend text-only M-RoPE positions for a candidate suffix.

    The shared multimodal prefix keeps its three rotary axes.  Candidate
    tokens are ordinary text, so each axis advances from the last prefix
    position.  Keeping this explicit prevents candidate requests from
    silently reusing a shorter position tensor than their input IDs.
    """
    if positions is None or suffix_len <= 0:
        return positions
    if not isinstance(positions, torch.Tensor) or positions.shape[-1] == 0:
        return positions
    steps = torch.arange(1, suffix_len + 1, dtype=positions.dtype, device=positions.device)
    shape = [1] * (positions.ndim - 1) + [suffix_len]
    increments = steps.reshape(shape)
    return torch.cat([positions, positions[..., -1:] + increments], dim=-1)


def _resolve_action_terminal_token_id(tokenizer: Any) -> int:
    """Resolve the ChatML assistant-turn terminator used by Qwen3-Omni."""
    token_id = None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        token_id = convert("<|im_end|>")
        if token_id == getattr(tokenizer, "unk_token_id", None):
            token_id = None
    if token_id is None:
        token_id = getattr(tokenizer, "eos_token_id", None)
    if token_id is None or int(token_id) < 0:
        raise ValueError("tokenizer does not define an <|im_end|>/EOS token")
    return int(token_id)


@functools.lru_cache(maxsize=64)
def _cached_short_action_suffix_ids(
    tokenizer: Any,
    suffixes: tuple[str, ...],
    terminal_token_id: int,
) -> tuple[tuple[int, ...], ...]:
    """Tokenize prefix-independent short action IDs once per catalog shape.

    Session-start prewarm traverses this builder before ordinary turns, so the
    production short-ID catalog normally populates this cache during prewarm.
    Unlike descriptive suffixes, these IDs are explicitly tokenized without a
    prefix and can therefore be reused safely across turns and sessions that
    share the tokenizer and catalog suffixes.
    """
    return tuple(
        (
            *tuple(
                int(value)
                for value in tokenizer.encode(suffix, add_special_tokens=False)
            ),
            int(terminal_token_id),
        )
        for suffix in suffixes
    )


def _verified_scope_boundaries(prompt_cache, positions, cache_prefix_token_count):
    """Share only a published, ordinary-position prefix before private media.

    Media after this causal prefix cannot affect its KV. Everything following
    it stays request-private, including identical media in the same session.
    The parent and its candidate suffixes still use that one request scope.
    """
    if not isinstance(prompt_cache, dict) or "public_prefix_token_count" not in prompt_cache:
        return None
    public_end = min(prompt_cache["public_prefix_token_count"], cache_prefix_token_count)
    has_media = prompt_cache.get("scope_has_media", False)
    # Generated combinations need not be public to be reusable in one session.
    # Trust only the exact pre-media session boundary verified by preprocessing.
    session_verified = prompt_cache.get("session_instruction_cached") is True
    session_end = cache_prefix_token_count if (not has_media or session_verified) else public_end
    if positions is None:
        return None if has_media else (public_end, session_end)
    if positions.shape[-1] < session_end:
        return None
    prefix_positions = positions[..., :session_end]
    ordinary = torch.arange(session_end, device=positions.device).expand_as(prefix_positions)
    if not torch.equal(prefix_positions, ordinary):
        return None
    return public_end, session_end


def _prepare_action_scoring_request(
    prefix_data: SGLangARRequestData,
    *,
    state: Qwen3OmniPipelineState,
    action_spec: dict[str, Any],
    tokenizer: Any,
    vocab_size: int,
    thinker_config: Any,
    request_id: str,
) -> SGLangARRequestData:
    """Expand one logical action request into a prefix Req and candidate Reqs."""
    from sglang.srt.managers.schedule_batch import Req

    server_build_started = time.perf_counter()
    raw_candidates = action_spec.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("action_scoring.candidates must be a non-empty list")
    candidates = [
        item if isinstance(item, ActionScoreCandidate) else ActionScoreCandidate(
            candidate_id=str(item["candidate_id"]),
            suffix=str(item["suffix"]),
            action_id=item.get("action_id"),
            execution_binding=dict(item.get("execution_binding") or {}),
            selection_token=item.get("selection_token"),
            selection_token_id=(
                int(item["selection_token_id"])
                if item.get("selection_token_id") is not None
                else None
            ),
            selection_score_bias=float(item.get("selection_score_bias", 0.0)),
        )
        for item in raw_candidates
    ]
    prefix_ids = tuple(int(x) for x in prefix_data.input_ids.tolist())
    prompt_text = str((state.prompt or {}).get("prompt_text") or "")
    raw_inputs = state.raw_inputs if isinstance(state.raw_inputs, dict) else {}
    audios = raw_inputs.get("audios") or raw_inputs.get("audio") or []
    images = raw_inputs.get("images") or []
    validate_action_suffix_request(
        ActionSuffixScoreRequest(
            request_id=request_id,
            model=request_id,
            prefix=prompt_text or "action scoring prefix",
            language=str(action_spec.get("language", "zh")),
            candidates=candidates,
            audios=list(audios) if isinstance(audios, list) else [str(audios)],
            images=list(images) if isinstance(images, list) else [str(images)],
            sample_rate=int(action_spec.get("sample_rate", 16000)),
            micro_batch_size=int(action_spec.get("micro_batch_size", 64)),
            scoring_mode=str(action_spec.get("scoring_mode", "suffix_ppl")),
            selection_mapping_version=action_spec.get("selection_mapping_version"),
            selection_mapping_hash=action_spec.get("selection_mapping_hash"),
            selection_calibration_version=action_spec.get("selection_calibration_version"),
            selection_calibration_hash=action_spec.get("selection_calibration_hash"),
        )
    )
    prompt_text = str((state.prompt or {}).get("prompt_text") or "")
    special_token_ids = tuple(
        int(value)
        for value in (
            getattr(tokenizer, "bos_token_id", None),
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        )
        if value is not None
    )
    terminal_token_id = _resolve_action_terminal_token_id(tokenizer)
    scoring_mode = str(action_spec.get("scoring_mode", "suffix_ppl"))
    if scoring_mode.startswith("single_token_"):
        validation_key = (
            id(tokenizer),
            str(action_spec.get("selection_mapping_hash") or ""),
        )
        with _ACTION_SELECTION_TOKEN_VALIDATION_LOCK:
            if validation_key not in _VALIDATED_ACTION_SELECTION_TOKEN_MAPS:
                special_ids = set(special_token_ids)
                for item in candidates:
                    encoded = tokenizer.encode(
                        item.selection_token, add_special_tokens=False
                    )
                    encoded = [int(value) for value in encoded]
                    if encoded != [item.selection_token_id]:
                        raise ValueError(
                            "selection-token mapping does not match the runtime tokenizer: "
                            f"candidate_id={item.candidate_id!r} expected="
                            f"{[item.selection_token_id]} actual={encoded}"
                        )
                    if item.selection_token_id in special_ids:
                        raise ValueError(
                            f"selection token is special: {item.candidate_id!r}"
                        )
                _VALIDATED_ACTION_SELECTION_TOKEN_MAPS.add(validation_key)
    suffix_tokenization_mode = action_spec.get("suffix_tokenization_mode")
    short_suffix_cache_hit = False
    enforce_without_suffix = scoring_mode == "single_token_enforce"
    if enforce_without_suffix:
        suffix_ids = [tuple() for _ in candidates]
    elif prompt_text and suffix_tokenization_mode == "short_id":
        cache_info_before = _cached_short_action_suffix_ids.cache_info()
        suffix_ids = list(
            _cached_short_action_suffix_ids(
                tokenizer,
                tuple(item.suffix for item in candidates),
                terminal_token_id,
            )
        )
        short_suffix_cache_hit = (
            _cached_short_action_suffix_ids.cache_info().hits
            > cache_info_before.hits
        )
    elif prompt_text:
        tokenizations = tokenize_suffixes(
            tokenizer,
            prompt_text,
            candidates,
            prefix_token_ids=prefix_ids,
            special_token_ids=special_token_ids,
            terminal_token_id=terminal_token_id,
            suffix_only=False,
        )
        suffix_ids = [item.suffix_token_ids for item in tokenizations]
    else:
        suffix_ids = [
            (
                *tuple(int(x) for x in tokenizer.encode(item.suffix, add_special_tokens=False)),
                terminal_token_id,
            )
            for item in candidates
        ]
    if not enforce_without_suffix and any(not item for item in suffix_ids):
        raise ValueError("all action suffixes must contain at least one token")

    raw_inputs = state.raw_inputs if isinstance(state.raw_inputs, dict) else {}
    audios = raw_inputs.get("audios") or raw_inputs.get("audio") or []
    images = raw_inputs.get("images") or []
    cache_key, cache_digest = build_multimodal_cache_identity(
        prefix_token_ids=prefix_ids,
        audios=list(audios) if isinstance(audios, list) else [str(audios)],
        images=list(images) if isinstance(images, list) else [str(images)],
        request_scope=request_id,
    )
    cache_namespace = action_spec.get("prefix_cache_namespace")
    if isinstance(cache_namespace, str) and cache_namespace.strip():
        cache_key = f"qwen3-omni-action-catalog:{cache_namespace.strip()}"
        cache_digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    if (state.prompt or {}).get("cache_owner"):
        cache_key += ":owner:" + str(state.prompt["cache_owner"])
        cache_digest = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
    cache_prefix_token_count = action_spec.get("cache_prefix_token_count")
    prompt_cache = (state.prompt or {}).get("action_scoring_cache")
    if (
        (not isinstance(cache_prefix_token_count, int) or cache_prefix_token_count <= 0)
        and isinstance(prompt_cache, dict)
    ):
        cache_prefix_token_count = prompt_cache.get("cache_prefix_token_count")
    if not isinstance(cache_prefix_token_count, int) or cache_prefix_token_count <= 0:
        cache_prefix_token_count = None
    if cache_prefix_token_count is None:
        static_prompt = action_spec.get("static_system_prompt")
        if isinstance(static_prompt, str) and static_prompt.strip():
            static_ids = tokenizer.apply_chat_template(
                [{"role": "system", "content": static_prompt}],
                add_generation_prompt=False,
                tokenize=True,
            )
            if hasattr(static_ids, "tolist"):
                static_ids = static_ids.tolist()
            if static_ids and isinstance(static_ids[0], list):
                static_ids = static_ids[0]
            static_ids = tuple(int(value) for value in (static_ids or []))
            if static_ids and tuple(prefix_ids[: len(static_ids)]) == static_ids:
                cache_prefix_token_count = len(static_ids)
    if cache_prefix_token_count is not None:
        cache_prefix_token_count = min(cache_prefix_token_count, len(prefix_ids))
    else:
        cache_prefix_token_count = len(prefix_ids)
    prefix_req = prefix_data.req
    positions = getattr(prefix_req.multimodal_inputs, "mrope_positions", None)
    scope_boundaries = _verified_scope_boundaries(prompt_cache, positions, cache_prefix_token_count)
    if scope_boundaries is not None and not getattr(prefix_req, "lora_id", None):
        from sglang_omni.scheduling.sglang_backend.scoped_cache import PrefixScopes
        public_end, session_end = scope_boundaries
        cache_key = PrefixScopes(
            family=prompt_cache["scope_family"], public_end=public_end,
            session_end=session_end, session=prompt_cache["scope_session"],
            request=prompt_cache["scope_request"],
        ).encode()
        cache_digest = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
    prefix_req.extra_key = cache_key
    prefix_positions = None
    if prefix_req.multimodal_inputs is not None:
        prefix_positions = getattr(prefix_req.multimodal_inputs, "mrope_positions", None)
    dummy_id = getattr(tokenizer, "pad_token_id", None)
    if dummy_id is None:
        dummy_id = getattr(tokenizer, "eos_token_id", None)
    dummy_id = int(dummy_id if dummy_id is not None else 0)
    prefix_req.origin_input_ids = list(prefix_ids) + [dummy_id]
    prefix_req.origin_input_ids_unpadded = prefix_req.origin_input_ids
    prefix_data.input_ids = torch.tensor(prefix_req.origin_input_ids, dtype=torch.long)
    prefix_data.attention_mask = torch.ones_like(prefix_data.input_ids)
    if prefix_positions is not None:
        prefix_req.multimodal_inputs.mrope_positions = torch.cat(
            [prefix_positions, prefix_positions[..., -1:] + 1], dim=-1
        )
    legacy_first_token_ids = {
        int(ids[0])
        for ids in suffix_ids
        if ids
    }
    selection_token_ids = {
        item.candidate_id: int(item.selection_token_id)
        for item in candidates
        if item.selection_token_id is not None
    }
    first_token_ids = sorted(
        (
            legacy_first_token_ids | set(selection_token_ids.values())
            if scoring_mode == "single_token_shadow"
            else set(selection_token_ids.values())
            if scoring_mode == "single_token_enforce"
            else legacy_first_token_ids
        )
    )
    # SGLang stores token-id probes under Req.logprob. Keeping this on the
    # request logprob object lets ForwardBatch.init_new carry the probes into
    # the prefill-only logits path.
    prefix_req.logprob.token_ids_logprob = first_token_ids
    prefix_req.return_logprob = True
    # Bound the parent radix-cache match at the reusable prefix boundary.
    prefix_req.logprob_start_len = cache_prefix_token_count
    prefix_data.action_scoring_role = "prefix"
    prefix_data.action_scoring_parent = prefix_data
    prefix_data.action_scoring_candidate_id = None
    prefix_budget = action_spec.get("max_prefix_tokens")
    if prefix_budget is not None and len(prefix_ids) > int(prefix_budget):
        raise ValueError("session_child_prewarm_budget_exceeded")
    prefix_data.action_scoring_plan = {
        "stage": action_spec.get("stage"),
        "turn_origin": action_spec.get("turn_origin", "user"),
        "admission_priority": action_spec.get("admission_priority", 1),
        "session_id": action_spec.get("session_id"),
        "session_instance_id": action_spec.get("session_instance_id"),
        "logical_request_id": action_spec.get("logical_request_id"),
        "candidate_ids": [item.candidate_id for item in candidates],
        "suffix_candidate_ids": [
            item.candidate_id
            for item in candidates
        ],
        "scoring_mode": scoring_mode,
        "selection_mapping_version": action_spec.get("selection_mapping_version"),
        "selection_mapping_hash": action_spec.get("selection_mapping_hash"),
        "selection_token_ids": selection_token_ids,
        "selection_score_bias": {
            item.candidate_id: float(item.selection_score_bias)
            for item in candidates
        },
        "selection_calibration_version": action_spec.get("selection_calibration_version"),
        "selection_calibration_hash": action_spec.get("selection_calibration_hash"),
        "candidate_suffix_ids": {
            item.candidate_id: tuple(ids)
            for item, ids in zip(candidates, suffix_ids, strict=True)
        },
        "candidate_short_suffix_cache_hit": short_suffix_cache_hit,
        "terminal_token_id": terminal_token_id,
        "suffix_total_tokens": sum(
            len(ids)
            for ids in suffix_ids
        ),
        "suffix_unique_trie_edges": len({
            tuple(ids[:end])
            for ids in suffix_ids
            for end in range(1, len(ids) + 1)
        }),
        "suffix_unique_first_tokens": len(first_token_ids),
        # Candidate Req objects are not built in the request-builder critical
        # path. The scheduler may materialize them on a background worker while
        # the shared prefix runs, then releases the complete physical batch.
        "candidate_data": [],
        "candidate_tokenizer": (
            tokenizer if not enforce_without_suffix else None
        ),
        "candidate_vocab_size": vocab_size,
        "candidate_prefix_positions": prefix_positions,
        # Immutable snapshots used by the background candidate materializer.
        # Do not read the live prefix Req while it is executing on the GPU.
        "candidate_prefix_ids": tuple(prefix_ids),
        # Req needs a private mutable array, but cloning an array is a C-level
        # memcpy. Rebuilding it from the Python tuple for every candidate walks
        # the entire prefix under the GIL.
        "candidate_prefix_array": (
            array("q", prefix_ids)
            if not enforce_without_suffix else None
        ),
        "candidate_omni_model_inputs": (
            dict(prefix_req.omni_model_inputs)
            if (
                not enforce_without_suffix
                and prefix_req.omni_model_inputs is not None
            )
            else None
        ),
        "candidate_model_inputs": (
            dict(prefix_data.model_inputs)
            if not enforce_without_suffix else None
        ),
        "candidate_sampling_params": (
            copy.copy(prefix_req.sampling_params)
            if not enforce_without_suffix else None
        ),
        "candidate_mrope_position_delta": (
            getattr(prefix_req.multimodal_inputs, "mrope_position_delta", None)
            if prefix_req.multimodal_inputs is not None
            else None
        ),
        "prefix_token_count": len(prefix_ids),
        "cache_prefix_token_count": cache_prefix_token_count,
        "public_prefix_token_count": (prompt_cache.get("public_prefix_token_count", 0) if isinstance(prompt_cache, dict) else 0),
        "scoped_cache": cache_key.startswith("omni-scopes-v1:"),
        "cache_key": cache_key,
        "cache_digest": cache_digest,
        "micro_batch_size": int(action_spec.get("micro_batch_size", 64)),
        "prefix_cached": False,
        "prefix_physical_prefill_chunk_count": 0,
        # Populated by the scheduler when the parent prefix first enters an
        # executable batch.  Keep these distinct from candidate cache metrics:
        # candidates are created only after this parent prefix completes.
        "parent_radix_cached_token_count": None,
        "prefix_chunk_timings": [],
        "started_at": float(action_spec.get("client_started_at", time.perf_counter())),
        "client_request_build_ms": float(action_spec.get("client_build_ms", 0.0)),
        "candidate_snapshot_ms": float(
            action_spec.get("candidate_snapshot_ms", 0.0)
        ),
        "server_build_started_at": server_build_started,
        "server_request_build_ms": 0.0,
        "scheduler_queue_entered_at": None,
        "scheduler_wait_ms": 0.0,
        "prefix_scheduler_started_at": None,
        "prefix_prefill_ms": 0.0,
        "suffix_batch_queue_wait_ms": [],
        "candidate_materialize_ms": 0.0,
        "candidate_prefix_copy_ms": 0.0,
        "candidate_tensorize_ms": 0.0,
        "candidate_req_init_ms": 0.0,
        "candidate_metadata_copy_ms": 0.0,
        "candidate_mrope_ms": 0.0,
        "candidate_data_init_ms": 0.0,
        "candidate_materialize_wait_ms": 0.0,
        "candidate_enqueue_ms": 0.0,
        "suffix_batch_scheduler_started_at": None,
        "candidate_prefix_recompute_tokens": {},
    }

    prefix_data.return_logprob = True
    prefix_data.action_scoring_plan["server_request_build_ms"] = (
        time.perf_counter() - server_build_started
    ) * 1000.0
    prefix_data.action_scoring_plan["server_build_finished_at"] = time.perf_counter()
    return prefix_data


def build_action_scoring_candidate_data(
    prefix_data: SGLangARRequestData,
    candidate_id: str,
) -> SGLangARRequestData:
    """Materialize one candidate Req from an already-built shared prefix.

    The prefix request is intentionally admitted before this function is
    called. This keeps large flat candidate catalogs from blocking the shared
    prefix request on CPU-side construction.
    """
    from sglang.srt.managers.schedule_batch import MultimodalInputs, Req

    plan = prefix_data.action_scoring_plan
    if not isinstance(plan, dict):
        raise RuntimeError("action scoring prefix has no execution plan")
    suffix_map = plan.get("candidate_suffix_ids")
    if not isinstance(suffix_map, dict) or candidate_id not in suffix_map:
        raise KeyError(f"unknown action scoring candidate: {candidate_id}")
    suffix = tuple(int(value) for value in suffix_map[candidate_id])
    prefix_req = prefix_data.req
    prefix_ids = plan.get("candidate_prefix_ids")
    if not isinstance(prefix_ids, tuple):
        prefix_token_count = int(plan["prefix_token_count"])
        origin_ids = prefix_req.origin_input_ids
        if len(origin_ids) < prefix_token_count:
            raise RuntimeError(
                "action scoring prefix request is shorter than its token count"
            )
        prefix_ids = tuple(
            int(value) for value in origin_ids[:prefix_token_count]
        )
    phase_started = time.perf_counter()
    prefix_array = plan.get("candidate_prefix_array")
    if isinstance(prefix_array, array) and prefix_array.typecode == "q":
        full_id_array = prefix_array[:]
    else:
        full_id_array = array("q", prefix_ids)
    full_id_array.extend(suffix)
    plan["candidate_prefix_copy_ms"] += (
        time.perf_counter() - phase_started
    ) * 1000.0

    # Candidate scheduling consumes Req.origin_input_ids. The parallel
    # SGLangARRequestData.input_ids tensor was never read, yet materializing it
    # copied the complete prefix 169 more times.
    plan["candidate_tensorize_ms"] += 0.0

    sampling_params = plan.get("candidate_sampling_params")
    if sampling_params is None:
        sampling_params = copy.copy(prefix_req.sampling_params)
    phase_started = time.perf_counter()
    candidate_req = Req(
        rid=f"{prefix_req.rid}::candidate::{candidate_id}",
        origin_input_text="",
        origin_input_ids=full_id_array,
        sampling_params=sampling_params,
        return_logprob=True,
        vocab_size=int(plan["candidate_vocab_size"]),
    )
    plan["candidate_req_init_ms"] += (
        time.perf_counter() - phase_started
    ) * 1000.0

    phase_started = time.perf_counter()
    candidate_req.tokenizer = plan["candidate_tokenizer"]
    candidate_req.extra_key = plan["cache_key"]
    candidate_req.return_logprob = True
    candidate_req.logprob_start_len = len(prefix_ids)
    # The runner clears the per-Req reference after use but does not mutate the
    # immutable snapshot itself. Sharing it avoids 169 shallow dictionary
    # copies while retaining the safety fallback if radix cache recomputation
    # ever includes multimodal prefix tokens.
    candidate_req.omni_model_inputs = plan.get("candidate_omni_model_inputs")
    candidate_req._omni_consumed = None
    candidate_req._action_scoring_role = "candidate"
    plan["candidate_metadata_copy_ms"] += (
        time.perf_counter() - phase_started
    ) * 1000.0

    phase_started = time.perf_counter()
    prefix_positions = plan.get("candidate_prefix_positions")
    if prefix_positions is not None:
        candidate_req.multimodal_inputs = MultimodalInputs(mm_items=[])
        mrope_cache = plan.setdefault("candidate_mrope_positions_by_suffix_len", {})
        suffix_len = len(suffix)
        extended_positions = mrope_cache.get(suffix_len)
        if extended_positions is None:
            extended_positions = _extend_action_mrope_positions(
                prefix_positions, suffix_len
            )
            mrope_cache[suffix_len] = extended_positions
        candidate_req.multimodal_inputs.mrope_positions = extended_positions
        candidate_req.multimodal_inputs.mrope_position_delta = plan.get(
            "candidate_mrope_position_delta"
        )
    else:
        candidate_req.multimodal_inputs = None
    plan["candidate_mrope_ms"] += (
        time.perf_counter() - phase_started
    ) * 1000.0

    phase_started = time.perf_counter()
    candidate_data = SGLangARRequestData(
        input_ids=None,
        model_inputs=plan.get("candidate_model_inputs", prefix_data.model_inputs),
        max_new_tokens=0,
        temperature=0.0,
        output_ids=candidate_req.output_ids,
        req=candidate_req,
        stage_payload=prefix_data.stage_payload,
        action_scoring_role="candidate",
        action_scoring_parent=prefix_data,
        action_scoring_candidate_id=candidate_id,
    )
    candidate_data.return_logprob = True
    # Preserve scheduling identity without sharing the mutable prefix lifecycle
    # plan (candidate completion is accounted for through the parent).
    candidate_data.action_scoring_plan = {
        key: plan[key]
        for key in (
            "stage", "turn_origin", "admission_priority", "session_id",
            "session_instance_id", "logical_request_id",
        )
        if key in plan
    }
    plan["candidate_data_init_ms"] += (
        time.perf_counter() - phase_started
    ) * 1000.0
    return candidate_data


def build_sglang_talker_request(
    thinker_hidden_states: torch.Tensor,
    *,
    tokenizer: Any,
    codec_vocab_size: int,
    max_new_tokens: int = 2048,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 1.0,
    repetition_penalty: float = 1.05,
    request_id: str | None = None,
    codec_bos_id: int = 2149,
    codec_eos_id: int | None = None,
    suppress_tokens: list[int] | None = None,
    thinker_layer_hidden: torch.Tensor | None = None,
    thinker_token_ids: list[int] | torch.Tensor | None = None,
    audio_token_id: int | None = None,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    talker_input_embeds: torch.Tensor | None = None,
    talker_input_ids: torch.Tensor | list[int] | None = None,
    input_embeds_are_projected: bool = False,
    pending_text_queue: (
        PendingTextTensorQueue | Iterable[torch.Tensor] | torch.Tensor | None
    ) = None,
    tts_pad_embed: torch.Tensor | None = None,
    thinker_chunks_done: bool = True,
    thinker_config: Any = None,
    talker_model_inputs: dict[str, Any] | None = None,
    seed: int | None = None,
) -> "SGLangARRequestData":
    """Build SGLang AR request for the Talker from thinker hidden states.

    Uses dummy input_ids of matching length for position tracking, while the
    request data keeps a device-backed FIFO of future text rows for decode.

    Stores the original tensor on SGLangARRequestData.prefill_input_embeds
    when input_embeds_are_projected, so the model runner can skip the
    list→tensor reconversion during prefill.

    Args:
        thinker_hidden_states: Embed layer hidden states [seq_len, hidden_size].
        thinker_layer_hidden: Optional layer-N hidden states for dual-layer mode.
        thinker_token_ids: Optional thinker output token ids aligned with hidden states.
    """
    from sglang.srt.managers.schedule_batch import MultimodalInputs, Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    # SGLangARRequestData already imported at module level

    if talker_input_embeds is not None:
        prefill_embeds_tensor = talker_input_embeds
        input_ids_tensor = torch.as_tensor(talker_input_ids, dtype=torch.long)
        input_ids_list = input_ids_tensor.tolist()
        seq_len = len(input_ids_list)
    else:
        # thinker_hidden_states: [seq_len, thinker_hidden_size]
        seq_len = thinker_hidden_states.shape[0]

        # Dummy input_ids — codec BOS token repeated for each position
        input_ids_list = [codec_bos_id] * seq_len
        input_ids_tensor = torch.tensor(input_ids_list, dtype=torch.long)

        prefill_embeds_tensor = thinker_hidden_states

    sampling_params = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        stop_token_ids=[int(codec_eos_id)] if codec_eos_id is not None else None,
        logit_bias=None,
        sampling_seed=seed,
    )
    sampling_params.normalize(tokenizer)
    sampling_params.verify(codec_vocab_size)

    rid = request_id or "talker-req-0"
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=input_ids_list,
        sampling_params=sampling_params,
        # Convert hidden states to list-of-lists for Req.input_embeds
        input_embeds=(
            None if input_embeds_are_projected else prefill_embeds_tensor.cpu().tolist()
        ),
        eos_token_ids={int(codec_eos_id)} if codec_eos_id is not None else None,
        vocab_size=codec_vocab_size,
    )
    req.tokenizer = tokenizer
    req._input_embeds_are_projected = bool(input_embeds_are_projected)
    req.omni_model_inputs = dict(talker_model_inputs or {})
    req._omni_consumed = None
    req._codec_suppress_tokens = (
        tuple(int(token_id) for token_id in suppress_tokens)
        if suppress_tokens
        else None
    )
    if thinker_config is not None and talker_model_inputs:
        mrope_positions, mrope_position_delta = _compute_mrope_positions(
            input_ids_tensor.to(dtype=torch.long),
            talker_model_inputs or {},
            thinker_config,
        )
        mm_inputs = MultimodalInputs(mm_items=[])
        mm_inputs.mrope_positions = mrope_positions
        mm_inputs.mrope_position_delta = mrope_position_delta
        req.multimodal_inputs = mm_inputs

    multimodal_mask: torch.Tensor | None = None
    if thinker_token_ids is not None:
        token_ids = torch.as_tensor(thinker_token_ids, dtype=torch.long)
        if token_ids.numel() == seq_len:
            mask = torch.zeros(seq_len, dtype=torch.bool)
            for token_id in (audio_token_id, image_token_id, video_token_id):
                if token_id is not None:
                    mask |= token_ids == int(token_id)
            multimodal_mask = mask

    if thinker_layer_hidden is not None:
        req.omni_model_inputs["talker_layer_hidden_states"] = thinker_layer_hidden
        req.omni_model_inputs["talker_multimodal_mask"] = multimodal_mask
    elif req.omni_model_inputs:
        req.omni_model_inputs["talker_layer_hidden_states"] = None
        req.omni_model_inputs["talker_multimodal_mask"] = None
    else:
        req.omni_model_inputs = None

    data = SGLangARRequestData(
        input_ids=input_ids_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        output_ids=req.output_ids,
        req=req,
        prefill_input_embeds=(
            prefill_embeds_tensor if input_embeds_are_projected else None
        ),
    )
    data.suppress_tokens = list(req._codec_suppress_tokens or [])
    data.talker_model_inputs = dict(talker_model_inputs or {})
    if thinker_layer_hidden is not None:
        data.extra_model_outputs["thinker_layer_hidden"] = thinker_layer_hidden
    if multimodal_mask is not None:
        data.extra_model_outputs["talker_multimodal_mask"] = multimodal_mask
    data.input_embeds_are_projected = bool(input_embeds_are_projected)
    data.thinker_chunks_done = bool(thinker_chunks_done)
    data.pending_text_queue = coerce_pending_text_queue(pending_text_queue)
    data.tts_pad_embed = tts_pad_embed
    return data


def apply_thinker_result(
    state: Qwen3OmniPipelineState,
    *,
    stage_name: str,
    result: Any,
) -> ThinkerOutput:
    output_ids = list(result.output_ids)
    thinker_out: ThinkerOutput = {
        "output_ids": output_ids,
        "step": len(output_ids),
        "is_final": True,
        "extra_model_outputs": dict(result.extra_model_outputs),
    }

    finish_reason = getattr(result, "finish_reason", None)
    if finish_reason is not None:
        thinker_out["finish_reason"] = finish_reason

    req = getattr(result, "req", None)
    if finish_reason == "stop" and len(output_ids) == 1 and req is not None:
        eos_id = getattr(getattr(req, "tokenizer", None), "eos_token_id", None)
        cached = getattr(req, "cached_tokens", 0)
        # A complete replay normally leaves just the last prompt token to prefill.
        if output_ids[0] == eos_id:
            thinker_out["first_token_eos"] = True
            if 0 < cached < len(req.origin_input_ids) - 1:
                thinker_out["partial_kv_eos"] = True

    weight_version = getattr(result, "weight_version", None)
    if weight_version is not None:
        thinker_out["weight_version"] = weight_version

    output_token_logprobs = getattr(result, "output_token_logprobs", None)
    if output_token_logprobs is not None:
        thinker_out["output_token_logprobs"] = output_token_logprobs

    output_top_logprobs = getattr(result, "output_top_logprobs", None)
    if output_top_logprobs is not None:
        thinker_out["output_top_logprobs"] = output_top_logprobs

    state.thinker_out = thinker_out
    state.engine_outputs[stage_name] = thinker_out
    return thinker_out


def make_thinker_stream_output_builder():
    def _normalize_chunk_hidden(hidden: torch.Tensor | None) -> torch.Tensor | None:
        if hidden is None:
            return None
        if hidden.ndim == 1:
            return hidden
        if hidden.ndim == 2:
            return hidden[0]
        return None

    def _split_dual_layer_hidden(
        hidden: dict[str | int, torch.Tensor] | torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if isinstance(hidden, torch.Tensor):
            return _normalize_chunk_hidden(hidden), None

        embed = hidden.get("embed")
        if embed is None and 0 in hidden:
            embed = hidden[0]
        if embed is None and "0" in hidden:
            embed = hidden["0"]

        layer_hidden = None
        for key, value in hidden.items():
            if key in ("embed", 0, "0"):
                continue
            if isinstance(value, torch.Tensor):
                layer_hidden = value
                break
        return _normalize_chunk_hidden(embed), _normalize_chunk_hidden(layer_hidden)

    def _build_stream_output(
        request_id: str, req_data: Any, req_output: Any
    ) -> list[OutgoingMessage]:
        req = getattr(req_data, "req", None)
        if req is not None and req.inflight_middle_chunks > 0:
            # While chunked prefill is still consuming prompt tokens, suppress
            # hidden-state streaming to the talker.
            # Emitting chunks this early lets prompt-side states masquerade as the
            # first assistant token and can leak the user/ref-text prompt into TTS.
            return []
        if req_output.data is None:
            return []

        token_id = int(req_output.data)
        messages: list[OutgoingMessage] = []

        # Skip per-token decode emit when not streaming; talker_ar below stays
        # unconditional since talker generates audio either way.
        stage_payload = req_data.stage_payload
        is_streaming = bool(
            stage_payload is not None
            and (stage_payload.request.params or {}).get("stream", False)
        )
        if is_streaming:
            # Wrap int; stream transport only accepts tensors.
            messages.append(
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data=torch.tensor([token_id], dtype=torch.long),
                    target="decode",
                    metadata={"token_id": token_id},
                )
            )

        if not should_generate_audio_output(stage_payload):
            return messages

        # Speech mode: also stream hidden states to the talker for codec gen.
        extra = req_output.extra
        if isinstance(extra, dict) and "hidden_states" in extra:
            embed, layer_hidden = _split_dual_layer_hidden(extra["hidden_states"])
            if embed is not None:
                metadata = {"token_id": token_id}
                if layer_hidden is not None:
                    metadata["layer_hidden"] = layer_hidden
                messages.append(
                    OutgoingMessage(
                        request_id=request_id,
                        type="stream",
                        data=embed,
                        target="talker_ar",
                        metadata=metadata,
                    )
                )
            elif layer_hidden is not None:
                messages.append(
                    OutgoingMessage(
                        request_id=request_id,
                        type="stream",
                        data=layer_hidden,
                        target="talker_ar",
                        metadata={"token_id": token_id},
                    )
                )

        return messages

    return _build_stream_output


def make_thinker_scheduler_adapters(
    *,
    tokenizer: Any,
    vocab_size: int,
    thinker_config: Any = None,
    stage_name: str = "thinker",
):
    """Build model-specific StagePayload <-> scheduler adapters for thinker."""
    from .request_grammar import RequestGrammarCompiler

    grammar_compiler = RequestGrammarCompiler(tokenizer, vocab_size)

    def request_builder(payload: StagePayload) -> SGLangARRequestData:
        state = Qwen3OmniPipelineState.from_dict(payload.data)
        params = payload.request.params or {}
        req_data = build_sglang_thinker_request(
            state,
            params=params,
            tokenizer=tokenizer,
            vocab_size=vocab_size,
            request_id=payload.request_id,
            thinker_config=thinker_config,
        )
        # Override both owner and scoped radix keys after normal request construction.
        meta = payload.request.metadata or {}
        if meta.get("_reply_cold_retry") is True and meta.get("runtime_workload_class") == "committed_reply":
            req_data.req.extra_key = "qwen3-omni-cold-retry:" + uuid.uuid4().hex
        grammar_compiler.attach(req_data.req)
        req_data.stage_payload = payload
        req_data.latency_priority_plan = realtime_latency_priority_plan(payload)
        return req_data

    def result_adapter(data: SGLangARRequestData) -> StagePayload:
        payload = data.stage_payload
        if is_action_scoring_request(payload):
            result = data.extra_model_outputs.get("action_scoring_result")
            if not isinstance(result, dict):
                raise RuntimeError("action scoring result is missing")
            return StagePayload(
                request_id=payload.request_id,
                request=payload.request,
                data=result,
            )
        state = Qwen3OmniPipelineState.from_dict(payload.data)
        apply_thinker_result(state, stage_name=stage_name, result=data)
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=state.to_dict(),
        )

    return request_builder, result_adapter


def make_talker_scheduler_adapters(
    *,
    tokenizer: Any,
    codec_vocab_size: int,
    model: Any,
    model_path: str,
    thinker_config: Any,
    required_aux_hidden_key: int,
    codec_bos_id: int = 2149,
    codec_eos_id: int | None = None,
    codec_nothink_id: int = 2155,
    codec_think_bos_id: int = 2156,
    codec_think_eos_id: int = 2157,
    codec_pad_id: int = 2148,
    audio_token_id: int | None = None,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    tts_bos_token_id: int = 151672,
    tts_eos_token_id: int = 151673,
    tts_pad_token_id: int = 151671,
    im_start_token_id: int = 151644,
    im_end_token_id: int = 151645,
    system_token_id: int = 8948,
    user_token_id: int = 872,
    assistant_token_id: int = 77091,
    speaker_map: dict[str, int] | None = None,
):
    """Build model-specific StagePayload <-> scheduler adapters for talker."""
    prefill_builder = TalkerPrefillBuilder(
        model=model,
        model_path=model_path,
        audio_token_id=audio_token_id,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        tts_bos_token_id=tts_bos_token_id,
        tts_eos_token_id=tts_eos_token_id,
        tts_pad_token_id=tts_pad_token_id,
        im_start_token_id=im_start_token_id,
        im_end_token_id=im_end_token_id,
        system_token_id=system_token_id,
        user_token_id=user_token_id,
        assistant_token_id=assistant_token_id,
        codec_bos_id=codec_bos_id,
        codec_nothink_id=codec_nothink_id,
        codec_think_bos_id=codec_think_bos_id,
        codec_think_eos_id=codec_think_eos_id,
        codec_pad_id=codec_pad_id,
        speaker_map=speaker_map,
    )

    def _resolve_talker_sampling_config(params: dict[str, Any]) -> dict[str, Any]:
        codec_eos_id = int(getattr(model.config, "codec_eos_token_id", -1))
        suppress_tokens = [
            token_id
            for token_id in range(max(codec_vocab_size - 1024, 0), codec_vocab_size)
            if token_id != codec_eos_id
        ]
        return {
            "max_new_tokens": int(params.get("talker_max_new_tokens", 4096)),
            "temperature": float(params.get("talker_temperature", 0.9)),
            "top_k": int(params.get("talker_top_k", 50)),
            "top_p": float(params.get("talker_top_p", 1.0)),
            "repetition_penalty": float(params.get("talker_repetition_penalty", 1.05)),
            "codec_eos_id": codec_eos_id if codec_eos_id >= 0 else None,
            "suppress_tokens": suppress_tokens,
            "seed": _resolve_seed(params),
        }

    def request_builder(payload: StagePayload) -> SGLangARRequestData:
        return _build_talker_request_data(
            payload,
            prefill_builder=prefill_builder,
            tokenizer=tokenizer,
            codec_vocab_size=codec_vocab_size,
            codec_bos_id=codec_bos_id,
            audio_token_id=audio_token_id,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            thinker_config=thinker_config,
            resolve_sampling_config=_resolve_talker_sampling_config,
        )

    def result_adapter(data: SGLangARRequestData) -> StagePayload:
        payload = data.stage_payload
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data=payload.data,
        )

    return (
        request_builder,
        result_adapter,
        prefill_builder.append_text_chunk,
        prefill_builder.mark_thinker_done,
    )


def _build_talker_request_data(
    payload: StagePayload,
    *,
    prefill_builder: TalkerPrefillBuilder,
    tokenizer: Any,
    codec_vocab_size: int,
    codec_bos_id: int,
    audio_token_id: int | None,
    image_token_id: int | None,
    video_token_id: int | None,
    thinker_config: Any,
    resolve_sampling_config: Callable[[dict[str, Any]], dict[str, Any]],
) -> SGLangARRequestData:
    params = payload.request.params
    sampling_cfg = resolve_sampling_config(params)
    if sampling_cfg.get("seed") is None:
        sampling_cfg["seed"] = (
            xxhash.xxh64_intdigest(str(payload.request_id).encode("utf-8"))
            & MAX_INT32_POSITIVE
        )
    thinker_chunks = list(payload.prefetched_chunks)
    thinker_done = bool(payload.prefetched_stream_done)

    if not thinker_chunks:
        raise RuntimeError(
            "talker request_builder requires prefetched thinker chunks; "
            "check the partial-start readiness policy or upstream wiring"
        )

    prompt_prefill = prefill_builder.build_prompt_prefill(
        payload,
        thinker_chunks,
        thinker_done=thinker_done,
    )
    pending_text_queue = prompt_prefill["pending_text_queue"]
    pending_text_rows = len(pending_text_queue) if pending_text_queue is not None else 0
    logger.debug(
        "talker_request_build request_id=%s thinker_chunks=%d "
        "talker_input_rows=%d future_text_rows=%d thinker_done=%s",
        payload.request_id,
        len(thinker_chunks),
        int(prompt_prefill["input_embeds"].shape[0]),
        pending_text_rows,
        thinker_done,
    )
    req_data = build_sglang_talker_request(
        thinker_hidden_states=torch.empty(0),
        tokenizer=tokenizer,
        codec_vocab_size=codec_vocab_size,
        max_new_tokens=sampling_cfg["max_new_tokens"],
        temperature=sampling_cfg["temperature"],
        top_k=sampling_cfg["top_k"],
        top_p=sampling_cfg["top_p"],
        repetition_penalty=sampling_cfg["repetition_penalty"],
        request_id=payload.request_id,
        codec_bos_id=codec_bos_id,
        codec_eos_id=sampling_cfg["codec_eos_id"],
        suppress_tokens=sampling_cfg["suppress_tokens"],
        audio_token_id=audio_token_id,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        talker_input_embeds=prompt_prefill["input_embeds"],
        talker_input_ids=prompt_prefill["input_ids"],
        input_embeds_are_projected=True,
        pending_text_queue=pending_text_queue,
        tts_pad_embed=prompt_prefill["tts_pad_embed"],
        thinker_chunks_done=thinker_done,
        thinker_config=thinker_config,
        talker_model_inputs=prompt_prefill["prompt_model_inputs"],
        seed=sampling_cfg.get("seed"),
    )
    req_data.tts_eos_embed = prompt_prefill["tts_eos_embed"]
    req_data.stage_payload = payload
    return req_data
