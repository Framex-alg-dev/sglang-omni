# SPDX-License-Identifier: Apache-2.0
"""Model-specific preprocessor for Qwen3-Omni."""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
import xxhash
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
    Qwen3OmniMoeProcessor,
)

from sglang_omni.models.qwen3_omni.action_timing import record_action_stage_timing
from sglang_omni.models.qwen3_omni.components.cached_audio_features import (
    CachedAudioFeatureExtractor,
)
from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.models.qwen3_omni.request_builders import build_lightweight_mm_inputs
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.preprocessing import (
    build_audio_mm_inputs,
    build_image_mm_inputs,
    build_video_mm_inputs,
    compute_audio_cache_key,
    compute_audio_prefix_and_item_cache_keys,
    compute_image_cache_key,
    compute_video_cache_key,
    ensure_audio_list_async,
    ensure_chat_template,
    ensure_image_list_async,
    ensure_video_list_async,
)
from sglang_omni.preprocessing.resource_connector import MultiModalResourceConnector
from sglang_omni.preprocessing.video import TimelineFrameCache
from sglang_omni.profiler.event_recorder import emit as _emit_event
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.stage_cache import StageOutputCache
from sglang_omni.utils.async_jsonl import enqueue_jsonl
from sglang_omni.utils.prepared_media_cache import PreparedMediaCache
from sglang_omni.utils.structured_logs import emit_structured_log

logger = logging.getLogger(__name__)

_TRAIN_INPUT_TENSOR_NAMES = frozenset(
    {
        **build_image_mm_inputs({}),
        **build_audio_mm_inputs({}),
        **build_video_mm_inputs({}),
    }
)


def _resolve_local_model_dir(model_path: str) -> str:
    """Resolve a local model directory without eagerly hydrating full snapshots."""
    path = Path(model_path)
    if path.exists():
        return str(path)
    try:
        return str(resolve_model_path(model_path, local_files_only=True))
    except (FileNotFoundError, OSError) as exc:
        logger.warning(
            "Local-only model resolution failed for %s; falling back to hub id",
            model_path,
            exc_info=exc,
        )
        return model_path


def _combine_cache_keys(*keys: str | None) -> str | None:
    parts = [key for key in keys if key]
    if not parts:
        return None
    return "|".join(parts)


# Special-token attributes the HF Qwen3OmniMoeProcessor reads off the tokenizer.
_QWEN3_OMNI_SPECIAL_TOKEN_KEYS = (
    "image_token",
    "audio_token",
    "video_token",
    "vision_bos_token",
    "vision_eos_token",
    "audio_bos_token",
    "audio_eos_token",
)


def _extra_special_tokens_compat(model_dir: str) -> dict[str, str]:
    """Rebuild ``extra_special_tokens`` for tokenizer_config exported by transformers 5.x.

    transformers 5.x writes the multimodal special tokens (``image_token`` etc.)
    as top-level keys in ``tokenizer_config.json`` instead of under the
    ``extra_special_tokens`` dict that transformers 4.x expects.
    """
    config_path = Path(model_dir) / "tokenizer_config.json"
    if not config_path.is_file():
        return {}
    try:
        config = json.loads(config_path.read_text())
    except (OSError, ValueError):
        return {}
    if "extra_special_tokens" in config:
        return {}
    return {
        key: config[key]
        for key in _QWEN3_OMNI_SPECIAL_TOKEN_KEYS
        if isinstance(config.get(key), str)
    }


def _summarize_prompt_media(values: Any) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    if not isinstance(values, list):
        return summary
    for index, value in enumerate(values):
        if not isinstance(value, str):
            summary.append(
                {"index": index, "type": type(value).__name__, "repr": repr(value)}
            )
            continue
        digest = xxhash.xxh3_64_hexdigest(value.encode("utf-8"))
        if value.startswith("data:") and "," in value:
            header, encoded = value.split(",", 1)
            summary.append(
                {
                    "index": index,
                    "type": "data_uri",
                    "header": header,
                    "encoded_chars": len(encoded),
                    "xxhash": digest,
                }
            )
        else:
            summary.append(
                {
                    "index": index,
                    "type": "reference",
                    "value": value,
                    "chars": len(value),
                    "xxhash": digest,
                }
            )
    return summary


def _write_prompt_debug_record(
    record: dict[str, Any], *, legacy_action_sink: bool = False
) -> None:
    """Queue one rendered prompt without writing raw media payloads."""
    event = str(record.get("event") or "prompt_rendered")
    emit_structured_log(
        "diagnostic",
        event,
        component="preprocessing",
        **{key: value for key, value in record.items() if key != "event"},
    )
    path = os.environ.get("SGLANG_OMNI_ACTION_DEBUG_LOG_FILE")
    if legacy_action_sink and path:
        enqueue_jsonl(path, record)


def _write_action_prompt_debug_record(record: dict[str, Any]) -> None:
    """Keep the explicit legacy action-log compatibility sink."""
    _write_prompt_debug_record(record, legacy_action_sink=True)


def _contextualize_cache_key(base_key: str | None, **context: Any) -> str | None:
    if base_key is None:
        return None
    parts = [base_key]
    for key in sorted(context):
        value = context[key]
        if value is not None:
            parts.append(f"{key}={value}")
    return "|".join(parts)


DEFAULT_THINKER_MAX_NEW_TOKENS = 2048
QWEN3_OMNI_CHAT_TEMPLATE_FALLBACK_MODEL = os.environ.get(
    "SGLANG_OMNI_QWEN3_CHAT_TEMPLATE_MODEL",
    "Qwen/Qwen3-Omni-30B-A3B-Instruct",
)


def validate_prompt_seq_len(
    input_ids: torch.Tensor,
    *,
    max_seq_len: int | None,
    max_new_tokens: int = DEFAULT_THINKER_MAX_NEW_TOKENS,
    request_id: str | None = None,
) -> None:
    if max_seq_len is None:
        return
    prompt_len = int(input_ids.numel())
    if prompt_len >= max_seq_len:
        logger.info(
            f"rejecting request {request_id}: prompt {prompt_len} tokens "
            f">= max_seq_len {max_seq_len}"
        )
        raise ValueError(
            f"The input ({prompt_len} tokens) is longer than the model's "
            f"context length ({max_seq_len} tokens)."
        )
    total_tokens = prompt_len + int(max_new_tokens)
    if total_tokens >= max_seq_len:
        logger.info(
            f"rejecting request {request_id}: prompt {prompt_len} + "
            f"max_new_tokens {int(max_new_tokens)} = {total_tokens} tokens "
            f">= max_seq_len {max_seq_len}"
        )
        raise ValueError(
            f"Requested token count exceeds the model's maximum context length "
            f"of {max_seq_len} tokens. You requested a total of {total_tokens} "
            f"tokens: {prompt_len} tokens from the input messages and "
            f"{int(max_new_tokens)} tokens for the completion. Please reduce "
            f"the number of tokens in the input messages or the completion to "
            f"fit within the limit."
        )


def _is_pretokenized_prompt(inputs: Any) -> bool:
    """True when a rollout request carries pre-tokenized prompt ids.

    Miles RL rollout sends the exact prompt token ids it trains on, so those
    ids must bypass the chat template + HF processor to keep rollout and
    training tokens identical. A list of message dicts goes the normal path.
    """
    return (
        isinstance(inputs, list)
        and bool(inputs)
        and all(isinstance(token, int) for token in inputs)
    )


class _CachedImageProcessor:
    """Supply one request's pixels while HF still expands and tokenizes its prompt."""

    def __init__(self, processor: Any, inputs: dict[str, torch.Tensor]):
        self._processor = processor
        self._inputs = inputs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._processor, name)

    def __call__(self, images: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        # A downstream in-place edit must never reach another request.
        return {key: value.clone() for key, value in self._inputs.items()}


class Qwen3OmniPreprocessor:
    """CPU-side preprocessing and tokenization using the HF processor."""

    def __init__(
        self,
        model_path: str,
        max_seq_len: int | None = None,
        *,
        video_fps: float | None = None,
        video_max_frames: int | None = None,
        video_min_pixels: int | None = None,
        video_max_pixels: int | None = None,
        video_total_pixels: int | None = None,
    ):
        self.model_path = model_path
        self.max_seq_len = max_seq_len
        self.default_video_fps = float(video_fps) if video_fps is not None else None
        self.default_video_max_frames = (
            int(video_max_frames) if video_max_frames is not None else None
        )
        self.default_video_min_pixels = (
            int(video_min_pixels) if video_min_pixels is not None else None
        )
        self.default_video_max_pixels = (
            int(video_max_pixels) if video_max_pixels is not None else None
        )
        self.default_video_total_pixels = (
            int(video_total_pixels) if video_total_pixels is not None else None
        )
        self.model_dir = _resolve_local_model_dir(model_path)
        # Only override ``extra_special_tokens`` when the checkpoint omits them
        # (transformers 5.x layout). Passing an empty dict would clobber the
        # tokens a transformers 4.x checkpoint already declares in its config.
        extra_special_tokens = _extra_special_tokens_compat(self.model_dir)
        compat_kwargs = (
            {"extra_special_tokens": extra_special_tokens}
            if extra_special_tokens
            else {}
        )
        try:
            self.processor = Qwen3OmniMoeProcessor.from_pretrained(
                self.model_dir,
                trust_remote_code=True,
                local_files_only=True,
                **compat_kwargs,
            )
        except TypeError:
            if not compat_kwargs:
                raise
            logger.warning(
                "Qwen3OmniMoeProcessor.from_pretrained() rejected "
                "extra_special_tokens compat kwargs for %s; retrying without "
                "them",
                self.model_dir,
            )
            self.processor = Qwen3OmniMoeProcessor.from_pretrained(
                self.model_dir,
                trust_remote_code=True,
                local_files_only=True,
            )
        except (OSError, ValueError, RuntimeError):
            if Path(model_path).exists():
                raise
            self.processor = Qwen3OmniMoeProcessor.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=False,
            )
            self.model_dir = str(resolve_model_path(model_path, local_files_only=False))
        from .image_preprocess import optimize_image_processor

        optimize_image_processor(getattr(self.processor, "image_processor", None))
        self._cpu_audio_cache_enabled = (
            os.environ.get("SGLANG_OMNI_CPU_AUDIO_CACHE", "1") != "0"
        )
        feature_extractor = getattr(self.processor, "feature_extractor", None)
        if self._cpu_audio_cache_enabled and feature_extractor is not None:
            self._cached_audio_features = CachedAudioFeatureExtractor(feature_extractor)
            self.processor.feature_extractor = self._cached_audio_features
        self.tokenizer = self.processor.tokenizer
        ensure_chat_template(
            self.tokenizer,
            model_path=self.model_dir,
            fallback_model_paths=(QWEN3_OMNI_CHAT_TEMPLATE_FALLBACK_MODEL,),
        )
        if not getattr(self.processor, "chat_template", None) and getattr(
            self.tokenizer, "chat_template", None
        ):
            self.processor.chat_template = self.tokenizer.chat_template
        # Category and child requests in one logical turn have identical
        # media/history. Keep only a small, one-shot cache of the prepared
        # media objects so child preprocessing does not decode them again.
        self._action_context_cache = PreparedMediaCache()
        # Entries expire from insertion. Cover a 10 s window plus scheduling jitter.
        self._timeline_frames = (
            PreparedMediaCache(
                max_entries=128,
                max_bytes=64 << 20,
                per_session_bytes=16 << 20,
                ttl_seconds=15,
            )
            if os.environ.get("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL") == "direct-1115-v1"
            else None
        )
        self._decoded_audio_cache = PreparedMediaCache(
            max_entries=2048,
            max_bytes=256 << 20,
            per_session_bytes=64 << 20,
            ttl_seconds=900,
        )
        self._action_token_blueprints: OrderedDict[
            tuple[str, str], tuple[str, torch.Tensor]
        ] = OrderedDict()
        self._action_token_blueprint_limit = 64
        self._action_token_blueprint_invalid_scopes: set[str] = set()
        # Only validated, static system IDs. Never retain the full prompt's
        # storage, user messages, media features or per-request cache scopes.
        self._direct_action_prefixes = StageOutputCache(
            max_size=64, max_bytes=8 << 20, cache_device="cpu", ttl_seconds=900
        )
        # Process-local and tied to this loaded checkpoint, never shared on reload.
        cache_mb = int(os.getenv("SGLANG_OMNI_QWEN3_IMAGE_CACHE_MB", "256"))
        self._image_input_cache = StageOutputCache(
            max_size=32,
            max_bytes=cache_mb * 1024**2,
            cache_device="cpu",
            ttl_seconds=60,
            owner_fn=lambda key: key.partition("|owner=")[2],
        )

    def _image_input_key(self, images: Any, metadata: dict[str, Any]) -> str | None:
        # Match the encoder's private media scope. Without a reusable owner
        # the entry would be request-local, so skip the copy entirely.
        owner = metadata.get("media_cache_owner") or metadata.get("session_instance_id")
        if not owner or not self._image_input_cache.max_bytes:
            return None
        if metadata.get("task") in {
            "action_suffix_scoring",
            "action_direct",
            "timeline_detection",
        }:
            return None
        if isinstance(images, list):
            if len(images) != 1:
                return None
            images = images[0]
        if not isinstance(images, str) or not images.startswith("data:image/"):
            return None
        if ";base64," not in images[:128]:
            return None
        # Hash the entire immutable URI. Paths, remote references and prepared
        # images deliberately follow the original loader on every request.
        image_processor = getattr(self.processor, "image_processor", None)
        if not hasattr(image_processor, "to_json_string"):
            return None
        try:
            context = json.dumps(
                [self.model_dir, image_processor.to_json_string()]
            )
        except (TypeError, ValueError):
            return None
        digest = hashlib.sha256(context.encode())
        digest.update(images.encode())
        return _contextualize_cache_key(digest.hexdigest(), owner=owner)

    def _store_image_inputs(self, key: str, inputs: dict[str, Any]) -> None:
        values = build_image_mm_inputs(inputs)
        if not all(
            isinstance(v, torch.Tensor) and v.device.type == "cpu"
            for v in values.values()
        ):
            return
        nbytes = sum(v.numel() * v.element_size() for v in values.values())
        if nbytes > (self._image_input_cache.max_bytes or 0):
            return
        # StageOutputCache detaches tensors but does not own their storage.
        self._image_input_cache.put(
            key, {k: v.detach().clone() for k, v in values.items()}
        )

    def release_session(self, owner: str) -> None:
        self._image_input_cache.release_owner(owner)
        self._action_context_cache.release_session(owner)
        self._decoded_audio_cache.release_session(owner)
        if getattr(self, "_timeline_frames", None) is not None:
            self._timeline_frames.release_session(owner)
        if hasattr(self, "_cached_audio_features"):
            self._cached_audio_features.release_session(owner)

    def _timeline_video_connector(
        self, videos: Any, metadata: dict[str, Any]
    ) -> MultiModalResourceConnector | None:
        cache = getattr(self, "_timeline_frames", None)
        owner = metadata.get("session_instance_id")
        epoch = metadata.get("stream_epoch", 0)
        if (
            cache is None
            or not isinstance(epoch, int)
            or not isinstance(owner, str)
            or not owner
            or metadata.get("task") != "timeline_detection"
            or not isinstance(videos, list)
            or len(videos) != 1
            or not isinstance(videos[0], str)
            or not videos[0].startswith("data:video/mp4;base64,")
        ):
            return None
        scope = TimelineFrameCache(cache, owner, epoch)
        return MultiModalResourceConnector(
            media_io_kwargs={"video": {"timeline_cache": scope}}
        )

    async def _load_audio_list_cached(
        self,
        raw_audios: Any,
        *,
        target_sr: int,
        owner: str,
        item_keys: list[str] | None,
    ) -> list[Any]:
        if (
            not isinstance(raw_audios, list)
            or item_keys is None
            or not getattr(self, "_cpu_audio_cache_enabled", True)
            or not hasattr(self, "_decoded_audio_cache")
        ):
            return await ensure_audio_list_async(raw_audios, target_sr=target_sr)
        keys = [
            _contextualize_cache_key(key, target_sr=target_sr)
            for key in item_keys
        ]
        cached = [
            self._decoded_audio_cache.get((owner, key)) if key else None
            for key in keys
        ]
        missing = [idx for idx, value in enumerate(cached) if value is None]
        if missing:
            loaded = await ensure_audio_list_async(
                [raw_audios[idx] for idx in missing], target_sr=target_sr
            )
            for idx, value in zip(missing, loaded):
                cached[idx] = value
                if keys[idx] and value is not None:
                    self._decoded_audio_cache.put((owner, keys[idx]), value)
        return cached

    def _direct_action_prefix(
        self,
        metadata: dict[str, Any],
        messages: list[dict[str, Any]],
        prompt_text: str,
    ) -> tuple[str | None, str]:
        """Locate the exact system prefix before a standalone Qwen user marker."""
        if (
            metadata.get("task") != "action_direct"
            or metadata.get("channel") not in ("body", "expression")
            or len(messages) != 2
            or messages[0]["role"] != "system"
            or messages[1]["role"] != "user"
        ):
            return None, ""
        system = messages[0]["content"]
        if (
            not isinstance(system, str)
            or "[SESSION_CONTEXT]" in system
            or "<|" in system
            or not getattr(self.tokenizer, "is_fast", False)
            or getattr(self.tokenizer, "split_special_tokens", False)
        ):
            return None, ""
        # A special token that cannot absorb preceding whitespace prevents
        # BPE merges across the cut even when the next turn's content changes.
        marker = "<|im_start|>"
        token_id = self.tokenizer.convert_tokens_to_ids(marker)
        token = self.tokenizer.added_tokens_decoder.get(token_id)
        if (
            token is None
            or token.content != marker
            or not token.special
            or token.lstrip
            or token.single_word
        ):
            return None, ""
        boundary = self.processor.apply_chat_template(
            messages[:1], add_generation_prompt=False, tokenize=False
        )
        if not boundary or not prompt_text.startswith(boundary + marker + "user\n"):
            return None, ""
        digest = hashlib.sha256(boundary.encode()).hexdigest()
        scope = metadata.get("r14_scope_digest", "")
        return f"{metadata['channel']}:{scope}:{digest}", boundary

    def _action_token_blueprint(
        self,
        payload: StagePayload,
        prompt_text: str,
    ) -> tuple[torch.Tensor | None, str, str]:
        """Return cached immutable action-prefix IDs and the dynamic prompt tail."""
        if payload.request.metadata.get("task") != "action_suffix_scoring":
            return None, prompt_text, "disabled"
        action_spec = payload.request.params.get("action_scoring")
        if not isinstance(action_spec, dict):
            return None, prompt_text, "disabled"
        session_instruction = action_spec.get("session_instruction")
        namespace = action_spec.get("prefix_cache_namespace")
        if not isinstance(namespace, str) or not namespace.strip():
            return None, prompt_text, "disabled"
        if isinstance(session_instruction, str) and session_instruction:
            rendered_session = session_instruction
            if not rendered_session.endswith("\n"):
                rendered_session += "\n"
            start = prompt_text.find(rendered_session)
            if start < 0:
                return None, prompt_text, "boundary_not_found"
            boundary_end = start + len(rendered_session)
            boundary_text = prompt_text[:boundary_end]
            cache_scope = namespace.strip()
        else:
            static_system_prompt = action_spec.get("static_system_prompt")
            if not isinstance(static_system_prompt, str) or not static_system_prompt:
                return None, prompt_text, "disabled"
            boundary_text = self.processor.apply_chat_template(
                [{"role": "system", "content": static_system_prompt}],
                add_generation_prompt=False,
                tokenize=False,
            )
            if not prompt_text.startswith(boundary_text):
                return None, prompt_text, "boundary_not_found"
            boundary_end = len(boundary_text)
            # This boundary contains only the immutable public action catalog;
            # share its CPU token blueprint across sessions with identical text.
            cache_scope = "public-static-system"
        if cache_scope in self._action_token_blueprint_invalid_scopes:
            return None, prompt_text, "validation_failed"
        digest = hashlib.sha256(boundary_text.encode("utf-8")).hexdigest()
        key = (cache_scope, digest)
        cached = self._action_token_blueprints.get(key)
        if cached is not None and cached[0] == boundary_text:
            self._action_token_blueprints.move_to_end(key)
            return cached[1], prompt_text[boundary_end:], "hit"
        boundary_ids = self.tokenizer(
            boundary_text,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0].to(dtype=torch.long)
        self._action_token_blueprints[key] = (boundary_text, boundary_ids)
        self._action_token_blueprints.move_to_end(key)
        while len(self._action_token_blueprints) > self._action_token_blueprint_limit:
            self._action_token_blueprints.popitem(last=False)
        return boundary_ids, prompt_text[boundary_end:], "miss"

    def _action_context_cache_key(self, payload: StagePayload) -> tuple[str, str] | None:
        metadata = getattr(payload.request, "metadata", None)
        if not isinstance(metadata, dict) or metadata.get("task") != "action_suffix_scoring":
            return None
        action_spec = payload.request.params.get("action_scoring")
        if not isinstance(action_spec, dict):
            return None
        key = action_spec.get("action_context_cache_key")
        stage = metadata.get("action_stage")
        if not isinstance(key, str) or not key.strip() or stage not in {"category", "child"}:
            return None
        owner = metadata.get("session_instance_id")
        return (owner, key.strip()) if owner else None

    def _get_action_context_cache(self, key: tuple[str, str] | None) -> dict[str, Any] | None:
        if key is None:
            return None
        return self._action_context_cache.pop(key)

    def _put_action_context_cache(self, key, value: dict[str, Any]) -> None:
        if key is not None:
            self._action_context_cache.put(key, value)

    def _build_multimodal_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        num_images: int,
        num_audios: int,
        num_videos: int,
    ) -> list[dict[str, Any]]:
        """Convert simple messages to HF's structured multimodal format."""
        explicit = _count_explicit_mm(messages)
        if any(explicit.values()):
            expected = {
                "audio": num_audios,
                "image": num_images,
                "video": num_videos,
            }
            if explicit != expected:
                raise ValueError(
                    "Structured multimodal placeholders do not match the "
                    f"top-level media lists: placeholders={explicit}, "
                    f"media={expected}. Put media payloads in audios/images/"
                    "videos and keep one matching part in messages.content."
                )
            return messages
        if num_images == 0 and num_audios == 0 and num_videos == 0:
            return messages

        result: list[dict[str, Any]] = []
        for i, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")

            # Only inject placeholders into the last user message
            if i == len(messages) - 1 and role == "user":
                content_parts: list[dict[str, Any]] = []
                # Placeholders come BEFORE text (Qwen3-Omni format)
                for _ in range(num_images):
                    content_parts.append({"type": "image"})
                for _ in range(num_videos):
                    content_parts.append({"type": "video"})
                for _ in range(num_audios):
                    content_parts.append({"type": "audio"})
                content_parts.append({"type": "text", "text": content})
                result.append({"role": role, "content": content_parts})
            else:
                result.append(msg)

        return result

    async def __call__(self, payload: StagePayload) -> StagePayload:
        started = time.perf_counter()
        _emit_event(
            request_id=payload.request_id,
            stage=None,
            event_name="preprocess_start",
        )
        try:
            result = await self._call_impl(payload)
            metadata = payload.request.metadata
            if (
                isinstance(metadata, dict)
                and metadata.get("task") in {"action_suffix_scoring", "action_direct"}
            ):
                state = Qwen3OmniPipelineState.from_dict(result.data)
                raw_inputs = state.raw_inputs if isinstance(state.raw_inputs, dict) else {}
                prompt = state.prompt if isinstance(state.prompt, dict) else {}
                input_ids = prompt.get("input_ids")
                encoder_cache_keys = {
                    stage: values.get("cache_key")
                    for stage, values in state.encoder_inputs.items()
                    if isinstance(values, dict) and values.get("cache_key")
                }
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                diagnostics = {
                    "event": "action_media_preprocess_completed",
                    "request_id": payload.request_id,
                    "session_id": metadata.get("session_id"),
                    "action_stage": metadata.get("action_stage") or metadata.get("channel"),
                    "turn_id": metadata.get("turn_id"),
                    "logical_request_id": metadata.get("logical_request_id"),
                    "elapsed_ms": round(elapsed_ms, 3),
                    "prompt_tokens": int(input_ids.numel())
                    if hasattr(input_ids, "numel")
                    else 0,
                    "audio_count": len(
                        raw_inputs.get("audios", raw_inputs.get("audio", [])) or []
                    ),
                    "image_count": len(raw_inputs.get("images", []) or []),
                    "encoder_cache_keys": encoder_cache_keys,
                    "action_context_cache_status": metadata.get(
                        "action_context_cache_status", "disabled"
                    ),
                    "action_token_blueprint_status": metadata.get(
                        "action_token_blueprint_status", "disabled"
                    ),
                }
                logger.info(
                    "action_media %s",
                    json.dumps(diagnostics, ensure_ascii=False, default=str),
                )
                record_action_stage_timing(
                    result,
                    "preprocessing",
                    wall_ms=round(elapsed_ms, 3),
                    prompt_tokens=diagnostics["prompt_tokens"],
                    audio_count=diagnostics["audio_count"],
                    image_count=diagnostics["image_count"],
                    context_cache_status=diagnostics[
                        "action_context_cache_status"
                    ],
                    token_blueprint_status=diagnostics[
                        "action_token_blueprint_status"
                    ],
                )
        finally:
            _emit_event(
                request_id=payload.request_id,
                stage=None,
                event_name="preprocess_end",
            )
        return result

    @staticmethod
    def _message_media_count(message: dict[str, Any], media_type: str) -> int:
        content = message.get("content")
        if not isinstance(content, list):
            return 0
        return sum(
            1
            for part in content
            if isinstance(part, dict) and part.get("type") == media_type
        )

    def _action_cache_metadata(
        self,
        payload: StagePayload,
        *,
        messages_mm: list[dict[str, Any]] | None,
        audios: list[Any],
        images: list[Any],
        input_ids: "torch.Tensor",
        prompt_text: str,
        direct_boundary: str = "",
        direct_ids: torch.Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Find the safe reusable boundary for an action-scoring prompt.

        The catalog system message and an explicitly separated Session
        instruction precede current state/media/text. Only that prefix is safe
        to reuse across turns. Legacy callers without a Session instruction
        retain the former system/history boundary. The boundary is measured
        from exact processor output because audio/image placeholders expand to
        model-specific token spans.
        """
        if not messages_mm:
            return None
        cache_task = payload.request.metadata.get("task")
        if cache_task not in {
            "action_suffix_scoring",
            "action_direct",
            "timeline_detection",
        }:
            return None
        if cache_task in {"action_direct", "timeline_detection"}:
            # Direct action and timeline generation share only the exact
            # rendered system boundary. Current-turn text and media remain
            # request-private. Timeline additionally passes through the
            # published-prompt digest verifier in _finalize_state.
            action_spec = {
                "cache_static_system_only": True,
                "history_message_count": 0,
            }
        else:
            action_spec = payload.request.params.get("action_scoring")
            if not isinstance(action_spec, dict):
                return None
        session_instruction = action_spec.get("session_instruction")
        if (
            action_spec.get("cache_static_system_only") is not True
            and isinstance(session_instruction, str)
            and session_instruction
        ):
            rendered_session = session_instruction
            if not rendered_session.endswith("\n"):
                rendered_session += "\n"
            start = prompt_text.find(rendered_session)
            if start >= 0:
                boundary_text = prompt_text[: start + len(rendered_session)]
                boundary_ids, _, _ = self._action_token_blueprint(
                    payload, prompt_text
                )
                if boundary_ids is None:
                    boundary_ids = self.tokenizer(
                        boundary_text,
                        add_special_tokens=False,
                        return_tensors="pt",
                    )["input_ids"][0]
                max_common = min(
                    int(boundary_ids.numel()),
                    int(input_ids.numel()),
                )
                boundary_len = 0
                while (
                    boundary_len < max_common
                    and int(boundary_ids[boundary_len])
                    == int(input_ids[boundary_len])
                ):
                    boundary_len += 1
                if boundary_len == int(boundary_ids.numel()) and boundary_len > 0:
                    return {
                        "cache_prefix_token_count": boundary_len,
                        "history_message_count": 0,
                        "history_audio_count": 0,
                        "history_image_count": 0,
                        "session_instruction_cached": True,
                    }
            logger.warning(
                "session action prefix boundary was not found or did not match "
                "the rendered prompt; "
                "falling back to static system boundary request_id=%s",
                payload.request_id,
            )
        history_count = action_spec.get("history_message_count")
        if not isinstance(history_count, int) or history_count < 0:
            return None
        if action_spec.get("cache_static_system_only") is True:
            history_count = 0

        system_count = int(messages_mm[0].get("role") == "system")
        boundary_end = system_count + history_count
        if boundary_end > len(messages_mm) or boundary_end == len(messages_mm):
            return None
        boundary_messages = messages_mm[:boundary_end]
        boundary_audio_count = sum(
            self._message_media_count(message, "audio")
            for message in boundary_messages
        )
        boundary_image_count = sum(
            self._message_media_count(message, "image")
            for message in boundary_messages
        )
        boundary_ids = direct_ids
        if boundary_ids is None:
            boundary_prompt = direct_boundary or self.processor.apply_chat_template(
                boundary_messages,
                add_generation_prompt=False,
                tokenize=False,
            )
            boundary_inputs = self.processor(
                text=boundary_prompt,
                images=images[:boundary_image_count] or None,
                audio=audios[:boundary_audio_count] or None,
                add_special_tokens=False,
                return_tensors="pt",
            )
            boundary_ids = boundary_inputs["input_ids"][0]
        boundary_len = int(boundary_ids.numel())
        if boundary_len <= 0 or boundary_len > int(input_ids.numel()):
            return None
        if not torch.equal(input_ids[:boundary_len].cpu(), boundary_ids.cpu()):
            logger.warning(
                "action cache boundary does not match full prompt; falling back "
                "to static catalog boundary request_id=%s boundary_tokens=%s full_tokens=%s",
                payload.request_id,
                boundary_len,
                int(input_ids.numel()),
            )
            return None
        cache_metadata = {
            "cache_prefix_token_count": boundary_len,
            "history_message_count": history_count,
            "history_audio_count": boundary_audio_count,
            "history_image_count": boundary_image_count,
        }
        if cache_task == "timeline_detection":
            system_content = messages_mm[0].get("content")
            if isinstance(system_content, str):
                cache_metadata["static_system_prompt"] = system_content
        return cache_metadata

    def _finalize_state(
        self,
        payload: StagePayload,
        *,
        input_ids: "torch.Tensor",
        attention_mask: "torch.Tensor",
        prompt_text: str,
        full_mm_inputs: dict[str, Any],
        encoder_inputs: dict[str, dict[str, Any]],
        action_cache_metadata: dict[str, Any] | None = None,
    ) -> StagePayload:
        """Assemble the thinker-ready pipeline state (single source of shape)."""
        request_inputs = payload.request.inputs
        raw_inputs = None
        if isinstance(request_inputs, dict):
            raw_inputs = {
                key: request_inputs[key]
                for key in ("audios", "audio", "images", "videos", "video", "audio_target_sr")
                if key in request_inputs
            }
        if (os.environ.get("SGLANG_OMNI_SCOPED_RADIX_CACHE") == "1"
                and action_cache_metadata is not None):
            from sglang_omni.models.qwen3_omni.public_prefix import PublicPrefixVerifier
            if not hasattr(self, "_public_prefix_verifier"):
                self._public_prefix_verifier = PublicPrefixVerifier(self.tokenizer, self.processor)
            cache_task = payload.request.metadata.get("task")
            if cache_task == "action_direct":
                public_end = int(
                    action_cache_metadata.get("cache_prefix_token_count", 0)
                )
            elif cache_task == "timeline_detection":
                public_end = self._public_prefix_verifier.boundary(
                    action_cache_metadata.get("static_system_prompt"),
                    input_ids.tolist(),
                )
            else:
                spec = payload.request.params.get("action_scoring", {})
                public_end = self._public_prefix_verifier.boundary(
                    spec.get("static_system_prompt"), input_ids.tolist())
            family = str(self.model_dir)
            digest = payload.request.metadata.get("r14_scope_digest")
            if cache_task == "action_direct" and digest:
                # Separate releases and channels while allowing session reuse.
                # The radix tree still verifies the complete system token prefix.
                family += f":r14:{digest}"
            action_cache_metadata = dict(action_cache_metadata)
            action_cache_metadata.update(
                public_prefix_token_count=public_end,
                scope_family=family,
                scope_session=payload.request.metadata.get("session_instance_id") or payload.request_id,
                scope_request=payload.request_id,
                scope_has_media=any(not values.get("_skip") for values in encoder_inputs.values()),
            )
        # Media is private even when byte-identical across sessions. Requests
        # without a session instance only reuse inside their own request.
        owner = payload.request.metadata.get("session_instance_id") or payload.request_id
        media_owner = payload.request.metadata.get("media_cache_owner") or owner
        # CPU features were resolved in the original session scope.
        meta = payload.request.metadata
        if meta.get("_reply_cold_retry") is True and meta.get("runtime_workload_class") == "committed_reply":
            media_owner = meta.get("_reply_retry_encoder_owner") or media_owner
        for values in encoder_inputs.values():
            if values.get("cache_key"):
                values["cache_key"] = _contextualize_cache_key(values["cache_key"], owner=media_owner)
            for field in ("audio_prefix_cache_keys", "audio_item_cache_keys"):
                if values.get(field):
                    values[field] = [
                        _contextualize_cache_key(key, owner=media_owner)
                        for key in values[field]
                    ]
        state = Qwen3OmniPipelineState(
            raw_inputs=raw_inputs,
            mm_inputs=build_lightweight_mm_inputs(full_mm_inputs),
            prompt={
                "prompt_text": prompt_text,
                "cache_owner": owner,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                **(
                    {"action_scoring_cache": action_cache_metadata}
                    if action_cache_metadata is not None
                    else {}
                ),
            },
            encoder_inputs=encoder_inputs,
            stream_state={"token_ids": [], "text": ""},
        )
        payload.data = state.to_dict()
        # Downstream projections consume the canonical state. Retaining request
        # inputs would duplicate raw media on every stage hop.
        payload.request.inputs = None
        for key in ("audios", "images", "videos"):
            payload.request.metadata.pop(key, None)
        return payload

    def _preprocess_train_inputs(
        self,
        payload: StagePayload,
        token_ids: list[int],
        bundle: dict[str, Any] | None = None,
    ) -> StagePayload:
        """Use Miles' exact token ids and optional processor tensors."""
        flat_inputs: dict[str, torch.Tensor] = {}
        processed_cache_key = None
        if bundle is not None:
            unknown_names = set(bundle["tensors"]) - _TRAIN_INPUT_TENSOR_NAMES
            if unknown_names:
                raise ValueError(
                    "unknown multimodal_train_inputs tensors: "
                    + ", ".join(sorted(unknown_names))
                )
            cache_parts = []
            for name in sorted(bundle["tensors"]):
                spec = bundle["tensors"][name]
                raw = base64.b64decode(spec["data"])
                cache_parts.append(
                    (
                        name,
                        spec["dtype"],
                        spec["shape"],
                        xxhash.xxh3_64_hexdigest(raw),
                    )
                )
                flat_inputs[name] = torch.frombuffer(
                    bytearray(raw),
                    dtype=getattr(torch, spec["dtype"]),
                ).reshape(spec["shape"])
            processed_cache_key = "processed:" + xxhash.xxh3_64_hexdigest(
                json.dumps(cache_parts, separators=(",", ":")).encode()
            )

        input_ids = torch.tensor(token_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        validate_prompt_seq_len(
            input_ids,
            max_seq_len=self.max_seq_len,
            max_new_tokens=payload.request.params.get(
                "max_new_tokens", DEFAULT_THINKER_MAX_NEW_TOKENS
            ),
            request_id=payload.request_id,
        )

        full_mm_inputs: dict[str, Any] = {
            "image": build_image_mm_inputs(flat_inputs),
            "audio": build_audio_mm_inputs(flat_inputs),
            "video": build_video_mm_inputs(flat_inputs),
        }
        image_encoder_inputs = {
            name: value
            for name, value in {
                **full_mm_inputs["image"],
                **full_mm_inputs["video"],
            }.items()
            if value is not None
        }
        audio_encoder_inputs = {
            name: value
            for name, value in full_mm_inputs["audio"].items()
            if value is not None
        }
        has_image_payload = (
            image_encoder_inputs.get("pixel_values") is not None
            or image_encoder_inputs.get("pixel_values_videos") is not None
        )
        has_audio_payload = audio_encoder_inputs.get("input_features") is not None
        if image_encoder_inputs and not has_image_payload:
            raise ValueError(
                "multimodal_train_inputs provides image/video metadata "
                "without pixel_values or pixel_values_videos"
            )
        if audio_encoder_inputs and not has_audio_payload:
            raise ValueError(
                "multimodal_train_inputs provides audio metadata "
                "without input_features"
            )
        if processed_cache_key is not None:
            if image_encoder_inputs:
                image_encoder_inputs["cache_key"] = processed_cache_key
            if audio_encoder_inputs:
                audio_encoder_inputs["cache_key"] = processed_cache_key
        return self._finalize_state(
            payload,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_text="",
            full_mm_inputs=full_mm_inputs,
            encoder_inputs={
                "image_encoder": (
                    image_encoder_inputs
                    if has_image_payload
                    else {"_skip": True, "_result": {}}
                ),
                "audio_encoder": (
                    audio_encoder_inputs
                    if has_audio_payload
                    else {"_skip": True, "_result": {}}
                ),
            },
        )

    async def _call_impl(self, payload: StagePayload) -> StagePayload:
        inputs = payload.request.inputs
        image_input_key = None
        cached_image = None
        if _is_pretokenized_prompt(inputs):
            return self._preprocess_train_inputs(payload, inputs)
        if isinstance(inputs, dict):
            multimodal_train_inputs = inputs.get("multimodal_train_inputs")
            if multimodal_train_inputs is not None:
                return self._preprocess_train_inputs(
                    payload,
                    inputs["input_ids"],
                    multimodal_train_inputs,
                )
            messages = inputs.get("messages", [])
            raw_images = inputs.get("images")
            raw_videos = inputs.get("videos") or inputs.get("video")
            raw_audios = inputs.get("audio") or inputs.get("audios")
            audio_target_sr = int(inputs.get("audio_target_sr", 16000))
            video_fps = inputs.get("video_fps", self.default_video_fps)
            video_max_frames = inputs.get(
                "video_max_frames",
                self.default_video_max_frames,
            )
            video_min_pixels = inputs.get(
                "video_min_pixels",
                self.default_video_min_pixels,
            )
            video_max_pixels = inputs.get(
                "video_max_pixels",
                self.default_video_max_pixels,
            )
            video_total_pixels = inputs.get(
                "video_total_pixels",
                self.default_video_total_pixels,
            )
            use_audio_in_video = inputs.get("use_audio_in_video")
            video_seconds_per_chunk = inputs.get("video_seconds_per_chunk")
            video_position_id_per_seconds = inputs.get("video_position_id_per_seconds")
            audio_from_video = False
            num_explicit_audios = 0
            resolved_video_fps = float(video_fps) if video_fps is not None else None
            resolved_video_max_frames = (
                int(video_max_frames) if video_max_frames is not None else None
            )
            resolved_video_min_pixels = (
                int(video_min_pixels) if video_min_pixels is not None else None
            )
            resolved_video_max_pixels = (
                int(video_max_pixels) if video_max_pixels is not None else None
            )
            resolved_video_total_pixels = (
                int(video_total_pixels) if video_total_pixels is not None else None
            )
            resolved_video_seconds_per_chunk = (
                float(video_seconds_per_chunk)
                if video_seconds_per_chunk is not None
                else None
            )
            resolved_video_position_id_per_seconds = (
                float(video_position_id_per_seconds)
                if video_position_id_per_seconds is not None
                else None
            )

            # Compute cache keys BEFORE conversion (paths are cheap to hash)
            image_cache_key = compute_image_cache_key(raw_images)
            audio_keys = compute_audio_prefix_and_item_cache_keys(raw_audios)
            raw_audio_prefix_cache_keys, raw_audio_item_cache_keys = (
                audio_keys if audio_keys is not None else (None, None)
            )
            raw_audio_cache_key = (
                raw_audio_prefix_cache_keys[-1]
                if raw_audio_prefix_cache_keys
                else compute_audio_cache_key(raw_audios)
            )
            video_cache_key = compute_video_cache_key(raw_videos)
            action_context_key = self._action_context_cache_key(payload)
            cached_context = self._get_action_context_cache(
                action_context_key
                if payload.request.metadata.get("action_stage") == "child"
                else None
            )
            action_context_cache_status = "hit" if cached_context is not None else "miss"
            if raw_images is not None and raw_audios is None and raw_videos is None:
                image_input_key = self._image_input_key(
                    raw_images, payload.request.metadata
                )
                if image_input_key is not None:
                    cached_image = self._image_input_cache.get(image_input_key)

            # Count explicit audio inputs (for placeholder insertion)
            if raw_audios:
                num_explicit_audios = (
                    len(raw_audios) if isinstance(raw_audios, list) else 1
                )

            # Reuse the category stage's loaded media for the child stage.
            # The child still renders its own text prompt, while media loading
            # and decoding happen only once for this logical turn.
            if cached_image is not None:
                # One placeholder still participates in message validation.
                images = raw_images if isinstance(raw_images, list) else [raw_images]
                videos, sampled_video_fps, extracted_audio_from_video = [], None, []
                audios_result = []
            elif cached_context is not None:
                images = cached_context["images"]
                videos = cached_context["videos"]
                audios = cached_context["audios"]
                sampled_video_fps = cached_context["sampled_video_fps"]
                extracted_audio_from_video = []
                audio_from_video = bool(cached_context.get("audio_from_video"))
                audios_result = audios
            else:
                # If we need audio from video, extract it during video loading
                # to avoid duplicate downloads.
                extract_audio_from_video_flag = bool(use_audio_in_video and raw_videos)
                images, videos_result, audios_result = await asyncio.gather(
                    ensure_image_list_async(raw_images),
                    ensure_video_list_async(
                        raw_videos,
                        fps=resolved_video_fps,
                        max_frames=resolved_video_max_frames,
                        min_pixels=resolved_video_min_pixels,
                        max_pixels=resolved_video_max_pixels,
                        total_pixels=resolved_video_total_pixels,
                        resource_connector=self._timeline_video_connector(
                            raw_videos, payload.request.metadata
                        ),
                        extract_audio=extract_audio_from_video_flag,
                        audio_target_sr=audio_target_sr,
                    ),
                    self._load_audio_list_cached(
                        raw_audios,
                        target_sr=audio_target_sr,
                        owner=payload.request.metadata.get("media_cache_owner")
                        or payload.request.metadata.get("session_instance_id")
                        or payload.request_id,
                        item_keys=raw_audio_item_cache_keys,
                    ),
                )
                videos, sampled_video_fps, extracted_audio_from_video = videos_result

            # Merge extracted audio from videos with explicit audio (if any)
            if extracted_audio_from_video:
                # Filter out None values (videos without audio)
                extracted_audio_from_video = [
                    audio for audio in extracted_audio_from_video if audio is not None
                ]
                if extracted_audio_from_video:
                    audio_from_video = True
                    # Merge with explicit audio
                    if audios_result:
                        if isinstance(audios_result, list):
                            audios = audios_result + extracted_audio_from_video
                        else:
                            audios = [audios_result] + extracted_audio_from_video
                    else:
                        audios = extracted_audio_from_video
                else:
                    audios = audios_result
            else:
                audios = audios_result

            if (
                cached_context is None
                and action_context_key is not None
                and payload.request.metadata.get("action_stage") == "category"
            ):
                self._put_action_context_cache(
                    action_context_key,
                    {
                        "images": images,
                        "videos": videos,
                        "audios": audios,
                        "sampled_video_fps": sampled_video_fps,
                        "audio_from_video": audio_from_video,
                    },
                )
            payload.request.metadata["action_context_cache_status"] = (
                action_context_cache_status
            )
        else:
            action_context_cache_status = "disabled"
            messages = inputs
            images = []
            videos = []
            audios = []
            image_cache_key = None
            raw_audio_cache_key = None
            raw_audio_prefix_cache_keys = None
            raw_audio_item_cache_keys = None
            video_cache_key = None
            audio_target_sr = 16000
            video_fps = self.default_video_fps
            video_max_frames = self.default_video_max_frames
            video_min_pixels = self.default_video_min_pixels
            video_max_pixels = self.default_video_max_pixels
            video_total_pixels = self.default_video_total_pixels
            sampled_video_fps = None
            use_audio_in_video = None
            video_seconds_per_chunk = None
            video_position_id_per_seconds = None
            audio_from_video = False
            num_explicit_audios = 0
            resolved_video_fps = None
            resolved_video_max_frames = None
            resolved_video_min_pixels = None
            resolved_video_max_pixels = None
            resolved_video_total_pixels = None
            resolved_video_seconds_per_chunk = None
            resolved_video_position_id_per_seconds = None

        messages_norm = _official_normalize_messages(messages)
        # Insert placeholders:
        # - Explicit audio files get independent audio placeholders
        # - Video audio (when use_audio_in_video=True) is handled by video token, no separate placeholder
        num_audios_for_placeholder = num_explicit_audios
        messages_mm = self._build_multimodal_messages(
            messages_norm,
            num_images=len(images),
            num_audios=num_audios_for_placeholder,
            num_videos=len(videos),
        )
        prompt_text = self.processor.apply_chat_template(
            messages_mm,
            add_generation_prompt=True,
            tokenize=False,
        )

        videos_kwargs: dict[str, Any] = {}
        if sampled_video_fps is not None:
            videos_kwargs["fps"] = (
                sampled_video_fps[0]
                if len(sampled_video_fps) == 1
                else sampled_video_fps
            )
        elif resolved_video_fps is not None:
            videos_kwargs["fps"] = resolved_video_fps
        if resolved_video_max_frames is not None:
            videos_kwargs["max_frames"] = resolved_video_max_frames
        if resolved_video_min_pixels is not None:
            videos_kwargs["min_pixels"] = resolved_video_min_pixels
        if resolved_video_max_pixels is not None:
            videos_kwargs["max_pixels"] = resolved_video_max_pixels
        if resolved_video_total_pixels is not None:
            videos_kwargs["total_pixels"] = resolved_video_total_pixels
        if use_audio_in_video is not None:
            videos_kwargs["use_audio_in_video"] = bool(use_audio_in_video)
        if resolved_video_seconds_per_chunk is not None:
            videos_kwargs["seconds_per_chunk"] = resolved_video_seconds_per_chunk
        if resolved_video_position_id_per_seconds is not None:
            videos_kwargs["position_id_per_seconds"] = float(
                resolved_video_position_id_per_seconds
            )
        if videos:
            # torchcodec backend expects a non-None device string
            videos_kwargs.setdefault("device", "cpu")
        if os.environ.get("PARTIAL30_TRAIN_INPUT_PARITY") == "1":
            # Partial30 already applies the training resize in load_video_path.
            # A second HF resize would change its visual tokens and resolution.
            videos_kwargs["do_resize"] = False
        processor_kwargs: dict[str, Any] = {}
        if videos_kwargs:
            processor_kwargs["videos_kwargs"] = videos_kwargs

        direct_key, direct_boundary = None, ""
        if not images and not videos:
            direct_key, direct_boundary = self._direct_action_prefix(
                payload.request.metadata, messages_mm, prompt_text
            )
        if direct_key is not None:
            blueprint_ids = self._direct_action_prefixes.get(direct_key)
            processor_text = prompt_text[len(direct_boundary):]
            blueprint_status = "hit" if blueprint_ids is not None else "miss"
        else:
            blueprint_ids, processor_text, blueprint_status = (
                self._action_token_blueprint(payload, prompt_text)
            )
        # A miss uses the official full-prompt path once and validates the
        # boundary. Session prewarm pays that cost; normal turns process only
        # the dynamic state/media/current-input tail.
        use_blueprint = blueprint_ids is not None and blueprint_status == "hit"
        # Scope feature reuse to the same private media owner as the GPU cache.
        # Video audio is interleaved with frames and remains on the official
        # full-processing path.
        media_owner = payload.request.metadata.get("media_cache_owner") or (
            payload.request.metadata.get("session_instance_id") or payload.request_id
        )
        audio_feature_keys = (
            [
                _contextualize_cache_key(key, target_sr=audio_target_sr)
                for key in raw_audio_item_cache_keys
            ]
            if isinstance(inputs, dict)
            and raw_audio_item_cache_keys is not None
            and len(raw_audios) == len(audios)
            and not audio_from_video
            else None
        )
        if (
            audio_feature_keys
            and all(audio_feature_keys)
            and hasattr(self, "_cached_audio_features")
        ):
            with self._cached_audio_features.scope(media_owner, audio_feature_keys):
                hf_inputs = self.processor(
                    text=processor_text if use_blueprint else prompt_text,
                    images=images or None,
                    videos=videos or None,
                    audio=audios or None,
                    add_special_tokens=False,
                    return_tensors="pt",
                    **processor_kwargs,
                )
        else:
            processor = self.processor
            if cached_image is not None:
                # Never swap the shared processor, even temporarily. Other requests
                # may be decoding different images on the same worker.
                processor = copy.copy(processor)
                processor.image_processor = _CachedImageProcessor(
                    self.processor.image_processor, cached_image
                )
            hf_inputs = processor(
                text=processor_text if use_blueprint else prompt_text,
                images=images or None,
                videos=videos or None,
                audio=audios or None,
                add_special_tokens=False,
                return_tensors="pt",
                **processor_kwargs,
            )

        if use_blueprint:
            dynamic_ids = hf_inputs["input_ids"][0]
            input_ids = torch.cat(
                [blueprint_ids.to(device=dynamic_ids.device), dynamic_ids], dim=0
            )
            hf_inputs["input_ids"] = input_ids.unsqueeze(0)
            mask = hf_inputs.get("attention_mask")
            if direct_key is not None and mask is not None:
                hf_inputs["attention_mask"] = torch.cat(
                    [mask.new_ones((1, blueprint_ids.numel())), mask], dim=1
                )
            else:
                hf_inputs["attention_mask"] = torch.ones_like(hf_inputs["input_ids"])
        elif blueprint_ids is not None:
            full_ids = hf_inputs["input_ids"][0]
            if (
                int(full_ids.numel()) < int(blueprint_ids.numel())
                or not torch.equal(
                    full_ids[: int(blueprint_ids.numel())].cpu(),
                    blueprint_ids.cpu(),
                )
            ):
                action_spec = payload.request.params.get("action_scoring") or {}
                namespace = action_spec.get("prefix_cache_namespace")
                session_instruction = action_spec.get("session_instruction")
                failed_scope = (
                    namespace.strip()
                    if isinstance(namespace, str)
                    and isinstance(session_instruction, str)
                    and session_instruction
                    else "public-static-system"
                )
                stale_keys = [
                    key
                    for key in self._action_token_blueprints
                    if key[0] == failed_scope
                ]
                for key in stale_keys:
                    self._action_token_blueprints.pop(key, None)
                self._action_token_blueprint_invalid_scopes.add(failed_scope)
                blueprint_status = "validation_failed"
        payload.request.metadata["action_token_blueprint_status"] = (
            blueprint_status
        )

        input_ids = hf_inputs["input_ids"][0]
        request_task = payload.request.metadata.get("task")
        if request_task in {"action_suffix_scoring", "session_reply"}:
            is_action = request_task == "action_suffix_scoring"
            prompt_diagnostics = {
                "event": "action_scoring_prompt_rendered" if is_action else "reply_prompt_rendered",
                "timestamp_unix_ms": round(time.time() * 1000.0),
                "request_id": payload.request_id,
                "session_id": payload.request.metadata.get("session_id"),
                "session_instance_id": payload.request.metadata.get("session_instance_id"),
                "logical_request_id": payload.request.metadata.get("logical_request_id"),
                "prompt_tokens": int(input_ids.numel()),
            }
            if os.environ.get("SGLANG_OMNI_TRACE_PROMPTS") == "1" or os.environ.get("SGLANG_OMNI_ACTION_DEBUG_LOG_FILE"):
                prompt_diagnostics.update(
                    full_prompt=prompt_text, params=payload.request.params,
                    metadata=payload.request.metadata,
                    messages=(payload.request.inputs or {}).get("messages", []),
                )
            if is_action:
                logger.info(
                    "Qwen3-Omni action scoring prompt rendered=%s",
                    {key: value for key, value in prompt_diagnostics.items() if key not in {"full_prompt", "messages", "params", "metadata"}},
                )
                _write_action_prompt_debug_record(prompt_diagnostics)
            else:
                _write_prompt_debug_record(prompt_diagnostics)
        attention_mask = hf_inputs.get("attention_mask")
        if isinstance(attention_mask, torch.Tensor):
            attention_mask = attention_mask[0]
        else:
            attention_mask = torch.ones_like(input_ids)

        try:
            validate_prompt_seq_len(
                input_ids,
                max_seq_len=self.max_seq_len,
                max_new_tokens=payload.request.params.get(
                    "max_new_tokens", DEFAULT_THINKER_MAX_NEW_TOKENS
                ),
                request_id=payload.request_id,
            )
        except ValueError:
            request_inputs = payload.request.inputs
            request_inputs = request_inputs if isinstance(request_inputs, dict) else {}
            diagnostics = {
                "request_id": payload.request_id,
                "prompt_tokens": int(input_ids.numel()),
                "max_seq_len": self.max_seq_len,
                "max_new_tokens": payload.request.params.get(
                    "max_new_tokens", DEFAULT_THINKER_MAX_NEW_TOKENS
                ),
                "full_prompt": prompt_text,
                "messages": request_inputs.get("messages", []),
                "audios": _summarize_prompt_media(request_inputs.get("audios", [])),
                "images": _summarize_prompt_media(request_inputs.get("images", [])),
                "videos": _summarize_prompt_media(request_inputs.get("videos", [])),
                "params": payload.request.params,
                "metadata": payload.request.metadata,
            }
            logger.error(
                "Qwen3-Omni prompt validation failed; full prompt diagnostics=%s",
                json.dumps(diagnostics, ensure_ascii=False, default=str),
                exc_info=True,
            )
            raise

        full_mm_inputs: dict[str, Any] = {
            "image": build_image_mm_inputs(hf_inputs),
            "audio": build_audio_mm_inputs(hf_inputs),
            "video": build_video_mm_inputs(hf_inputs),
        }
        if image_input_key is not None:
            if cached_image is None:
                self._store_image_inputs(image_input_key, hf_inputs)
            _emit_event(
                request_id=payload.request_id,
                stage=None,
                event_name="image_input_cache",
                metadata={
                    "hit": cached_image is not None,
                    "bytes": self._image_input_cache.current_bytes,
                    "evictions": self._image_input_cache.eviction_count,
                },
            )
        if use_audio_in_video is not None:
            full_mm_inputs["video"]["use_audio_in_video"] = bool(use_audio_in_video)

        # Build encoder_inputs with cache_key for efficient caching.
        # Include preprocessing parameters that materially change encoder outputs.
        image_encoder_inputs = {
            **full_mm_inputs["image"],
            **full_mm_inputs["video"],
        }
        effective_video_fps: tuple[float, ...] | None = None
        if sampled_video_fps is not None:
            effective_video_fps = tuple(float(fps) for fps in sampled_video_fps)
        elif resolved_video_fps is not None:
            effective_video_fps = (resolved_video_fps,)

        contextual_video_cache_key = _contextualize_cache_key(
            video_cache_key,
            fps=effective_video_fps,
            max_frames=resolved_video_max_frames,
            min_pixels=resolved_video_min_pixels,
            max_pixels=resolved_video_max_pixels,
            total_pixels=resolved_video_total_pixels,
            seconds_per_chunk=resolved_video_seconds_per_chunk,
        )
        combined_cache_key = _combine_cache_keys(
            image_cache_key, contextual_video_cache_key
        )
        if combined_cache_key:
            image_encoder_inputs["cache_key"] = combined_cache_key

        audio_encoder_inputs = {**full_mm_inputs["audio"]}
        contextualized_audio_cache_key = _contextualize_cache_key(
            raw_audio_cache_key,
            target_sr=audio_target_sr,
        )
        if audio_from_video:
            contextualized_audio_cache_key = _combine_cache_keys(
                contextualized_audio_cache_key,
                _contextualize_cache_key(
                    video_cache_key,
                    extracted_audio=True,
                    target_sr=audio_target_sr,
                ),
            )
        if contextualized_audio_cache_key:
            audio_encoder_inputs["cache_key"] = contextualized_audio_cache_key
        if raw_audio_prefix_cache_keys and not audio_from_video:
            audio_encoder_inputs["audio_prefix_cache_keys"] = [
                _contextualize_cache_key(key, target_sr=audio_target_sr)
                for key in raw_audio_prefix_cache_keys
            ]
            audio_encoder_inputs["audio_item_cache_keys"] = [
                _contextualize_cache_key(key, target_sr=audio_target_sr)
                for key in raw_audio_item_cache_keys
            ]

        encoder_inputs: dict[str, dict[str, Any]] = {}
        image_encoder_inputs = {
            k: v for k, v in image_encoder_inputs.items() if v is not None
        }
        if (
            image_encoder_inputs.get("pixel_values") is not None
            or image_encoder_inputs.get("pixel_values_videos") is not None
        ):
            encoder_inputs["image_encoder"] = image_encoder_inputs
        else:
            encoder_inputs["image_encoder"] = {"_skip": True, "_result": {}}
        if audio_encoder_inputs.get("input_features") is not None:
            encoder_inputs["audio_encoder"] = audio_encoder_inputs
        else:
            encoder_inputs["audio_encoder"] = {"_skip": True, "_result": {}}

        action_cache_metadata = self._action_cache_metadata(
            payload,
            messages_mm=messages_mm,
            audios=audios,
            images=images,
            input_ids=input_ids,
            prompt_text=prompt_text,
            direct_boundary=direct_boundary,
            direct_ids=blueprint_ids if direct_key is not None else None,
        )
        if direct_key is not None and not use_blueprint and action_cache_metadata:
            n = action_cache_metadata["cache_prefix_token_count"]
            if (
                n < input_ids.numel()
                and input_ids[n].item() == self.tokenizer.convert_tokens_to_ids("<|im_start|>")
                and torch.all(attention_mask[:n] == 1)
            ):
                self._direct_action_prefixes.put(direct_key, input_ids[:n].clone())
        return self._finalize_state(
            payload,
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_text=prompt_text,
            full_mm_inputs=full_mm_inputs,
            encoder_inputs=encoder_inputs,
            action_cache_metadata=action_cache_metadata,
        )
# Official OpenAI/Qwen messages may carry multimodal parts in each content list.


_MM_TYPE_ALIASES = {
    "audio": "audio",
    "input_audio": "audio",
    "audio_url": "audio",
    "image": "image",
    "image_url": "image",
    "video": "video",
    "video_url": "video",
}
_MM_PART_TYPES = ("audio", "image", "video")


def _normalize_content_parts(content: Any) -> list[dict[str, Any]] | None:
    """Normalize recognized structured multimodal content to HF parts."""
    if not isinstance(content, list) or not content:
        return None

    parts: list[dict[str, Any]] = []
    for item in content:
        if not isinstance(item, dict):
            return None
        item_type = item.get("type")
        if item_type == "text":
            parts.append({"type": "text", "text": item.get("text", "")})
        elif isinstance(item_type, str) and item_type in _MM_TYPE_ALIASES:
            parts.append({"type": _MM_TYPE_ALIASES[item_type]})
        else:
            return None
    return parts


def _official_normalize_messages(messages: Any) -> list[dict[str, Any]]:
    """Normalize messages without flattening recognized structured content."""
    if not isinstance(messages, list):
        raise ValueError("Preprocessing expects a list of chat messages")

    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each message must be a dict with role/content")
        role = message.get("role", "user")
        content = message.get("content", "")
        parts = _normalize_content_parts(content)
        if parts is not None:
            normalized.append({"role": role, "content": parts})
        elif isinstance(content, str):
            normalized.append({"role": role, "content": content})
        else:
            normalized.append(
                {"role": role, "content": json.dumps(content, ensure_ascii=True)}
            )
    return normalized


def _count_explicit_mm(messages: list[dict[str, Any]]) -> dict[str, int]:
    """Count multimodal parts already positioned by the caller."""
    counts = {part_type: 0 for part_type in _MM_PART_TYPES}
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            item_type = item.get("type") if isinstance(item, dict) else None
            if isinstance(item_type, str) and item_type in counts:
                counts[item_type] += 1
    return counts
