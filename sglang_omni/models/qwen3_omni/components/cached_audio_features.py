# SPDX-License-Identifier: Apache-2.0
"""Session-scoped reuse of Qwen3-Omni CPU audio feature prefixes.

The HF processor calls its feature extractor on the complete audio list on
every turn. Keep one batched prefix per session and pad the appended rows to
the same longest waveform. This preserves the original batch input while
avoiding per-row copies on the first request.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch
from transformers import WhisperFeatureExtractor


class CachedAudioFeatureExtractor:
    def __init__(
        self,
        extractor: Any,
        *,
        max_bytes: int = 384 << 20,
        ttl_seconds: float = 900,
    ) -> None:
        self._extractor = extractor
        self._fixed_padding = (
            isinstance(extractor, WhisperFeatureExtractor) and extractor.dither == 0
        )
        self._max_bytes = max_bytes
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[
            tuple[str, str],
            tuple[tuple[str, ...], int, dict[str, Any], int, float],
        ] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self._scope: contextvars.ContextVar[tuple[str, tuple[str, ...]] | None] = (
            contextvars.ContextVar("qwen3_audio_feature_scope", default=None)
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._extractor, name)

    @contextmanager
    def scope(self, owner: str, item_keys: list[str]) -> Iterator[None]:
        token = self._scope.set((owner, tuple(item_keys)))
        try:
            yield
        finally:
            self._scope.reset(token)

    def release_session(self, owner: str) -> None:
        with self._lock:
            for key in list(self._entries):
                if key[0] == owner:
                    self._remove(key)

    def _remove(self, key: tuple) -> None:
        row = self._entries.pop(key, None)
        if row is not None:
            self._bytes -= row[3]

    def _get(
        self, key: tuple[str, str]
    ) -> tuple[tuple[str, ...], int, dict[str, Any]] | None:
        with self._lock:
            row = self._entries.get(key)
            if row is None:
                return None
            if row[4] <= time.monotonic():
                self._remove(key)
                return None
            self._entries.move_to_end(key)
            return row[0], row[1], row[2]

    def _put(
        self,
        key: tuple[str, str],
        item_keys: tuple[str, ...],
        max_length: int,
        value: dict[str, Any],
    ) -> None:
        size = sum(
            int(
                item.nbytes
                if isinstance(item, np.ndarray)
                else item.numel() * item.element_size()
            )
            for item in value.values()
        )
        if size > self._max_bytes:
            return
        with self._lock:
            self._remove(key)
            self._entries[key] = (
                item_keys,
                max_length,
                value,
                size,
                time.monotonic() + self._ttl_seconds,
            )
            self._bytes += size
            while self._bytes > self._max_bytes:
                self._remove(next(iter(self._entries)))

    def __call__(self, audio: Any, **kwargs: Any) -> Any:
        scope = self._scope.get()
        if (
            scope is None
            or not isinstance(audio, (list, tuple))
            or len(audio) != len(scope[1])
            or not audio
        ):
            return self._extractor(audio, **kwargs)
        owner, item_keys = scope
        if not all(isinstance(item, np.ndarray) and item.ndim == 1 for item in audio):
            return self._extractor(audio, **kwargs)

        # HF padding=True pads every waveform to the longest one before mel
        # extraction. A different maximum can change edge features, so it is
        # part of the key and requires a fresh extraction.
        lengths = [len(item) for item in audio]
        max_length = max(lengths)
        key = (owner, repr(sorted(kwargs.items())))
        cached = self._get(key)
        if cached is not None:
            previous_keys, previous_max, previous_data = cached
            if previous_max == max_length and item_keys == previous_keys:
                # The HF processor pops and renames attention_mask, so return
                # a new mapping while retaining the cached tensors.
                return dict(previous_data)
            prefix_len = len(previous_keys)
            if (
                previous_max == max_length
                and prefix_len < len(item_keys)
                and item_keys[:prefix_len] == previous_keys
            ):
                suffix = list(audio[prefix_len:])
                num_new = len(suffix)
                if (
                    self._fixed_padding
                    and kwargs.get("padding") in (True, "longest")
                    and kwargs.get("truncation") is False
                    and kwargs.get("max_length") is None
                ):
                    # Let Whisper pad the raw suffix to the original batch width
                    # before STFT. Manually padding would mark silence as valid.
                    kwargs = dict(kwargs, padding="max_length", max_length=previous_max)
                else:
                    # Preserve the extractor's own padding and truncation rules.
                    longest_idx = lengths.index(max_length)
                    if longest_idx < prefix_len:
                        suffix.append(audio[longest_idx])
                extracted = self._extractor(suffix, **kwargs)
                if set(extracted) == {"input_features", "attention_mask"}:
                    combined = {
                        name: (
                            torch.cat([previous_data[name], values[:num_new]], dim=0)
                            if isinstance(values, torch.Tensor)
                            else np.concatenate(
                                [previous_data[name], values[:num_new]], axis=0
                            )
                        )
                        for name, values in extracted.items()
                    }
                    self._put(key, item_keys, max_length, combined)
                    return dict(combined)

        extracted = self._extractor(audio, **kwargs)
        if set(extracted) == {"input_features", "attention_mask"}:
            self._put(key, item_keys, max_length, dict(extracted))
        return extracted
