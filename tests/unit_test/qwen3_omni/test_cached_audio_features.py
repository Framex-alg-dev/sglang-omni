# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import torch
from transformers import WhisperFeatureExtractor

from sglang_omni.models.qwen3_omni.components.cached_audio_features import (
    CachedAudioFeatureExtractor,
)


class _PaddedExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, audio, **kwargs):
        lengths = [len(wave) for wave in audio]
        self.calls.append(lengths)
        width = max(lengths)
        return {
            "input_features": np.stack(
                [
                    np.pad(wave, (0, width - length))
                    for wave, length in zip(audio, lengths)
                ]
            ),
            "attention_mask": np.arange(width) < np.array(lengths)[:, None],
        }


def test_suffix_features_match_full_extraction_with_shared_padding():
    extractor = _PaddedExtractor()
    cached = CachedAudioFeatureExtractor(extractor)
    first = [np.arange(4), np.arange(2) + 10]
    with cached.scope("session-a", ["first", "second"]):
        cached(first).pop("attention_mask")

    extended = [*first, np.arange(3) + 20]
    with cached.scope("session-a", ["first", "second", "third"]):
        result = cached(extended)
        repeated = cached(extended)
    expected = _PaddedExtractor()(extended)
    assert extractor.calls == [[4, 2], [3, 4]]
    for name, value in expected.items():
        np.testing.assert_array_equal(result[name], value)
        np.testing.assert_array_equal(repeated[name], value)

    with cached.scope("session-a", ["first", "second", "longer"]):
        longer = [*first, np.arange(5)]
        result = cached(longer)
    assert extractor.calls[-1] == [4, 2, 5]
    np.testing.assert_array_equal(
        result["attention_mask"], _PaddedExtractor()(longer)["attention_mask"]
    )


def test_feature_cache_is_session_scoped_and_released_on_close():
    extractor = _PaddedExtractor()
    cached = CachedAudioFeatureExtractor(extractor)
    audio = [np.arange(3)]
    for session in ("session-a", "session-b"):
        with cached.scope(session, ["first"]):
            cached(audio)
            cached(audio)
    assert extractor.calls == [[3], [3]]

    cached.release_session("session-a")
    for session in ("session-a", "session-b"):
        with cached.scope(session, ["first"]):
            cached(audio)
    assert extractor.calls == [[3], [3], [3]]


class _RecordingWhisper(WhisperFeatureExtractor):
    def __init__(self):
        super().__init__(feature_size=128)
        self.calls = []

    def __call__(self, audio, **kwargs):
        self.calls.append([len(item) for item in audio])
        return super().__call__(audio, **kwargs)


def _wave(length):
    wave = np.linspace(-0.25, 0.25, length, dtype=np.float32)
    wave[-1] = 1.0  # Exercise the last STFT window at the padding boundary.
    return wave


@pytest.mark.parametrize("width", [1599, 1600, 1601])
@pytest.mark.parametrize(
    "padding,normalize,tensors", [(True, False, "pt"), ("longest", True, "np")]
)
def test_whisper_extracts_only_appended_rows(width, padding, normalize, tensors):
    extractor = _RecordingWhisper()
    cached = CachedAudioFeatureExtractor(extractor)
    kwargs = dict(
        sampling_rate=16000,
        padding=padding,
        truncation=False,
        return_attention_mask=True,
        do_normalize=normalize,
        return_tensors=tensors,
    )
    audio = [_wave(width), _wave(799), _wave(width), _wave(801)]
    for size in (1, 2, 4):
        with cached.scope("session", [str(i) for i in range(size)]):
            actual = cached(audio[:size], **kwargs)
            repeated = cached(audio[:size], **kwargs)
        expected = WhisperFeatureExtractor(feature_size=128)(audio[:size], **kwargs)
        for key in ("input_features", "attention_mask"):
            for output in (actual, repeated):
                if tensors == "pt":
                    assert torch.equal(output[key], expected[key])
                else:
                    np.testing.assert_array_equal(output[key], expected[key])
    assert extractor.calls == [[width], [799], [width, 801]]


@pytest.mark.parametrize("truncation", [True, False])
def test_whisper_prefix_invalidated_on_growth_replacement_or_session_change(truncation):
    extractor = _RecordingWhisper()
    cached = CachedAudioFeatureExtractor(extractor)
    kwargs = dict(
        sampling_rate=16000,
        padding=True,
        truncation=truncation,
        max_length=1200 if truncation else None,
        return_attention_mask=True,
        return_tensors="pt",
    )
    waves = {"a": _wave(1601), "b": _wave(799), "c": _wave(1800)}
    requests = [("s", "a"), ("s", "ab"), ("s", "abc"), ("s", "bac"), ("t", "bac")]
    for session, keys in requests:
        audio = [waves[key] for key in keys]
        with cached.scope(session, list(keys)):
            actual = cached(audio, **kwargs)
        expected = WhisperFeatureExtractor(feature_size=128)(audio, **kwargs)
        for key in ("input_features", "attention_mask"):
            assert torch.equal(actual[key], expected[key])
    assert extractor.calls == [
        [1601],
        [799, 1601] if truncation else [799],
        [1601, 799, 1800],
        [799, 1601, 1800],
        [799, 1601, 1800],
    ]
