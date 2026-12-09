# SPDX-License-Identifier: Apache-2.0

import numpy as np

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
