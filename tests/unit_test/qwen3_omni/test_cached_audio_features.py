import numpy as np
import torch

from sglang_omni.models.qwen3_omni.components.cached_audio_features import (
    CachedAudioFeatureExtractor,
)


class _PaddingAwareExtractor:
    def __init__(self):
        self.calls = []

    def __call__(self, audio, **kwargs):
        self.calls.append([len(item) for item in audio])
        width = max(len(item) for item in audio)
        data = torch.zeros((len(audio), 2, width))
        mask = torch.zeros((len(audio), width), dtype=torch.long)
        for idx, item in enumerate(audio):
            data[idx, 0, : len(item)] = torch.from_numpy(item)
            data[idx, 1, : len(item)] = width
            mask[idx, : len(item)] = 1
        return {"input_features": data, "attention_mask": mask}


def test_reuses_history_features_and_preserves_batch_padding():
    original = _PaddingAwareExtractor()
    cached = CachedAudioFeatureExtractor(original)
    a = np.arange(3, dtype=np.float32)
    b = np.arange(5, dtype=np.float32)
    c = np.arange(4, dtype=np.float32)
    kwargs = {"return_tensors": "pt", "padding": True}

    with cached.scope("session-a", ["a", "b"]):
        cached([a, b], **kwargs)
    with cached.scope("session-a", ["a", "b", "c"]):
        appended = cached([a, b, c], **kwargs)
    expected = _PaddingAwareExtractor()([a, b, c], **kwargs)
    assert original.calls == [[3, 5], [4, 5]]
    for name in expected:
        assert torch.equal(appended[name], expected[name])

    with cached.scope("session-a", ["a", "b", "c"]):
        cached([a, b, c], **kwargs)
    assert len(original.calls) == 2

    with cached.scope("session-b", ["a", "b", "c"]):
        cached([a, b, c], **kwargs)
    assert len(original.calls) == 3

    cached.release_session("session-a")
    with cached.scope("session-a", ["a", "b", "c"]):
        cached([a, b, c], **kwargs)
    assert len(original.calls) == 4


def test_longer_new_audio_reextracts_for_changed_padding():
    original = _PaddingAwareExtractor()
    cached = CachedAudioFeatureExtractor(original)
    a = np.ones(3, dtype=np.float32)
    b = np.ones(6, dtype=np.float32)
    with cached.scope("session", ["a"]):
        cached([a])
    with cached.scope("session", ["a", "b"]):
        result = cached([a, b])
    assert original.calls == [[3], [3, 6]]
    assert result["input_features"].shape == (2, 2, 6)
