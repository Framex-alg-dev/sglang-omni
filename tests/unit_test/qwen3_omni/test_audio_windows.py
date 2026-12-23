# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.qwen3_omni.components import audio_encoder as ae


@pytest.mark.parametrize(
    "lengths",
    [[1], [99], [100], [101], [400], [401], [50, 301, 101], [295, 132, 506]],
)
def test_precomputed_windows_match_transformers(lengths):
    tower = SimpleNamespace(n_window=50, n_window_infer=400)
    counts = torch.tensor(lengths)
    features = torch.arange(8 * sum(lengths), dtype=torch.float32).view(8, -1)
    hf = ae.hf_modeling
    padded, chunks = hf.chunk_and_pad_features(features, counts, tower.n_window)
    expected = hf.get_audio_cu_seqlens(
        chunks, counts, tower.n_window_infer, tower.n_window
    )
    windows = ae._prepare_audio_windows(tower, features, counts.int())
    assert torch.equal(windows["padded_feature"], padded)
    assert torch.equal(windows["chunk_lengths"], chunks)
    assert torch.equal(windows["valid_indices"], hf.get_valid_indices(chunks))
    assert torch.equal(windows["cu_seqlens"], expected)
    assert windows["cu_seqlens"].dtype == torch.int32


class _RecordingTower(torch.nn.Module):
    dtype = torch.float32
    n_window = 50
    n_window_infer = 400

    def __init__(self, attention):
        super().__init__()
        self.config = SimpleNamespace(_attn_implementation=attention)

    def forward(self, features, feature_lens, **kwargs):
        self.windows = kwargs
        self.counts = feature_lens
        return SimpleNamespace(last_hidden_state=features.T)


def _make_encoder(device, attention):
    encoder = ae.Qwen3OmniAudioEncoder.__new__(ae.Qwen3OmniAudioEncoder)
    torch.nn.Module.__init__(encoder)
    encoder._device = torch.device(device)
    encoder.audio_tower = _RecordingTower(attention)
    encoder._downsample_lengths = ae.hf_modeling._get_feat_extract_output_lengths
    return encoder


def test_cpu_path_keeps_original_tower_arguments():
    encoder = _make_encoder("cpu", "eager")
    out = encoder(input_features=torch.zeros(8, 20), audio_feature_lengths=torch.tensor([20]))
    assert not encoder.audio_tower.windows
    assert out["audio_feature_lengths"].tolist() == [20]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("attention", ["sdpa", "eager", "flash_attention_2"])
@pytest.mark.parametrize("inputs_on_cuda", [False, True])
def test_cuda_attention_window_devices(attention, inputs_on_cuda):
    encoder = _make_encoder("cuda", attention)
    device = "cuda" if inputs_on_cuda else "cpu"
    x = torch.randn(2, 8, 403, device=device)
    lengths = torch.tensor([403, 100], device=device)
    mask = torch.arange(403, device=device)[None, :] < lengths[:, None]
    out = encoder(input_features=x, feature_attention_mask=mask)
    windows = encoder.audio_tower.windows
    assert encoder.audio_tower.counts.is_cuda
    assert out["audio_embeds"].is_cuda
    assert out["audio_feature_lengths"].tolist() == [403, 100]
    assert out["audio_output_lengths"].tolist() == [53, 13]
    if attention == "flash_attention_2":
        assert not windows
    else:
        assert windows["cu_seqlens"].device.type == "cpu"
        assert windows["cu_seqlens"].tolist() == [0, 52, 53, 66]
        assert windows["valid_indices"].is_cuda
        assert windows["padded_feature"].is_cuda


def test_missing_lengths_rejected():
    encoder = _make_encoder("cpu", "eager")
    with pytest.raises(ValueError, match="audio_feature_lengths"):
        encoder(input_features=torch.zeros(8, 20))
