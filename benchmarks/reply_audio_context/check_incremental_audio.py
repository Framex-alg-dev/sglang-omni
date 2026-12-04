"""Check that Qwen3-Omni audio tower output is separable by input clip.

Run in an environment with the FP8 model mounted locally. This does not start
the Reply service or modify model weights.
"""

from __future__ import annotations

import argparse

import torch

from sglang_omni.models.qwen3_omni.components.audio_encoder import Qwen3OmniAudioEncoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.manual_seed(12)
    encoder = Qwen3OmniAudioEncoder(args.model, device=args.device).eval()
    features = torch.randn(2, 128, 100)
    mask = torch.ones(2, 100, dtype=torch.bool)
    mask[0, 80:] = False
    with torch.no_grad():
        whole = encoder(input_features=features, feature_attention_mask=mask)
        first = encoder(input_features=features[:1], feature_attention_mask=mask[:1])
        second = encoder(input_features=features[1:], feature_attention_mask=mask[1:])

    stitched = torch.cat([first["audio_embeds"], second["audio_embeds"]], dim=0)
    actual = whole["audio_embeds"]
    lengths = torch.cat([first["audio_output_lengths"], second["audio_output_lengths"]])
    if not torch.equal(lengths.cpu(), whole["audio_output_lengths"].cpu()):
        raise AssertionError("Audio output lengths differ between whole and split calls")
    if actual.shape != stitched.shape:
        raise AssertionError(f"Audio output shapes differ: {actual.shape} vs {stitched.shape}")
    difference = (actual.float() - stitched.float()).abs()
    print(
        f"shape={tuple(actual.shape)} max_abs={difference.max().item():.6f} "
        f"mean_abs={difference.mean().item():.6f}"
    )
    if not torch.allclose(actual.float(), stitched.float(), atol=1e-2, rtol=1e-2):
        raise AssertionError("Split audio encoding differs beyond tolerance")


if __name__ == "__main__":
    main()
