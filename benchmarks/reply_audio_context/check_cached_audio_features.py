"""Check incremental CPU audio features against the pinned HF processor."""

import argparse
import time

import numpy as np
import torch
from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
    Qwen3OmniMoeProcessor,
)

from sglang_omni.models.qwen3_omni.components.cached_audio_features import (
    CachedAudioFeatureExtractor,
)


def timed(processor, audios, text, *, owner=None):
    started = time.perf_counter()
    cache = processor.feature_extractor
    if owner is None:
        output = processor(text=text, audio=audios, return_tensors="pt")
    else:
        with cache.scope(owner, [str(idx) for idx in range(len(audios))]):
            output = processor(text=text, audio=audios, return_tensors="pt")
    return output, (time.perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--count", type=int, default=101)
    args = parser.parse_args()
    torch.set_num_threads(8)
    processor = Qwen3OmniMoeProcessor.from_pretrained(
        args.model_path, local_files_only=True
    )
    audios = [
        np.sin(np.arange(16000 * (2 + (idx % 3)), dtype=np.float32) * 0.013)
        for idx in range(args.count)
    ]
    prefix = audios[:-1]
    text_prefix = " ".join([processor.audio_token] * len(prefix))
    text_full = " ".join([processor.audio_token] * len(audios))
    original, baseline_ms = timed(processor, audios, text_full)
    cache = CachedAudioFeatureExtractor(processor.feature_extractor)
    processor.feature_extractor = cache
    _, cold_ms = timed(processor, prefix, text_prefix, owner="sample-session")
    appended, append_ms = timed(processor, audios, text_full, owner="sample-session")
    repeated, repeat_ms = timed(processor, audios, text_full, owner="sample-session")
    for name in ("input_ids", "input_features", "feature_attention_mask"):
        if not torch.equal(original[name], appended[name]):
            raise AssertionError(f"append differs in {name}")
        if not torch.equal(original[name], repeated[name]):
            raise AssertionError(f"repeat differs in {name}")
    print(
        {
            "audio_count": len(audios),
            "audio_seconds": sum(len(item) for item in audios) / 16000,
            "full_ms": round(baseline_ms, 1),
            "prefix_cold_ms": round(cold_ms, 1),
            "append_ms": round(append_ms, 1),
            "repeat_ms": round(repeat_ms, 1),
            "exact_equal": True,
        }
    )


if __name__ == "__main__":
    main()
