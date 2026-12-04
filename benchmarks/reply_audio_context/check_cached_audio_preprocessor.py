"""Compare full Qwen3-Omni CPU preprocessing with append-only audio reuse."""

import argparse
import asyncio
import base64
import io
import time
import wave

import numpy as np
import torch

from sglang_omni.models.qwen3_omni.components.cached_audio_features import (
    CachedAudioFeatureExtractor,
)
from sglang_omni.models.qwen3_omni.components.preprocessor import (
    Qwen3OmniPreprocessor,
)
from sglang_omni.models.qwen3_omni.payload_types import Qwen3OmniPipelineState
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.utils.prepared_media_cache import PreparedMediaCache


def make_wav(idx):
    samples = 16000 * (2 + idx % 3)
    pcm = (np.sin(np.arange(samples) * 0.015) * 12000).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16000)
        file.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(output.getvalue()).decode()


async def process(pre, audios, owner):
    messages = [
        {"role": "user" if idx % 2 == 0 else "assistant", "content": [{"type": "audio"}]}
        for idx in range(len(audios))
    ]
    payload = StagePayload(
        request_id=f"{owner}-{len(audios)}",
        request=OmniRequest(
            inputs={"messages": messages, "audios": audios},
            params={"max_new_tokens": 48},
            metadata={"session_instance_id": owner, "task": "session_reply"},
        ),
        data={},
    )
    start = time.perf_counter()
    result = await pre(payload)
    return Qwen3OmniPipelineState.from_dict(result.data), (time.perf_counter() - start) * 1000


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--count", type=int, default=101)
    args = parser.parse_args()
    torch.set_num_threads(8)
    pre = Qwen3OmniPreprocessor(args.model_path, max_seq_len=60000)
    audios = [make_wav(idx) for idx in range(args.count)]

    feature_cache = pre._cached_audio_features
    media_cache = pre._decoded_audio_cache
    pre.processor.feature_extractor = feature_cache._extractor
    del pre._cached_audio_features
    del pre._decoded_audio_cache
    original, baseline_ms = await process(pre, audios, "baseline")

    pre._cached_audio_features = feature_cache
    pre._decoded_audio_cache = media_cache
    pre.processor.feature_extractor = feature_cache
    _, cold_ms = await process(pre, audios[:-1], "incremental")
    appended, append_ms = await process(pre, audios, "incremental")
    repeated, repeat_ms = await process(pre, audios, "incremental")
    for name in ("input_ids",):
        if not torch.equal(original.prompt[name], appended.prompt[name]):
            raise AssertionError(f"append differs in {name}")
        if not torch.equal(original.prompt[name], repeated.prompt[name]):
            raise AssertionError(f"repeat differs in {name}")
    for name in ("input_features", "feature_attention_mask"):
        expected = original.encoder_inputs["audio_encoder"][name]
        for variant in (appended, repeated):
            if not torch.equal(expected, variant.encoder_inputs["audio_encoder"][name]):
                raise AssertionError(f"incremental differs in {name}")
    print({
        "count": len(audios),
        "audio_seconds": sum(2 + idx % 3 for idx in range(args.count)),
        "full_ms": round(baseline_ms, 1),
        "prefix_cold_ms": round(cold_ms, 1),
        "append_ms": round(append_ms, 1),
        "repeat_ms": round(repeat_ms, 1),
        "exact_equal": True,
    })


if __name__ == "__main__":
    asyncio.run(main())
