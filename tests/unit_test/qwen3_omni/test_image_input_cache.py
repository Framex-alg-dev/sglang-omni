# SPDX-License-Identifier: Apache-2.0
"""Exercise the single-image fast path without a model download or a GPU."""

from __future__ import annotations

import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from sglang_omni.models.qwen3_omni.components import preprocessor as pp
from sglang_omni.proto import OmniRequest, StagePayload

pytestmark = pytest.mark.asyncio
_CACHE_MB = "SGLANG_OMNI_QWEN3_IMAGE_CACHE_MB"


def _png(red=12, size=(3, 2)):
    buf = BytesIO()
    Image.new("RGB", size, (red, 34, 56)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class _Images:
    merge_size = 1
    scale = 1
    calls = 0

    def to_json_string(self):
        return json.dumps({"scale": self.scale, "merge_size": self.merge_size})

    def __call__(self, images, **kwargs):
        self.calls += 1
        pixels = [torch.tensor(list(im.tobytes())).reshape(-1, 3) for im in images]
        return {
            "pixel_values": torch.cat(pixels).float() * self.scale,
            "image_grid_thw": torch.tensor([[1, im.height, im.width] for im in images]),
        }


class _Processor:
    tokenizer = SimpleNamespace(chat_template="test")
    chat_template = "test"

    def __init__(self):
        self.image_processor = _Images()

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"][-1]["text"]

    def __call__(self, text, images, **kwargs):
        features = self.image_processor(images=images, return_tensors="pt")
        count = int(features["image_grid_thw"].prod(-1).sum())
        ids = torch.tensor([[99] * count + list(map(ord, text))])
        return {**features, "input_ids": ids, "attention_mask": torch.ones_like(ids)}


@pytest.fixture
def make_pre(monkeypatch, tmp_path):
    monkeypatch.delenv(_CACHE_MB, raising=False)
    monkeypatch.setattr(
        pp.Qwen3OmniMoeProcessor, "from_pretrained", lambda *a, **kw: _Processor()
    )
    monkeypatch.setattr(pp, "ensure_chat_template", lambda *a, **kw: None)
    return lambda: pp.Qwen3OmniPreprocessor(str(tmp_path), max_seq_len=64)


async def _run(pre, image, text="Q", *, request_id="req", **metadata):
    metadata.setdefault("session_instance_id", "default")
    inputs = {
        "messages": [{"role": "user", "content": text}],
        "images": image if isinstance(image, list) else [image],
    }
    req = OmniRequest(inputs, params={"max_new_tokens": 2}, metadata=metadata)
    data = (await pre(StagePayload(request_id, req, {}))).data
    return data["encoder_inputs"]["image_encoder"], data["prompt"]


async def test_reuse_only_image_features_and_isolate_mutations(make_pre, monkeypatch):
    pre = make_pre()
    src = _png()
    key = pp.compute_image_cache_key([src]) + "|owner=default"

    async def no_decode(*args, **kwargs):
        pytest.fail("cache hit decoded the image again")

    for question in ["A", "BC", "D"]:
        features, prompt = await _run(pre, src, question)
        monkeypatch.setattr(pp, "ensure_image_list_async", no_decode)
        expected = [99] * 6 + list(map(ord, question))
        assert prompt["input_ids"].tolist() == expected
        assert prompt["attention_mask"].tolist() == [1] * len(expected)
        assert features["pixel_values"].tolist() == [[12, 34, 56]] * 6
        assert features["image_grid_thw"].tolist() == [[1, 2, 3]]
        assert features["cache_key"] == key
        features["pixel_values"].zero_()
        features["image_grid_thw"].zero_()
    with pytest.raises(ValueError, match="longer than"):
        await _run(pre, src, "x" * 64)
    assert pre.processor.image_processor.calls == 1


async def test_image_session_and_processor_config_are_isolated(make_pre):
    pre = make_pre()
    src = _png()
    await _run(pre, src, session_instance_id="a")
    await _run(pre, src, session_instance_id="b")
    await _run(pre, src, session_instance_id="a")
    assert pre.processor.image_processor.calls == 2
    other, _ = await _run(pre, _png(42, (2, 1)), session_instance_id="a")
    assert other["pixel_values"].tolist() == [[42, 34, 56]] * 2
    assert other["image_grid_thw"].tolist() == [[1, 1, 2]]
    pre.processor.image_processor.scale = 2
    changed, _ = await _run(pre, src, session_instance_id="a")
    assert changed["pixel_values"].tolist() == [[24, 68, 112]] * 6
    assert pre.processor.image_processor.calls == 4


async def test_byte_limit_lru_and_oversized_entry(make_pre):
    pre = make_pre()
    cache = pre._image_input_cache
    a, b, c = _png(1), _png(2), _png(3)
    await _run(pre, a)
    entry_bytes = cache.current_bytes
    assert entry_bytes == 6 * 3 * 4 + 3 * 8
    cache.max_bytes = 2 * entry_bytes
    for src in (b, a, c, a, b):
        await _run(pre, src)
    assert pre.processor.image_processor.calls == 4
    assert cache.eviction_count == 2
    for _ in range(2):
        await _run(pre, _png(size=(6, 4)))
    assert pre.processor.image_processor.calls == 6
    assert cache.current_bytes == cache.max_bytes


async def test_disable_and_bypass_noneligible_inputs(make_pre, monkeypatch):
    src = _png()
    pre = make_pre()
    await _run(pre, src)
    for _ in range(2):
        await _run(pre, [src, src])
        await _run(pre, src, task="action_suffix_scoring")
    assert pre.processor.image_processor.calls == 5
    monkeypatch.setenv(_CACHE_MB, "0")
    disabled = make_pre()
    await _run(disabled, src)
    await _run(disabled, src)
    assert disabled.processor.image_processor.calls == 2


async def test_release_owner_and_bypass_unscoped_requests(make_pre):
    pre = make_pre()
    src = _png()
    for rid in ("first", "second"):
        await _run(pre, src, request_id=rid, session_instance_id=None)
    assert pre._image_input_cache.current_bytes == 0
    await _run(pre, src, request_id="one", session_instance_id="owner")
    await _run(pre, src, request_id="two", session_instance_id="owner")
    assert pre.processor.image_processor.calls == 3
    assert pre._image_input_cache.current_bytes > 0
    pre.release_session("owner")
    assert pre._image_input_cache.current_bytes == 0
    await _run(pre, src, session_instance_id="owner")
    assert pre.processor.image_processor.calls == 4
    assert pre._image_input_cache.current_bytes == 0


async def test_explicit_media_owner_takes_precedence(make_pre):
    pre = make_pre()
    src = _png()
    for owner in ("turn-1", "turn-2", "turn-1"):
        await _run(pre, src, media_cache_owner=owner)
    assert pre.processor.image_processor.calls == 2
