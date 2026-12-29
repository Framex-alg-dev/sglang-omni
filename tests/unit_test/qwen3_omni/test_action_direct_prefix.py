# SPDX-License-Identifier: Apache-2.0
"""Exercise the direct Action system boundary without loading model weights."""

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.qwen3_omni.components import preprocessor as pp
from sglang_omni.proto import OmniRequest, StagePayload

pytestmark = pytest.mark.asyncio
_START = "<|im_start|>"


class _Processor:
    chat_template = "test"

    def __init__(self):
        marker = SimpleNamespace(
            content=_START, special=True, lstrip=False, single_word=False
        )
        self.tokenizer = SimpleNamespace(
            is_fast=True,
            convert_tokens_to_ids=lambda s: 1 if s == _START else None,
            added_tokens_decoder={1: marker},
        )
        self.calls = []
        self.bad_boundary = False

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        text = "".join(
            f"{_START}{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
        )
        return text + (f"{_START}assistant\n" if add_generation_prompt else "")

    def __call__(self, *, text, **kwargs):
        self.calls.append(text)
        ids = torch.tensor([list(map(ord, text.replace(_START, "\x01")))])
        if self.bad_boundary and text.endswith("<|im_end|>\n"):
            ids[0, 0] = 0
        mask = torch.ones_like(ids)
        mask[ids == ord("!")] = 0
        return {"input_ids": ids, "attention_mask": mask}


@pytest.fixture
def pre(monkeypatch, tmp_path):
    monkeypatch.setenv("SGLANG_OMNI_SCOPED_RADIX_CACHE", "1")
    monkeypatch.setattr(
        pp.Qwen3OmniMoeProcessor, "from_pretrained", lambda *a, **kw: _Processor()
    )
    monkeypatch.setattr(pp, "ensure_chat_template", lambda *a, **kw: None)
    return pp.Qwen3OmniPreprocessor(str(tmp_path))


async def _run(pre, *, system="catalog", user="hi", owner="a", **metadata):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    meta = {"task": "action_direct", "channel": "body", "session_instance_id": owner}
    req = OmniRequest(
        {"messages": messages},
        params={"max_new_tokens": 2},
        metadata={**meta, **metadata},
    )
    output = await pre(StagePayload("req-" + owner, req, {}))
    return output.data["prompt"], req.metadata["action_token_blueprint_status"]


async def test_hit_keeps_dynamic_mask_and_scope_private(pre):
    first, status = await _run(pre)
    assert status == "miss"
    assert len(pre.processor.calls) == 2
    n = first["action_scoring_cache"]["cache_prefix_token_count"]
    first["input_ids"].zero_()
    hit, status = await _run(pre, owner="b", user="新的内容!\n👋")
    assert status == "hit"
    assert len(pre.processor.calls) == 3
    assert pre.processor.calls[-1].startswith(_START + "user\n")
    assert "catalog" not in pre.processor.calls[-1]
    expected = _Processor()(text=hit["prompt_text"])
    for key in ("input_ids", "attention_mask"):
        assert torch.equal(hit[key], expected[key][0])
    scope = hit["action_scoring_cache"]
    assert scope["public_prefix_token_count"] == n
    assert scope["scope_session"] == hit["cache_owner"] == "b"
    assert scope["scope_request"] == "req-b"


@pytest.mark.parametrize(
    "change",
    [
        {"system": "new catalog"},
        {"channel": "expression"},
        {"r14_scope_digest": "new-release"},
    ],
)
async def test_changed_prefix_or_scope_requires_full_validation(pre, change):
    await _run(pre)
    assert (await _run(pre, **change))[1] == "miss"
    assert (await _run(pre, **change))[1] == "hit"


@pytest.mark.parametrize(
    "change",
    [
        {"system": "[SESSION_CONTEXT]\nprivate"},
        {"system": "contains <|audio_pad|>"},
        {"task": "session_reply"},
    ],
)
async def test_bypass_private_or_unsupported_prefix(pre, change):
    for _ in range(2):
        assert (await _run(pre, **change))[1] == "disabled"
    assert pre._direct_action_prefixes.current_bytes == 0


async def test_unsafe_marker_does_not_reuse_warm_prefix(pre):
    await _run(pre)
    pre.tokenizer.added_tokens_decoder[1].lstrip = True
    assert (await _run(pre))[1] == "disabled"
    assert len(pre.processor.calls) == 4


async def test_failed_boundary_never_populates_cache(pre):
    pre.processor.bad_boundary = True
    for _ in range(2):
        prompt, status = await _run(pre)
        assert status != "hit"
        assert "action_scoring_cache" not in prompt
    assert pre._direct_action_prefixes.current_bytes == 0


async def test_context_limit_includes_cached_system(pre):
    prompt, _ = await _run(pre)
    pre.max_seq_len = prompt["input_ids"].numel()
    with pytest.raises(ValueError, match="context length"):
        await _run(pre, user="longer")


async def test_stable_pair_hint_tracks_only_verified_r14_system_tokens(pre, monkeypatch):
    from sglang_omni.models.qwen3_omni.request_builders import (
        build_sglang_thinker_request,
    )

    def build(prompt):
        return build_sglang_thinker_request(
            SimpleNamespace(prompt=prompt, thinker_inputs={}),
            params={"max_new_tokens": 2},
            tokenizer=pre.tokenizer,
            vocab_size=65536,
            request_id="test",
        ).req

    monkeypatch.delenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", raising=False)
    prompt, _ = await _run(pre, r14_scope_digest="release")
    original = build(prompt)
    assert not hasattr(original, "_omni_action_prefix_hash")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", "1")
    first = build(prompt)
    assert first.extra_key == original.extra_key
    assert first._omni_action_prefix_end == prompt["action_scoring_cache"]["public_prefix_token_count"]
    user, _ = await _run(pre, user="other", r14_scope_digest="release")
    persona, _ = await _run(pre, system="persona", r14_scope_digest="release")
    assert build(user)._omni_action_prefix_hash == first._omni_action_prefix_hash
    assert build(persona)._omni_action_prefix_hash != first._omni_action_prefix_hash
    legacy, _ = await _run(pre)
    assert not hasattr(build(legacy), "_omni_action_prefix_hash")
