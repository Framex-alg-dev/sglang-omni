# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)

from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner


def test_audio_prefill_uses_each_padding_id_and_skips_the_cached_prefix():
    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    runner._image_token_id = 45
    runner._video_token_id = 46
    runner._audio_token_id = 47
    runner._embed_tokens = torch.nn.Embedding.from_pretrained(torch.zeros(32, 2))
    audio_embeds = torch.tensor([[11.0, 12], [21, 22], [31, 32], [41, 42]])
    req = SimpleNamespace(
        omni_model_inputs={
            "audio_embeds": audio_embeds,
            "audio_pad_values": [101, 202],
        },
        origin_input_ids=[4, 101, 101, 101, 6, 202],
        _omni_consumed=None,
        inflight_middle_chunks=0,
    )
    batch = SimpleNamespace(
        input_ids=torch.tensor([101, 6, 202]),
        extend_seq_lens_cpu=[3],
        extend_prefix_lens_cpu=[3],
    )

    embeds, _, _ = runner._inject_multimodal_embeds(batch, SimpleNamespace(reqs=[req]))

    torch.testing.assert_close(embeds[[0, 2]], audio_embeds[2:])
    torch.testing.assert_close(embeds[1], torch.zeros(2))


def test_audio_prefill_publishes_embeds_to_sglang_runner() -> None:
    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    input_embeds = torch.ones(3, 4)
    runner._inject_multimodal_embeds = lambda *_args: (input_embeds, None, None)
    forward_batch = SimpleNamespace(input_embeds=None)

    result = runner.custom_prefill_forward(
        forward_batch,
        SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True)),
        [],
    )

    assert result is None
    assert forward_batch.input_embeds is input_embeds


def test_visual_deepstack_prefill_keeps_model_specific_forward() -> None:
    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    input_embeds = torch.ones(3, 4)
    deepstack_embeds = [torch.ones(1, 4)]
    visual_mask = torch.tensor([False, True, False])
    runner._inject_multimodal_embeds = lambda *_args: (
        input_embeds,
        deepstack_embeds,
        visual_mask,
    )
    seen = []
    runner._forward_with_omni_embeds = lambda *args: seen.append(args) or "result"
    forward_batch = SimpleNamespace(input_embeds=None)

    result = runner.custom_prefill_forward(
        forward_batch,
        SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True)),
        [],
    )

    assert result == "result"
    assert forward_batch.input_embeds is None
    assert seen == [
        (forward_batch, input_embeds, deepstack_embeds, visual_mask),
    ]


def test_custom_omni_forward_publishes_sglang_forward_context():
    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    attn_backend = SimpleNamespace(init_forward_metadata=lambda _batch: None)
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=attn_backend)
    )

    seen = []

    def model(**kwargs):
        seen.append(get_forward_context().attn_backend)
        assert kwargs["input_deepstack_embeds"] is None
        return torch.ones(1, 2)

    def logits_processor(input_ids, hidden_states, lm_head, forward_batch):
        seen.append(get_forward_context().attn_backend)
        assert input_ids is forward_batch.input_ids
        assert lm_head == "lm_head"
        return "logits"

    runner._outer_model = SimpleNamespace(
        model=model,
        logits_processor=logits_processor,
        lm_head="lm_head",
    )
    forward_batch = SimpleNamespace(
        positions=torch.tensor([0]),
        mrope_positions=None,
        input_ids=torch.tensor([1]),
    )

    assert not has_forward_context()
    result = runner._forward_with_omni_embeds(
        forward_batch,
        torch.ones(1, 2),
    )

    assert result.logits_output == "logits"
