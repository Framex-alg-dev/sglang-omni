# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)

from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner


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


def test_audio_prefix_and_partial_chunks_match_uncached_forward():
    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    runner._embed_tokens = torch.nn.Embedding(32, 1)
    runner._audio_token_id, runner._image_token_id, runner._video_token_id = 8, 9, 10
    for history, current, pads in [(41, 42, [41, 42]), (41, 41, None), (8, 8, None)]:
        ids = [1, history, history, 2, current, current, 3]
        inputs = {"audio_embeds": torch.tensor([[11.], [12.], [21.], [22.]])}
        if pads:
            inputs["audio_pad_values"] = pads
        else:
            inputs["pad_values"] = {"audio": history}
        def inject(start, stop, consumed=None):
            req = SimpleNamespace(origin_input_ids=ids, omni_model_inputs=inputs,
                                  _omni_consumed=consumed, inflight_middle_chunks=1)
            batch = SimpleNamespace(input_ids=torch.tensor(ids[start:stop]),
                                    extend_seq_lens_cpu=[stop-start],
                                    extend_prefix_lens_cpu=[start])
            out, _, _ = runner._inject_multimodal_embeds(batch, SimpleNamespace(reqs=[req]))
            return out, req._omni_consumed

        full, _ = inject(0, len(ids))
        assert full[[1, 2, 4, 5], 0].tolist() == [11, 12, 21, 22]
        for start in (2, 4, 5):
            suffix, _ = inject(start, len(ids))
            torch.testing.assert_close(suffix, full[start:])
        first, consumed = inject(2, 5)
        last, _ = inject(5, len(ids), consumed)
        torch.testing.assert_close(torch.cat([first, last]), full[2:])
