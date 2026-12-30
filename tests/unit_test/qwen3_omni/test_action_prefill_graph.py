# SPDX-License-Identifier: Apache-2.0
"""CPU checks for R14 prefill dispatch and the live embedding handoff."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner
from sglang_omni.models.qwen3_omni.components import sglang_thinker


def _request(channel, prefix_hash):
    meta = dict(
        task="action_direct",
        channel=channel,
        r14_scope_digest=f"scope-{channel}",
        session_id="session",
        turn_id="turn",
        logical_request_id="point",
    )
    return NS(
        _omni_data=NS(request=NS(metadata=meta)),
        _omni_action_prefix_hash=prefix_hash,
        _omni_action_prefix_end=26005 if channel == "body" else 2371,
        omni_model_inputs={"model_inputs": {}},
        inflight_middle_chunks=0,
        _omni_consumed=None,
    )


@pytest.fixture
def pair():
    body, face = _request("body", 101), _request("expression", 202)
    schedule = NS(reqs=[body, face], forward_mode=NS(is_extend=lambda: True))
    batch = NS(
        input_ids=torch.arange(127) % 8,
        input_embeds=None,
        mrope_positions=torch.arange(127).repeat(3, 1),
        extend_prefix_lens_cpu=[26038, 2404],
        extend_seq_lens_cpu=[59, 68],
    )
    graph = NS(
        _is_full_backend=True,
        _capture_req_slots=2,
        capture_num_tokens=[125, 127, 129],
        buffer_registry=NS(has_slot={"input_embeds", "mrope_positions"}.__contains__),
        can_run_graph=lambda b: b is batch and b.input_embeds is None,
    )
    runner = ThinkerModelRunner.__new__(ThinkerModelRunner)
    runner._outer_model = NS(_action_prefill_graph=True)
    engine = NS(prefill_cuda_graph_runner=graph, server_args=NS(tp_size=1))
    runner.tp_worker = NS(model_runner=engine)
    runner._image_token_id, runner._video_token_id, runner._audio_token_id = 8, 9, 10
    weights = torch.arange(16, dtype=torch.float32).view(8, 2)
    runner._embed_tokens = torch.nn.Embedding.from_pretrained(weights)
    return NS(
        runner=runner,
        schedule=schedule,
        batch=batch,
        graph=graph,
        engine=engine,
        face=face,
    )


@pytest.mark.parametrize(
    "opt_in,stable,role,enabled",
    [
        ("1", "1", "action-decision", True),
        ("0", "1", "action-decision", False),
        ("1", "0", "action-decision", False),
        ("1", "1", "reply", False),
    ],
)
def test_action_graph_embedding_handoff(
    pair, monkeypatch, opt_in, stable, role, enabled
):
    monkeypatch.setenv("SGLANG_OMNI_ACTION_PREFILL_GRAPH", opt_in)
    monkeypatch.setenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", stable)
    monkeypatch.setenv("SGLANG_OMNI_WARM_ACTION_BATCH", "1")
    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", role)
    inner = Mock(embed_tokens=pair.runner._embed_tokens)
    monkeypatch.setattr(sglang_thinker, "Qwen3MoeLLMModel", lambda **kw: inner)
    monkeypatch.setattr(sglang_thinker, "LogitsProcessor", lambda cfg: Mock())
    outer = sglang_thinker.Qwen3OmniThinkerForCausalLM(NS(tie_word_embeddings=True))
    pair.runner._outer_model = outer
    assert getattr(outer, "is_mrope_enabled", False) is enabled

    batch = pair.batch
    assert pair.runner.custom_prefill_forward(batch, pair.schedule, []) is None
    assert (batch.input_embeds is None) is enabled
    assert hasattr(batch, "_omni_action_embeds") is enabled
    positions = torch.arange(127)
    outer(batch.input_ids, positions, batch, input_embeds=batch.input_embeds)
    passed = inner.call_args.kwargs
    assert passed["positions"] is batch.mrope_positions
    torch.testing.assert_close(
        passed["input_embeds"], inner.embed_tokens(batch.input_ids)
    )

    explicit = torch.zeros(127, 2)
    outer(batch.input_ids, positions, batch, input_embeds=explicit)
    assert inner.call_args.kwargs["input_embeds"] is explicit


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("engine", "prefill_cuda_graph_runner", None),
        ("engine", "server_args", NS(tp_size=2)),
        ("graph", "_is_full_backend", False),
        ("graph", "_capture_req_slots", 4),
        ("graph", "capture_num_tokens", [125, 129]),
        ("graph", "capture_num_tokens", None),
        ("graph", "buffer_registry", None),
        ("graph", "can_run_graph", None),
        ("graph", "buffer_registry", NS(has_slot=lambda k: k != "input_embeds")),
        ("graph", "buffer_registry", NS(has_slot=lambda k: k != "mrope_positions")),
        ("graph", "can_run_graph", lambda _: False),
        ("batch", "mrope_positions", None),
        ("batch", "extend_prefix_lens_cpu", None),
        ("batch", "extend_prefix_lens_cpu", [26038]),
        ("batch", "extend_prefix_lens_cpu", [26038, 0]),
        ("batch", "extend_prefix_lens_cpu", [26004, 2404]),
        ("batch", "extend_prefix_lens_cpu", [26038, 2370]),
        ("schedule", "is_prefill_only", True),
        ("face", "_omni_action_prefix_hash", None),
        ("face", "_omni_action_prefix_end", None),
        ("face", "inflight_middle_chunks", 1),
        ("face", "_omni_data", None),
    ],
)
def test_ineligible_pair_keeps_eager_embeddings(pair, target, field, value):
    setattr(getattr(pair, target), field, value)
    assert pair.runner.custom_prefill_forward(pair.batch, pair.schedule, []) is None
    assert not hasattr(pair.batch, "_omni_action_embeds")
    expected = pair.runner._embed_tokens(pair.batch.input_ids)
    torch.testing.assert_close(pair.batch.input_embeds, expected)


@pytest.mark.parametrize(
    "field,value",
    [
        ("task", "turn_router"),
        ("channel", "body"),
        ("r14_scope_digest", ""),
        ("session_id", "another-session"),
        ("turn_id", "another-turn"),
        ("logical_request_id", "another-point"),
        ("logical_request_id", None),
    ],
)
def test_only_one_r14_decision_can_replay(pair, field, value):
    pair.face._omni_data.request.metadata[field] = value
    assert not pair.runner._can_replay_action_pair(pair.batch, pair.schedule)


def test_pair_requires_body_then_expression(pair):
    pair.schedule.reqs.reverse()
    assert not pair.runner._can_replay_action_pair(pair.batch, pair.schedule)
    pair.schedule.reqs.pop(0)
    assert not pair.runner._can_replay_action_pair(pair.batch, pair.schedule)


def test_non_extend_skips_embedding_injection(pair):
    pair.schedule.forward_mode.is_extend = lambda: False
    assert pair.runner.custom_prefill_forward(pair.batch, pair.schedule, []) is None
    assert pair.batch.input_embeds is None
    assert not hasattr(pair.batch, "_omni_action_embeds")
    assert pair.face.omni_model_inputs == {"model_inputs": {}}


def test_media_keeps_actual_image_embedding_on_eager_path(pair):
    image = torch.tensor([[99.0, 100.0]])
    pair.face.omni_model_inputs["image_embeds"] = image
    pair.batch.input_ids[59] = pair.runner._image_token_id
    assert pair.runner.custom_prefill_forward(pair.batch, pair.schedule, []) is None
    assert not hasattr(pair.batch, "_omni_action_embeds")
    torch.testing.assert_close(pair.batch.input_embeds[59], image[0])


def test_absent_omni_inputs_do_not_bypass_pair_guard(pair):
    for req in pair.schedule.reqs:
        req.omni_model_inputs = None
    pair.runner.custom_prefill_forward(pair.batch, pair.schedule, [])
    assert not hasattr(pair.batch, "_omni_action_embeds")
    assert not pair.graph.can_run_graph(pair.batch)
    expected = pair.runner._embed_tokens(pair.batch.input_ids)
    torch.testing.assert_close(pair.batch.input_embeds, expected)


def test_disabled_mode_leaves_plain_text_dispatch_unchanged(pair):
    pair.runner._outer_model._action_prefill_graph = False
    for req in pair.schedule.reqs:
        req.omni_model_inputs = None
    pair.runner.custom_prefill_forward(pair.batch, pair.schedule, [])
    assert pair.batch.input_embeds is None
    assert not hasattr(pair.batch, "_omni_action_embeds")
