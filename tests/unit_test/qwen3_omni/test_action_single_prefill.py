# SPDX-License-Identifier: Apache-2.0
"""First private text suffixes may reuse a public R14 prefix, one row at a time."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.model_runner.thinker_model_runner import ThinkerModelRunner


def _case(monkeypatch, channel="body", *, enabled="1", base=True):
    flag = "SGLANG_OMNI_ACTION_SINGLE_PREFILL_GRAPH"
    if enabled is None:
        monkeypatch.delenv(flag, raising=False)
    else:
        monkeypatch.setenv(flag, enabled)
    public, suffix = (26005, 92) if channel == "body" else (2371, 101)
    req = NS(
        _omni_data=NS(
            request=NS(
                metadata=dict(
                    task="action_direct",
                    session_id="new",
                    turn_id="initial",
                    logical_request_id="decision",
                    channel=channel,
                    r14_scope_digest="r14-" + channel,
                )
            )
        ),
        _omni_action_prefix_hash=123,
        _omni_action_prefix_end=public,
        omni_model_inputs={"model_inputs": {}},
        _omni_consumed=None,
        inflight_middle_chunks=0,
    )
    batch = NS(
        input_ids=torch.arange(suffix) % 8,
        input_embeds=None,
        mrope_positions=(public + torch.arange(suffix)).repeat(3, 1),
        extend_prefix_lens_cpu=[public],
        extend_seq_lens_cpu=[suffix],
    )
    graph = NS(
        _capture_req_slots=2,
        _is_full_backend=True,
        capture_num_tokens=[92, 93, 101, 102, 127],
        buffer_registry=NS(has_slot={"input_embeds", "mrope_positions"}.__contains__),
        can_run_graph=Mock(return_value=True),
    )
    tokens = torch.nn.Embedding.from_pretrained(torch.arange(16.0).reshape(8, 2))
    outer = NS(_action_prefill_graph=base, model=NS(embed_tokens=tokens))
    cfg = NS(image_token_id=8, video_token_id=9, audio_token_id=10)
    engine = NS(
        server_args=NS(tp_size=1),
        prefill_cuda_graph_runner=graph,
        model=NS(thinker=outer),
        model_config=NS(hf_config=NS(thinker_config=cfg)),
    )
    runner = ThinkerModelRunner(NS(gpu_id=0, model_runner=engine), None)
    schedule = NS(reqs=[req], forward_mode=NS(is_extend=lambda: True))
    return NS(runner=runner, schedule=schedule, batch=batch, graph=graph, req=req)


def _check(case, *, replay):
    batch = case.batch
    assert case.runner.custom_prefill_forward(batch, case.schedule, []) is None
    assert (batch.input_embeds is None) is replay
    assert hasattr(batch, "_omni_action_embeds") is replay
    actual = batch._omni_action_embeds if replay else batch.input_embeds
    torch.testing.assert_close(actual, case.runner._embed_tokens(batch.input_ids))


@pytest.mark.parametrize("channel", ["body", "expression"])
def test_exact_public_prefix_uses_live_single_row(monkeypatch, channel):
    case = _case(monkeypatch, channel)
    monkeypatch.delenv("SGLANG_OMNI_ACTION_SINGLE_PREFILL_GRAPH")
    assert not case.runner._can_replay_action_pair(case.batch, case.schedule)
    _check(case, replay=True)
    case.graph.can_run_graph.assert_called_once_with(case.batch)


@pytest.mark.parametrize("flag,base", [(None, True), ("0", True), ("1", False)])
def test_single_row_needs_both_flags_at_startup(monkeypatch, flag, base):
    case = _case(monkeypatch, enabled=flag, base=base)
    monkeypatch.setenv("SGLANG_OMNI_ACTION_SINGLE_PREFILL_GRAPH", "1")
    _check(case, replay=False)
    case.graph.can_run_graph.assert_not_called()


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("req", "_omni_action_prefix_end", None),
        ("req", "_omni_action_prefix_hash", None),
        ("req", "inflight_middle_chunks", 1),
        ("req", "omni_model_inputs", None),
        ("req", "omni_model_inputs", {"model_inputs": {"media": True}}),
        ("batch", "extend_prefix_lens_cpu", [0]),
        ("batch", "extend_prefix_lens_cpu", [26004]),
        ("batch", "extend_prefix_lens_cpu", [26006]),
        ("batch", "extend_prefix_lens_cpu", [26005, 2371]),
        ("batch", "extend_seq_lens_cpu", [91]),
        ("batch", "mrope_positions", None),
        ("graph", "capture_num_tokens", [93, 101]),
        ("graph", "_capture_req_slots", 1),
        ("graph", "buffer_registry", None),
        ("graph", "can_run_graph", lambda _: False),
        ("schedule", "is_prefill_only", True),
    ],
)
def test_ineligible_single_row_uses_eager_embeddings(monkeypatch, target, field, value):
    case = _case(monkeypatch)
    setattr(getattr(case, target), field, value)
    _check(case, replay=False)


@pytest.mark.parametrize(
    "key,value",
    [
        ("task", "reply"),
        ("channel", "other"),
        ("r14_scope_digest", ""),
        ("turn_id", ""),
    ],
)
def test_single_row_requires_r14_metadata(monkeypatch, key, value):
    case = _case(monkeypatch)
    case.req._omni_data.request.metadata[key] = value
    _check(case, replay=False)


def test_single_row_rejects_incompatible_native_check(monkeypatch):
    case = _case(monkeypatch)
    case.graph.can_run_graph.side_effect = RuntimeError("unsupported batch")
    _check(case, replay=False)
    case.graph.can_run_graph.assert_called_once()
