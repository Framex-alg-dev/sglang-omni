from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("sglang")
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang_omni.scheduling.omni_scheduler import _remove_from_batch, _wait_for_router_batch


def test_immediate_abort_preserves_decode_rows():
    def req(rid):
        return SimpleNamespace(rid=rid, _omni_data=object(), return_logprob=False, grammar=None)

    rows = [req("abort"), req("reply"), req("chunk")]
    lens = torch.tensor([2973, 3676, 1543])
    slots = torch.tensor([7, 2, 5])
    batch = ScheduleBatch(
        reqs=rows[:], seq_lens=lens, seq_lens_cpu=lens.clone(),
        orig_seq_lens=lens.clone(), req_pool_indices=slots,
        req_pool_indices_cpu=slots.clone(), model_config=SimpleNamespace(is_encoder_decoder=False),
        sampling_info=Mock(), device="cpu", batch_is_full=True,
    )
    snapshot = batch.copy()
    _remove_from_batch(batch, "abort")
    _remove_from_batch(batch, "abort")
    _remove_from_batch(snapshot, "abort")
    assert rows[0]._omni_data is None
    assert batch.reqs == snapshot.reqs == rows[1:]
    assert batch.seq_lens.tolist() == batch.seq_lens_cpu.tolist() == [3676, 1543]
    assert batch.req_pool_indices.tolist() == batch.req_pool_indices_cpu.tolist() == [2, 5]
    assert batch.seq_lens[0].item() + 1 - 3676 == 1
    assert not batch.batch_is_full
    batch.sampling_info.filter_batch.assert_called_once()
    _remove_from_batch(batch, "chunk")
    _remove_from_batch(batch, "reply")
    assert not batch.reqs


def test_router_deadline_and_bypass():
    rows = [SimpleNamespace(rid=f"classification-{i}", _coalesce_enqueue_t=1.0)
            for i in range(4)]
    assert not _wait_for_router_batch(rows[:1], .009, 1.001)
    assert _wait_for_router_batch(rows[:2], .009, 1.001)
    assert _wait_for_router_batch(rows[:3], .009, 1.006)
    assert not _wait_for_router_batch(rows, .009, 1.001)
    assert not _wait_for_router_batch(rows[:2], .009, 1.010)
    rows[0].rid = "reply"
    assert not _wait_for_router_batch(rows[:2], .009, 1.001)
