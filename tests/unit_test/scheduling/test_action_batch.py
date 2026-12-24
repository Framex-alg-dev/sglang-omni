# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest

from sglang_omni.scheduling.action_batch import ActionBatchPolicy


def req(channel="body", token=0, **overrides):
    meta = dict(task="action_direct", session_id="s", channel=channel)
    meta.update(overrides)
    return NS(
        _omni_data=NS(request=NS(metadata=meta)),
        origin_input_ids=[token],
        output_ids=[],
        _coalesce_enqueue_t=0,
    )


@pytest.fixture
def args(monkeypatch):
    monkeypatch.setenv("SGLANG_OMNI_WARM_ACTION_BATCH", "1")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_GROUPING", "1")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_SCORE_MAX_INFLIGHT", "4")
    return NS(tp_size=1, max_running_requests=2)


@pytest.mark.parametrize("key", [
    "SGLANG_OMNI_WARM_ACTION_BATCH",
    "SGLANG_OMNI_ACTION_GROUPING",
    "SGLANG_OMNI_ACTION_SCORE_MAX_INFLIGHT",
])
def test_opt_in(args, monkeypatch, key):
    monkeypatch.delenv(key)
    assert not ActionBatchPolicy(args).should_wait([req()], None, .001)


def test_capacity_and_tp(args):
    args.max_running_requests = 4
    assert not ActionBatchPolicy(args).grouping
    args.max_running_requests = 2
    args.tp_size = 2
    assert not ActionBatchPolicy(args).enabled


def test_warm_scope(args, monkeypatch):
    monkeypatch.delenv("SGLANG_OMNI_ACTION_GROUPING")
    policy = ActionBatchPolicy(args)
    assert not policy.should_wait([req()], None, .001)
    policy.observe([req()])
    assert policy.should_wait([req()], None, .003)
    assert not policy.should_wait([req()], None, .004)
    for other in (req("expression"), req(session_id="b"), req(r14_scope_digest="x")):
        assert not policy.should_wait([other], None, .001)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_deadlines(args, n):
    policy = ActionBatchPolicy(args)
    queue = [req() for _ in range(n)]
    busy = NS(is_empty=lambda: False)
    assert policy.should_wait(queue, None, .015)
    assert not policy.should_wait(queue, None, .016)
    assert policy.should_wait(queue, busy, .039)
    assert not policy.should_wait(queue, busy, .040)
    del queue[0]._coalesce_enqueue_t
    assert not policy.should_wait(queue, busy, .001)


def test_full_group_and_bypass(args):
    policy = ActionBatchPolicy(args)
    a, b, c, d = req("expression", 9), req("body", 3), req("body", 1), req("expression", 4)
    queue = [a, b, c, d]
    assert not policy.should_wait(queue, None, .001)
    assert queue == [c, b, d, a]
    for other in (req(task="turn_router"), req(session_id=""), req(r14_scope_digest=[])):
        mixed = [a, b, other]
        assert not policy.should_wait(mixed, None, .001)
        assert mixed == [a, b, other]
    assert not policy.should_wait(queue + [req()], None, .001)
