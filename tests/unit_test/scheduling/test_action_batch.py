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


def r14(channel="body", **overrides):
    meta = dict(r14_scope_digest=channel, logical_request_id="point", turn_id="turn")
    meta.update(overrides)
    r = req(channel, **meta)
    r._omni_action_prefix_hash = 101
    return r


@pytest.fixture
def stable(args, monkeypatch):
    monkeypatch.delenv("SGLANG_OMNI_ACTION_GROUPING")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", "1")
    return ActionBatchPolicy(args)


@pytest.mark.parametrize("capacity", [2, 4])
def test_stable_pairs_preserve_decision_boundaries(args, monkeypatch, capacity):
    monkeypatch.setenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", "1")
    args.max_running_requests = capacity
    policy = ActionBatchPolicy(args)
    queue = [
        r14("expression"), r14(session_id="other"), r14(),
        r14("expression", session_id="other"),
    ]
    assert policy.select_pair(queue, None, None, .001) == (0,)
    policy.observe(queue)
    # The same two channels remain together in Body/Expression order,
    # even after the generic priority window expires.
    assert policy.select_pair(queue, None, None, .001) == (2, 0)
    assert policy.select_pair(queue, None, None, .350) == (2, 0)
    assert policy.select_pair(queue[1:], None, None, .001) == (0, 2)


@pytest.mark.parametrize("other", [
    r14("expression", session_id="other"),
    r14("expression", turn_id="other"),
    r14("expression", logical_request_id="other"),
    r14("body"),
])
def test_unrelated_requests_do_not_complete_a_pair(stable, other):
    queue = [r14(), other]
    stable.observe(queue)
    assert stable.select_pair(queue, None, None, .011) == ()
    assert stable.select_pair(queue, None, None, .012) == (0,)


def test_cold_scope_isolated_and_unrelated_tasks_bypass(stable):
    body, expression = r14(), r14("expression")
    stable.observe([body])
    assert stable.select_pair([body, expression], None, None, .001) == (0,)
    stable.observe([expression])
    assert stable.select_pair([r14(r14_scope_digest="new"), expression], None, None, .001) == (0,)
    assert stable.select_pair([body, req()], None, None, .001) is None
    assert stable.select_pair([body, req(task="turn_router")], None, None, .001) is None
    assert stable.select_pair([body, expression], body, None, .050) == ()
    busy = NS(is_empty=lambda: False, reqs=[NS(_omni_data=None)])
    assert stable.select_pair([body, expression], None, busy, .050) == ()
    stable.observe([expression])
    assert stable.select_pair([body, expression], None, None, .051) == (0, 1)
    assert stable.select_pair([body], None, None, -.001) == (0,)


def test_persona_change_and_partial_prefill_do_not_reuse_warm_hint(stable):
    body, expression = r14(), r14("expression")
    stable.observe([body, expression], chunked=body)
    assert stable.select_pair([body, expression], None, None, .001) == (0,)
    stable.observe([body])
    assert stable.select_pair([body, expression], None, None, .001) == (0, 1)
    expression._omni_action_prefix_hash = 202
    assert stable.select_pair([body, expression], None, None, .001) == (0,)
    del body._omni_action_prefix_hash
    assert stable.select_pair([body], None, None, .001) == (0,)


@pytest.mark.parametrize(("tp", "capacity", "warm", "opt_in"), [
    (1, 4, "1", "0"), (2, 4, "1", "1"), (1, 4, "0", "1"), (1, 8, "1", "1"),
])
def test_stable_pairs_opt_in(args, monkeypatch, tp, capacity, warm, opt_in):
    monkeypatch.setenv("SGLANG_OMNI_WARM_ACTION_BATCH", warm)
    monkeypatch.setenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", opt_in)
    args.max_running_requests = capacity
    args.tp_size = tp
    policy = ActionBatchPolicy(args)
    assert policy.select_pair([r14()], None, None, .001) is None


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
