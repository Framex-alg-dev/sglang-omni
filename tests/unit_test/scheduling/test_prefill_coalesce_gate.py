# SPDX-License-Identifier: Apache-2.0
"""Behavior tests for the prefill admission-coalescing gate.

The gate holds prefill until ``prefill_coalesce_requests`` are waiting or the
oldest queued request has waited ``prefill_coalesce_wait_ms``. The deadline is
keyed on each request's enqueue time (``_coalesce_enqueue_t``), so partial
upstream admission or an aborted request never restarts the window for the
requests left behind. Chunked prefill in flight and an empty queue pass
straight through. Tested against a stub scheduler with the upstream call
patched to a sentinel.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

pytest.importorskip("sglang")

from sglang.srt.managers.schedule_batch import NextBatchPlan  # noqa: E402

from sglang_omni.scheduling import omni_scheduler  # noqa: E402
from sglang_omni.scheduling.omni_scheduler import OmniScheduler  # noqa: E402

_UPSTREAM_BATCH = object()


def _req(enqueue_t: float | None):
    if enqueue_t is None:
        return SimpleNamespace()
    return SimpleNamespace(_coalesce_enqueue_t=enqueue_t)


class _StubScheduler:
    """The attribute surface get_new_batch_prefill touches."""

    _action_prefill = OmniScheduler._action_prefill

    def __init__(
        self,
        *,
        coalesce_requests: int,
        wait_ms: float = 60.0,
        coalesce_when_idle: bool = False,
    ) -> None:
        self.prefill_coalesce_requests = coalesce_requests
        self.prefill_coalesce_wait_s = wait_ms / 1e3
        self.prefill_coalesce_when_idle = coalesce_when_idle
        self.chunked_req = None
        self.waiting_queue: list = []
        self.running_batch = SimpleNamespace(is_empty=lambda: False)

    def get_new_batch_prefill(self):
        # sglang 0.5.16 takes running_batch in and hands back a NextBatchPlan;
        # unwrap it so the assertions below stay about the gate decision.
        plan = OmniScheduler.get_new_batch_prefill(self, self.running_batch)
        return plan.batch_to_run


@pytest.fixture()
def upstream():
    with mock.patch.object(
        omni_scheduler._Upstream,
        "get_new_batch_prefill",
        return_value=NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=None),
    ) as patched:
        yield patched


@pytest.fixture()
def clock():
    with mock.patch.object(omni_scheduler.time, "perf_counter") as patched:
        patched.return_value = 100.0
        yield patched


def test_disabled_gate_passes_through(upstream):
    sched = _StubScheduler(coalesce_requests=0)
    sched.waiting_queue = [_req(0.0)]
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


@pytest.fixture()
def pair_scheduler(monkeypatch):
    from sglang_omni.scheduling.action_batch import ActionBatchPolicy

    monkeypatch.setenv("SGLANG_OMNI_WARM_ACTION_BATCH", "1")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_STABLE_PAIRS", "1")
    sched = _StubScheduler(coalesce_requests=0)
    sched.chunked_prefill_size = 8192
    sched.page_size = 1
    sched.running_batch = None
    sched._action_batch_policy = ActionBatchPolicy(
        SimpleNamespace(tp_size=1, max_running_requests=4)
    )
    return sched


def _action_req(sid, channel):
    r = _req(99.999)
    r.output_ids = []
    r._omni_action_prefix_end = 26005 if channel == "body" else 2371
    r._omni_action_prefix_hash = 101
    r._omni_data = SimpleNamespace(
        request=SimpleNamespace(metadata=dict(
            task="action_direct", session_id=sid, channel=channel,
            r14_scope_digest=channel, logical_request_id="point", turn_id="turn",
        ))
    )
    return r


def test_selects_only_matching_session_and_restores_queue(pair_scheduler, upstream, clock):
    sched = pair_scheduler
    body, expr = _action_req("a", "body"), _action_req("a", "expression")
    pending = [_action_req("b", c) for c in ("body", "expression")]
    sched.waiting_queue = [expr, pending[0], body, pending[1]]
    sched._action_batch_policy.observe(sched.waiting_queue)

    def select(owner, running):
        assert owner.waiting_queue == [body, expr]
        owner.waiting_queue = []
        return NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=running)

    upstream.side_effect = select
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    assert sched.waiting_queue == pending


def test_chunked_action_finishes_public_prefix_alone(pair_scheduler, upstream):
    sched = pair_scheduler
    body = _action_req("a", "body")
    body.prefix_indices = range(24576)
    sched.chunked_req = body
    waiting = _action_req("a", "expression")
    sched.waiting_queue = [waiting]

    def check(owner, running):
        assert not owner.waiting_queue
        assert owner.chunked_prefill_size == 26005 - 24576
        raise RuntimeError("prefill failed")

    upstream.side_effect = check
    with pytest.raises(RuntimeError, match="prefill failed"):
        sched.get_new_batch_prefill()
    assert sched.waiting_queue == [waiting]
    assert sched.chunked_prefill_size == 8192


@pytest.mark.parametrize("cached", [None, 2371])
def test_expression_boundary_and_private_tail(pair_scheduler, upstream, cached):
    sched = pair_scheduler
    expr = _action_req("a", "expression")
    body = _action_req("b", "body")
    if cached is None:
        sched.waiting_queue = [expr, body]
    else:
        expr.prefix_indices = range(cached)
        sched.chunked_req = expr
        sched.waiting_queue = [body]

    def select(owner, running):
        assert owner.waiting_queue == ([expr] if cached is None else [])
        assert owner.chunked_prefill_size == (2371 if cached is None else 8192)
        owner.waiting_queue = []
        return NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=running)

    upstream.side_effect = select
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    assert sched.waiting_queue == [body]
    assert sched.chunked_prefill_size == 8192


def test_stable_action_does_not_join_decode(pair_scheduler, upstream):
    sched = pair_scheduler
    sched.waiting_queue = [_action_req("a", "expression")]
    # Async completion can detach the previous request before its final
    # decode row disappears from the running batch.
    sched.running_batch = SimpleNamespace(
        is_empty=lambda: False, reqs=[SimpleNamespace(_omni_data=None)]
    )
    assert sched.get_new_batch_prefill() is None
    upstream.assert_not_called()


def test_chunked_prefill_bypasses_gate(upstream):
    sched = _StubScheduler(coalesce_requests=8)
    sched.waiting_queue = [_req(0.0)]
    sched.chunked_req = object()
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_empty_queue_passes_through(upstream):
    sched = _StubScheduler(coalesce_requests=8)
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


@pytest.mark.parametrize("wait_seconds,isolated", [(0.01, True), (0.3, False)])
def test_action_prefill_isolation_has_bounded_generation_wait(upstream, clock, wait_seconds, isolated):
    sched = _StubScheduler(coalesce_requests=0)
    action = _req(100.0)
    action._omni_data = SimpleNamespace(action_scoring_plan={"stage": "child", "admission_priority": 1})
    reply = _req(100.0)
    sched.waiting_queue = [reply, action]
    clock.return_value = 100.0 + wait_seconds
    seen = []
    def select(owner, running):
        seen.extend(owner.waiting_queue)
        owner.waiting_queue = []
        return NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=running)
    upstream.side_effect = select
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    assert seen == ([action] if isolated else [reply, action])
    assert sched.waiting_queue == ([reply] if isolated else [])


def test_full_batch_passes_through_immediately(upstream):
    sched = _StubScheduler(coalesce_requests=4)
    sched.waiting_queue = [_req(100.0)] * 4
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_complete_action_suffix_cohort_bypasses_coalesce_deadline(upstream):
    sched = _StubScheduler(
        coalesce_requests=256,
        wait_ms=60.0,
        coalesce_when_idle=True,
    )
    # 117 concrete actions + UNSUPPORTED + 12 core + 12 visual labels.
    sched.waiting_queue = [_req(100.0) for _ in range(142)]
    for req in sched.waiting_queue:
        req._omni_data = SimpleNamespace(action_scoring_role="candidate")

    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    upstream.assert_called_once()


def test_realtime_latency_prefill_is_admitted_before_normal_work(upstream, clock):
    sched = _StubScheduler(coalesce_requests=0)
    normal = _req(100.0)
    priority = _req(100.0)
    priority._omni_data = SimpleNamespace(
        latency_priority_plan={"prefill_priority_s": 0.25}
    )
    sched.waiting_queue = [normal, priority]
    seen = []

    def select(owner, running):
        seen.extend(owner.waiting_queue)
        owner.waiting_queue = []
        return NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=running)

    upstream.side_effect = select
    clock.return_value = 100.1
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    assert seen == [priority]
    assert sched.waiting_queue == [normal]


def test_realtime_latency_prefill_priority_expires(upstream, clock):
    sched = _StubScheduler(coalesce_requests=0)
    normal = _req(100.0)
    priority = _req(100.0)
    priority._omni_data = SimpleNamespace(
        latency_priority_plan={"prefill_priority_s": 0.25}
    )
    sched.waiting_queue = [normal, priority]
    seen = []

    def select(owner, running):
        seen.extend(owner.waiting_queue)
        owner.waiting_queue = []
        return NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=running)

    upstream.side_effect = select
    clock.return_value = 100.3
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    assert seen == [normal, priority]


@pytest.mark.parametrize(
    "steps,elapsed,logical_request_id,blocked",
    [
        (1, 0.01, "turn-a", True),
        (17, 0.19, "turn-a", True),
        (18, 0.01, "turn-a", False),
        (1, 0.21, "turn-a", False),
        (1, 0.01, "turn-b", False),
    ],
)
def test_turn_intent_decode_protection_is_bounded_and_turn_scoped(
    upstream, clock, steps, elapsed, logical_request_id, blocked
):
    sched = _StubScheduler(coalesce_requests=0)
    intent_req = _req(99.0)
    intent_req._latency_decode_started_at = 100.0
    intent_req._omni_data = SimpleNamespace(
        generation_steps=steps,
        latency_priority_plan={
            "logical_request_id": "turn-a",
            "decode_protect_steps": 18,
            "decode_protect_s": 0.20,
        },
    )
    sched.running_batch = SimpleNamespace(
        is_empty=lambda: False,
        reqs=[intent_req],
    )
    suffix = _req(99.0)
    suffix._omni_data = SimpleNamespace(
        action_scoring_role="candidate",
        action_scoring_plan={"logical_request_id": logical_request_id},
    )
    sched.waiting_queue = [suffix]
    clock.return_value = 100.0 + elapsed

    assert (sched.get_new_batch_prefill() is None) is blocked
    assert upstream.call_count == (0 if blocked else 1)


def test_small_queue_is_held_until_oldest_expires(upstream, clock):
    sched = _StubScheduler(coalesce_requests=8, wait_ms=60.0)
    sched.waiting_queue = [_req(100.0), _req(100.01)]

    clock.return_value = 100.03  # oldest has waited 30ms of the 60ms window
    assert sched.get_new_batch_prefill() is None

    clock.return_value = 100.07  # oldest past the deadline
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    upstream.assert_called_once()


def test_reaching_target_releases_before_deadline(upstream, clock):
    sched = _StubScheduler(coalesce_requests=3, wait_ms=60.0)
    sched.waiting_queue = [_req(100.0)]
    assert sched.get_new_batch_prefill() is None

    sched.waiting_queue = [_req(100.0)] * 3  # target reached, clock unchanged
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_partial_admission_leftovers_keep_their_deadline(upstream, clock):
    # Note: (maydomine) leftovers of a partially admitted wave keep their old
    # stamps and must not re-wait a fresh window.
    sched = _StubScheduler(coalesce_requests=8, wait_ms=60.0)
    clock.return_value = 100.1
    sched.waiting_queue = [_req(100.0), _req(100.02)]  # both past the deadline
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_abort_does_not_hand_newcomers_an_expired_deadline(upstream, clock):
    # Note: (maydomine) a fresh arrival after an abort waits its own window
    # rather than inheriting the nearly expired one.
    sched = _StubScheduler(coalesce_requests=8, wait_ms=60.0)
    clock.return_value = 100.1
    sched.waiting_queue = [_req(100.09)]  # newcomer, 10ms old
    assert sched.get_new_batch_prefill() is None


def test_idle_loop_bypasses_gate(upstream):
    # Note: (maydomine) no decode in flight: holding amortizes nothing, only
    # costs TTFB.
    sched = _StubScheduler(coalesce_requests=8)
    sched.waiting_queue = [_req(0.0)]
    sched.running_batch = None
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH

    sched.running_batch = SimpleNamespace(is_empty=lambda: True)
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_idle_loop_can_coalesce_when_explicitly_enabled(upstream, clock):
    sched = _StubScheduler(
        coalesce_requests=8,
        wait_ms=10.0,
        coalesce_when_idle=True,
    )
    sched.running_batch = None
    sched.waiting_queue = [_req(100.0)]

    clock.return_value = 100.005
    assert sched.get_new_batch_prefill() is None

    clock.return_value = 100.011
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_real_partial_admission_cycle_releases_leftovers_immediately(clock):
    # Note: (Jiaxin Deng) real admit cycle: upstream pops only the head of an
    # expired wave; the leftover keeps its stamp and releases on the next pass.
    def _admit_head(self, running_batch):
        self.waiting_queue.pop(0)
        return NextBatchPlan(batch_to_run=_UPSTREAM_BATCH, running_batch=running_batch)

    sched = _StubScheduler(coalesce_requests=8, wait_ms=60.0)
    clock.return_value = 100.07
    leftover = _req(100.005)
    sched.waiting_queue = [_req(100.0), leftover]
    with mock.patch.object(
        omni_scheduler._Upstream,
        "get_new_batch_prefill",
        autospec=True,
        side_effect=_admit_head,
    ) as patched:
        assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
        assert sched.waiting_queue == [leftover]
        assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
        assert patched.call_count == 2
        assert sched.waiting_queue == []


def test_newcomer_after_queue_drain_waits_its_own_window(upstream, clock):
    # Note: (Jiaxin Deng) once the arming request leaves the queue (abort's
    # queue filtering), a stamp-on-miss newcomer ages from its own arrival.
    sched = _StubScheduler(coalesce_requests=8, wait_ms=60.0)
    clock.return_value = 100.0
    armer = _req(None)
    sched.waiting_queue = [armer]
    assert sched.get_new_batch_prefill() is None
    assert armer._coalesce_enqueue_t == 100.0

    clock.return_value = 100.059  # abort just before the armer's deadline
    sched.waiting_queue.remove(armer)
    newcomer = _req(None)
    sched.waiting_queue.append(newcomer)
    assert sched.get_new_batch_prefill() is None
    assert newcomer._coalesce_enqueue_t == 100.059

    clock.return_value = 100.07  # past the armer's window, inside the newcomer's
    assert sched.get_new_batch_prefill() is None

    clock.return_value = 100.12  # newcomer's own deadline expires
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_unstamped_request_is_stamped_and_eventually_released(upstream, clock):
    # Note: (maydomine) stamp-on-miss: held at first observation, released
    # within the wait deadline (never a K-only unbounded hold).
    sched = _StubScheduler(coalesce_requests=8, wait_ms=60.0)
    clock.return_value = 200.0
    req = _req(None)
    sched.waiting_queue = [req]
    assert sched.get_new_batch_prefill() is None
    assert req._coalesce_enqueue_t == 200.0

    clock.return_value = 200.03  # inside the window
    assert sched.get_new_batch_prefill() is None

    clock.return_value = 200.07  # past the deadline
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH


def test_action_grouping_holds_only_exclusive_priority_queue(upstream, clock, monkeypatch):
    from sglang_omni.scheduling.action_batch import ActionBatchPolicy

    monkeypatch.setenv("SGLANG_OMNI_WARM_ACTION_BATCH", "1")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_GROUPING", "1")
    monkeypatch.setenv("SGLANG_OMNI_ACTION_SCORE_MAX_INFLIGHT", "4")
    sched = _StubScheduler(coalesce_requests=0)
    sched._action_batch_policy = ActionBatchPolicy(
        SimpleNamespace(tp_size=1, max_running_requests=2)
    )
    sched.running_batch = None
    action = _req(99.999)
    action._omni_data = SimpleNamespace(
        latency_priority_plan={"prefill_priority_s": .25},
        request=SimpleNamespace(metadata=dict(
            task="action_direct", session_id="s", channel="expression"
        )),
    )
    sched.waiting_queue = [action]
    assert sched.get_new_batch_prefill() is None
    upstream.assert_not_called()
    normal = _req(99.999)
    sched.waiting_queue.append(normal)
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
    assert sched.waiting_queue == [action, normal]
    sched.waiting_queue = [action]
    clock.return_value = 100.02
    assert sched.get_new_batch_prefill() is _UPSTREAM_BATCH
