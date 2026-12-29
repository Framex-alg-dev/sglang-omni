# SPDX-License-Identifier: Apache-2.0
"""Opt-in admission policy for single-GPU Action workers."""

from __future__ import annotations

import os
from typing import NamedTuple

from sglang_omni.profiler.decision_timing import request_metadata


class _ActionKey(NamedTuple):
    session: str
    channel: str
    scope: str | None
    prefix_hash: int | None


def _key(req) -> _ActionKey | None:
    meta = request_metadata(getattr(req, "_omni_data", None))
    sid, channel = meta.get("session_id"), meta.get("channel")
    scope = meta.get("r14_scope_digest")
    if (
        meta.get("task") != "action_direct"
        or not isinstance(sid, str)
        or not sid
        or channel not in ("body", "expression")
        or (scope is not None and not isinstance(scope, str))
    ):
        return None
    return _ActionKey(sid, channel, scope, getattr(req, "_omni_action_prefix_hash", None))


class ActionBatchPolicy:
    """Keep scheduling hints only. A seen key does not guarantee a KV hit."""

    def __init__(self, server_args):
        self.enabled = (
            os.getenv("SGLANG_OMNI_WARM_ACTION_BATCH") == "1"
            and int(server_args.tp_size) == 1
        )
        capacity = getattr(server_args, "max_running_requests", None)
        admits_four = os.getenv("SGLANG_OMNI_ACTION_SCORE_MAX_INFLIGHT") == "4"
        self.stable_pairs = (
            self.enabled
            and capacity in (2, 4)
            and os.getenv("SGLANG_OMNI_ACTION_STABLE_PAIRS") == "1"
        )
        self.grouping = (
            self.enabled
            and not self.stable_pairs
            and os.getenv("SGLANG_OMNI_ACTION_GROUPING") == "1"
            and admits_four
            and capacity == 2
        )
        self.seen = set()

    def observe(self, reqs, *, chunked=None):
        for req in reqs:
            key = _key(req)
            if key is None or req.output_ids or req is chunked:
                continue
            if len(self.seen) >= 1024:
                self.seen.clear()
            self.seen.add(key)

    def should_wait(self, queue, running_batch, now):
        """Called only for an all-priority queue outside chunked prefill."""
        if not self.enabled or not 1 <= len(queue) <= 4:
            return False
        keys = [_key(req) for req in queue]
        if None in keys:
            return False
        entered = getattr(queue[0], "_coalesce_enqueue_t", None)
        if entered is None or now < entered:
            return False
        age = now - entered
        if running_batch is not None and not running_batch.is_empty():
            return self.grouping and age < 0.040
        if not self.grouping:
            return len(queue) == 1 and keys[0] in self.seen and age < 0.004
        if len(queue) < 4:
            return age < 0.016

        # Two simultaneous body/expression pairs. Keep same-channel requests
        # adjacent and break ties by the token suffix, independent of arrival.
        queue.sort(key=lambda req: (_key(req)[1], tuple(req.origin_input_ids[-32:])))
        return False

    def select_pair(self, queue, chunked, running, now):
        """Return queue indices, () for no new admissions, or None to bypass.

        FP8 scores can depend on the other rows in the batch. Isolate the
        initial prefill for each key, then admit at most one decision point.
        A missing channel must never hold the queue indefinitely.
        """
        if not self.stable_pairs:
            return None
        if chunked is not None:
            key = _key(chunked)
            return () if key is not None and key.scope else None
        if not queue:
            return None
        keys = [_key(req) for req in queue]
        if any(key is None or not key.scope for key in keys):
            return None
        if running is not None and not running.is_empty():
            # Terminal cleanup can detach _omni_data before the running
            # batch drains. Its rows still affect the next mixed prefill.
            return ()
        head = queue[0]
        first = keys[0]
        if first not in self.seen or first.prefix_hash is None:
            return (0,)
        meta = request_metadata(head._omni_data)
        point = meta.get("logical_request_id")
        if not point or not meta.get("turn_id"):
            return (0,)
        for i, other in enumerate(keys[1:], 1):
            if first.session != other.session or first.channel == other.channel:
                continue
            peer = request_metadata(queue[i]._omni_data)
            if (
                peer.get("logical_request_id") == point
                and peer.get("turn_id") == meta["turn_id"]
            ):
                if other.prefix_hash is None or other not in self.seen:
                    return (0,)
                return (0, i) if first.channel == "body" else (i, 0)
        entered = getattr(head, "_coalesce_enqueue_t", None)
        if entered is not None and 0 <= now - entered < 0.012:
            return ()
        return (0,)
