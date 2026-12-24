# SPDX-License-Identifier: Apache-2.0
"""Opt-in admission policy for single-GPU Action workers."""

from __future__ import annotations

import os

from sglang_omni.profiler.decision_timing import request_metadata


def _key(req):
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
    return sid, channel, scope


class ActionBatchPolicy:
    """Keep scheduling hints only. A seen key does not guarantee a KV hit."""

    def __init__(self, server_args):
        self.enabled = (
            os.getenv("SGLANG_OMNI_WARM_ACTION_BATCH") == "1"
            and int(server_args.tp_size) == 1
        )
        self.grouping = (
            self.enabled
            and os.getenv("SGLANG_OMNI_ACTION_GROUPING") == "1"
            and os.getenv("SGLANG_OMNI_ACTION_SCORE_MAX_INFLIGHT") == "4"
            and getattr(server_args, "max_running_requests", None) == 2
        )
        self.seen = set()

    def observe(self, reqs):
        for req in reqs:
            key = _key(req)
            if key is None or req.output_ids:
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
