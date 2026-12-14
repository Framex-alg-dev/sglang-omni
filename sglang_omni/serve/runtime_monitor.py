"""Process-local workload snapshots; no session data or backend probes."""

from __future__ import annotations

import asyncio
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class WorkloadSnapshot:
    active: int
    pending: int
    warming: bool = False

    def __post_init__(self) -> None:
        if any(
            type(value) is not int or value < 0 for value in (self.active, self.pending)
        ):
            raise ValueError("workload counts must be non-negative integers")

    def to_monitor(self, workload_kind: str) -> dict[str, object]:
        return {
            "schema": "framex.runtime.v1",
            "observed_at": time.time_ns() // 1_000_000,
            "workload_kind": workload_kind,
            "active": self.active,
            "pending": self.pending,
            "state": (
                "busy"
                if self.active or self.pending
                else "loading" if self.warming else "idle"
            ),
            "sessions_complete": False,
        }


class ClassificationWorkload:
    """Count awaited classify calls, including backend admission and cancellation.

    Used only on the app's event loop. There is no frontend classification queue;
    backend waiting is part of active, so pending is always zero at this boundary.
    """

    def __init__(self) -> None:
        self._active = 0

    @contextmanager
    def track(self) -> Iterator[None]:
        self._active += 1
        try:
            yield
        finally:
            self._active -= 1

    def snapshot(self) -> WorkloadSnapshot:
        return WorkloadSnapshot(active=self._active, pending=0)


class GatewayWorkload:
    """Count business tasks across sockets, including cancellation cleanup."""

    def __init__(self) -> None:
        self.connections = 0
        self._stages: set[asyncio.Task[None]] = set()
        self._speech: set[asyncio.Task[None]] = set()
        self._last_finished_at: int | None = None

    def track(self, task: asyncio.Task[None], *, speech: bool) -> None:
        tasks = self._speech if speech else self._stages
        tasks.add(task)

        def finished(done: asyncio.Task[None]) -> None:
            tasks.discard(done)
            self._last_finished_at = time.time_ns() // 1_000_000

        task.add_done_callback(finished)

    def monitor(self) -> dict[str, object]:
        # No admission queue in the gateway. Upstream waits are in-flight work.
        stages = len(self._stages)
        speech = len(self._speech)
        return {
            **WorkloadSnapshot(stages + speech, 0).to_monitor("gateway_request"),
            "active_stages": stages,
            "active_speech": speech,
            "connections": self.connections,
            "last_finished_at": self._last_finished_at,
        }
