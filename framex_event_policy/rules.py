"""Canonical event IDs for the Timeline wire contract."""

from __future__ import annotations

from collections.abc import Iterable

EVENT_IDS = frozenset(f"E{event_id}" for event_id in range(96))


def validate_event_ids(event_ids: Iterable[str]) -> frozenset[str]:
    """Reject obsolete/unknown IDs instead of silently changing their meaning."""
    items = tuple(event_ids)
    if any(not isinstance(event_id, str) for event_id in items):
        raise ValueError("event IDs must be strings")
    values = frozenset(items)
    unknown = values - EVENT_IDS
    if unknown:
        raise ValueError(f"unknown event IDs (use canonical E0–E95): {sorted(unknown)}")
    return values
