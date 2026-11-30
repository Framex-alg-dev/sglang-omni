"""An explicit next-action target, distinct from conversation/background."""

from __future__ import annotations

import json
from typing import Any


def parse_requested_action(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip() or len(value) > 4000 or "\x00" in value:
            raise ValueError("requested_action must be nonempty text of at most 4000 characters")
        return value
    # Normalize the legacy wire object at the boundary.
    if not isinstance(value, dict) or set(value) != {"name", "definition"}:
        raise ValueError("requested_action must be text or a legacy name and definition object")
    for key, limit in (("name", 256), ("definition", 4000)):
        text = value[key]
        if not isinstance(text, str) or not text.strip() or len(text) > limit or "\x00" in text:
            raise ValueError(f"requested_action.{key} must be nonempty and at most {limit} characters")
    return f"{value['name']}: {value['definition']}"


def requested_action_user_section(value: str) -> str:
    return "[USER_REQUESTED_ACTION]\n" + json.dumps(value, ensure_ascii=False, separators=(",", ":"))
