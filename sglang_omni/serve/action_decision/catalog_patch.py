"""Request-local R14 edits. Versioned assets also identify the bytes served by /health."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

SOURCE = "action_r14_five_columns.json"
DEFAULT_USAGE = "action_r14_body_usage.json"
# Knowledge and the original legacy worker were published against the pre-#34 asset.
MANAGED_USAGE = "action_r14_body_usage_v1.json"
_FIELDS = {"source", "stage", "channel", "edits"}


@lru_cache(maxsize=3)
def asset(name: str) -> tuple[str, dict]:
    raw = (Path(__file__).resolve().parents[2] / "assets" / name).read_bytes()
    return hashlib.sha256(raw).hexdigest(), json.loads(raw)


def capabilities() -> dict:
    return {
        "contract": "r14-scoped-edits-v1",
        "source": asset(SOURCE)[0],
        "usage": asset(MANAGED_USAGE)[0],
        "default_usage": asset(DEFAULT_USAGE)[0],
        "legacy_max_edits": 69,
    }


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate R14 catalog key")
    return result


def decode(packet: str, channel: str, mode: str) -> tuple[str, dict]:
    """Select only packaged assets. A missing usage is the legacy protocol."""
    try:
        data = json.loads(packet, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("invalid R14 catalog nesting") from exc
    stage = {"user_request": "first", "speech_window": "speech"}.get(mode)
    if (
        not isinstance(data, dict)
        or set(data) not in (_FIELDS, _FIELDS | {"usage"})
        or data["source"] != asset(SOURCE)[0]
        or data["channel"] != channel
        or not stage
        or data["stage"] != stage
        or not isinstance(data["edits"], dict)
        or not data["edits"]
    ):
        raise ValueError("wrong R14 catalog patch scope")
    usage = MANAGED_USAGE
    if "usage" not in data:
        if len(data["edits"]) > 69:
            raise ValueError("legacy R14 catalog edit limit exceeded")
    elif data["usage"] == asset(DEFAULT_USAGE)[0]:
        usage = DEFAULT_USAGE
    elif data["usage"] != asset(MANAGED_USAGE)[0]:
        raise ValueError("unknown R14 catalog usage")
    return usage, data["edits"]


def apply(rows: dict[str, str], edits: dict) -> dict[str, str]:
    """Edit four data cells only. Candidate order and legal codes remain Agent-owned."""
    result = rows.copy()
    for code, changes in edits.items():
        if (
            code not in rows
            or code.startswith("_ctrl")
            or not isinstance(changes, dict)
            or not changes
            or not changes.keys() <= {"0", "1", "2", "3"}
        ):
            raise ValueError("invalid R14 catalog target")
        columns = rows[code].split(" | ")
        if len(columns) != 5 or columns[0] != code:
            raise ValueError("invalid R14 base row")
        for index, value in changes.items():
            i = int(index) + 1
            if (
                not isinstance(value, str)
                or len(value) > 4096
                or any(c in value for c in "|\r\n\x00\v\f\x1c\x1d\x1e\x85\u2028\u2029")
                or ((i == 1 or columns[i]) and not value.strip())
            ):
                raise ValueError("invalid R14 catalog edit")
            value.encode("utf-8")  # Reject unpaired surrogates before prompt rendering.
            columns[i] = value
        result[code] = " | ".join(columns)
    return result
