"""Binary WAV framing shared by the Gateway and Reply."""

import json
from struct import pack, unpack_from
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect

MAX_REPLY_HISTORY_AUDIO_BYTES = 10 * 1024 * 1024
_MAX_FRAME_BYTES = 16 * 1024 * 1024
HISTORY_HEADER = "X-Omni-Reply-History"


def history_frame(spec: Any, data: memoryview) -> str | bytes:
    header = json.dumps({"reply_history_audio": spec}, separators=(",", ":"))
    if not data:
        return header
    raw = header.encode()
    return b"".join((pack("!I", len(raw)), raw, data))


async def receive_gateway_frame(websocket: WebSocket) -> tuple[dict[str, Any], memoryview]:
    """Read a legacy JSON frame or a JSON header followed by WAVs in one binary frame."""
    frame = await websocket.receive()
    if frame["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(frame.get("code", 1000), frame.get("reason", ""))
    raw = frame.get("bytes")
    if raw is None:
        header, data = frame["text"], memoryview(b"")
    else:
        if not 4 < len(raw) <= _MAX_FRAME_BYTES:
            raise ValueError("invalid Reply history audio frame size")
        offset = 4 + unpack_from("!I", raw)[0]
        if not 4 < offset < len(raw):
            raise ValueError("invalid Reply history audio header size")
        header, data = raw[4:offset], memoryview(raw)[offset:]
    message = json.loads(header)
    if not isinstance(message, dict):
        raise ValueError("gateway message must be an object")
    if raw is not None and "reply_history_audio" not in message:
        raise ValueError("binary frame must declare Reply history audio")
    return message, data
