"""Restore ordered Reply audio at the Gateway edge from a bounded session window."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from struct import unpack_from
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect

MAX_REPLY_HISTORY_AUDIO_BYTES = 10 * 1024 * 1024
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_MEDIA_ID = re.compile(r"[a-f0-9]{64}")


class ReplyHistoryAudioMissing(ValueError):
    """A requested waveform is absent before the reply has been dispatched."""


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


class ReplyHistoryAudio:
    """Keep only the most recent reference window for one Agent connection."""

    def __init__(self) -> None:
        self._previous: dict[str, tuple[int, str]] = {}

    def restore(self, message: dict[str, Any], data: memoryview) -> None:
        spec = message.pop("reply_history_audio")
        payload = message.get("payload")
        if (
            message.get("type") != "stage.request" or message.get("stage") != "reply"
            or not isinstance(payload, dict) or "audios" in payload
            or not isinstance(spec, dict)
        ):
            raise ValueError("history audio references require a Reply without inline audio")
        refs, uploads = spec.get("refs"), spec.get("uploads")
        if (
            not isinstance(refs, list)
            or not all(isinstance(ref, str) and _MEDIA_ID.fullmatch(ref) for ref in refs)
            or not isinstance(uploads, list) or len(data) > MAX_REPLY_HISTORY_AUDIO_BYTES
        ):
            raise ValueError("invalid Reply history audio manifest")

        requested = set(refs)
        received: dict[str, tuple[int, memoryview]] = {}
        offset = 0
        for upload in uploads:
            if not isinstance(upload, list) or len(upload) != 2:
                raise ValueError("invalid Reply history audio upload")
            media_id, size = upload
            if (
                not isinstance(media_id, str) or media_id not in requested or media_id in received
                or type(size) is not int or size <= 0 or size > len(data) - offset
            ):
                raise ValueError("invalid Reply history audio upload")
            pcm = data[offset:offset + size]
            if hashlib.sha256(pcm).hexdigest() != media_id:
                raise ValueError("Reply history audio checksum mismatch")
            received[media_id] = (size, pcm)
            offset += size
        if offset != len(data):
            raise ValueError("Reply history audio frame has trailing bytes")

        current: dict[str, tuple[int, str]] = {}
        total_size = 0
        for ref in refs:
            if ref in received:
                total_size += received[ref][0]
            elif ref in self._previous:
                total_size += self._previous[ref][0]
            else:
                raise ReplyHistoryAudioMissing("Reply history audio is no longer in this session")
            if total_size > MAX_REPLY_HISTORY_AUDIO_BYTES:
                raise ValueError("Reply history audio exceeds its byte limit")
        for ref in requested:
            if ref in received:
                size, wav = received[ref]
                current[ref] = (size, "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii"))
            else:
                current[ref] = self._previous[ref]
        payload["audios"] = [current[ref][1] for ref in refs]
        self._previous = current
