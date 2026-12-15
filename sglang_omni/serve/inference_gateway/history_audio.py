"""Restore ordered Reply audio at the Gateway edge from a bounded session window."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from struct import unpack_from
from sys import getsizeof
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect

MAX_REPLY_HISTORY_AUDIO_BYTES = 10 * 1024 * 1024
DEFAULT_REPLY_HISTORY_CACHE_BYTES = 64 * 1024 * 1024
_AUDIO_URI_PREFIX = "data:audio/wav;base64,"
_AUDIO_URI_OVERHEAD = getsizeof(_AUDIO_URI_PREFIX)
_MAX_FRAME_BYTES = 16 * 1024 * 1024
_MEDIA_ID = re.compile(r"[a-f0-9]{64}")


class ReplyHistoryAudioMissing(ValueError):
    """A requested waveform is absent before the reply has been dispatched."""


class ReplyHistoryAudioOverloaded(Exception):
    """The process budget cannot admit this history while other replies hold audio."""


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


@dataclass
class _Audio:
    wav_bytes: int
    uri: str
    memory_bytes: int
    owners: int = 1


class ReplyHistoryAudioLease:
    """Hold one reference per waveform until the Worker request has been sent."""

    def __init__(self, cache: ReplyHistoryAudioCache, audios: tuple[_Audio, ...],
                 payload: dict[str, Any]) -> None:
        self._cache = cache
        self._audios = audios
        self._payload: dict[str, Any] | None = payload

    def release(self) -> None:
        if self._payload is None:
            return
        self._payload.pop("audios", None)
        self._payload = None
        self._cache.release(self._audios)
        self._audios = ()


class ReplyHistoryAudioCache:
    """Bound encoded history across connections and account for in-flight leases."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.evictions = 0
        self._windows: OrderedDict[object, dict[str, _Audio]] = OrderedDict()

    @property
    def max_window_wav_bytes(self) -> int:
        return max(0, min(MAX_REPLY_HISTORY_AUDIO_BYTES, 3 * ((self.max_bytes - _AUDIO_URI_OVERHEAD) // 4)))

    def stats(self) -> dict[str, int]:
        return {
            "limit_bytes": self.max_bytes,
            "used_bytes": self.used_bytes,
            "windows": len(self._windows),
            "evictions": self.evictions,
        }

    def release(self, audios: Iterable[_Audio]) -> None:
        for audio in audios:
            audio.owners -= 1
            if audio.owners == 0:
                self.used_bytes -= audio.memory_bytes

    def discard(self, connection: object) -> None:
        self.release(self._windows.pop(connection, {}).values())

    def restore(
        self, connection: object, spec: Any, payload: dict[str, Any], data: memoryview,
    ) -> ReplyHistoryAudioLease:
        if "audios" in payload or not isinstance(spec, dict):
            raise ValueError("history audio references require a Reply without inline audio")
        refs, uploads = spec.get("refs"), spec.get("uploads")
        if (
            not isinstance(refs, list)
            or not all(isinstance(ref, str) and _MEDIA_ID.fullmatch(ref) for ref in refs)
            or not isinstance(uploads, list) or len(data) > MAX_REPLY_HISTORY_AUDIO_BYTES
        ):
            raise ValueError("invalid Reply history audio manifest")

        requested = set(refs)
        received = _read_uploads(uploads, data, requested)
        previous = self._windows.get(connection, {})
        reused = {ref: previous[ref] for ref in requested if ref in previous}
        del previous
        new = {ref: received[ref] for ref in requested - reused.keys() if ref in received}
        if len(reused) + len(new) != len(requested):
            raise ReplyHistoryAudioMissing("Reply history audio is no longer in this session")
        sizes = {ref: audio.wav_bytes for ref, audio in reused.items()}
        sizes.update({ref: len(wav) for ref, wav in new.items()})
        if sum(sizes[ref] for ref in refs) > MAX_REPLY_HISTORY_AUDIO_BYTES:
            raise ValueError("Reply history audio exceeds its byte limit")

        needed = sum(_encoded_size(len(wav)) for wav in new.values())
        victims = self._evictions_for(connection, needed, reused)
        for audio in reused.values():
            audio.owners += 1
        self.discard(connection)
        for victim in victims:
            self.discard(victim)
            self.evictions += 1

        current = reused
        for ref, wav in new.items():
            uri = _AUDIO_URI_PREFIX + base64.b64encode(wav).decode("ascii")
            memory_bytes = getsizeof(uri)
            current[ref] = _Audio(len(wav), uri, memory_bytes)
            self.used_bytes += memory_bytes
        if current:
            self._windows[connection] = current

        audios = tuple(current.values())
        for audio in audios:
            audio.owners += 1
        payload["audios"] = [current[ref].uri for ref in refs]
        return ReplyHistoryAudioLease(self, audios, payload)

    def _evictions_for(self, connection: object, needed: int,
                       reused: dict[str, _Audio]) -> list[object]:
        replacing = self._windows.get(connection, {})
        reclaim = sum(audio.memory_bytes for ref, audio in replacing.items()
                      if ref not in reused and audio.owners == 1)
        deficit = self.used_bytes + needed - reclaim - self.max_bytes
        victims = []
        if deficit <= 0:
            return victims
        for owner, window in self._windows.items():
            if owner is connection:
                continue
            reclaimed = sum(audio.memory_bytes for audio in window.values() if audio.owners == 1)
            if reclaimed:
                victims.append(owner)
                deficit -= reclaimed
                if deficit <= 0:
                    return victims
        raise ReplyHistoryAudioOverloaded("Gateway Reply history audio budget is exhausted")


def _encoded_size(wav_bytes: int) -> int:
    return _AUDIO_URI_OVERHEAD + 4 * ((wav_bytes + 2) // 3)


def _read_uploads(uploads: list, data: memoryview, requested: set[str]) -> dict[str, memoryview]:
    received = {}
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
        wav = data[offset:offset + size]
        if hashlib.sha256(wav).hexdigest() != media_id:
            raise ValueError("Reply history audio checksum mismatch")
        received[media_id] = wav
        offset += size
    if offset != len(data):
        raise ValueError("Reply history audio frame has trailing bytes")
    return received
