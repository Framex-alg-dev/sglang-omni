"""Restore ordered audio inside the Reply worker from a bounded session window."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import re
import secrets
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from sys import getsizeof
from typing import Any

from fastapi import FastAPI
from starlette.websockets import WebSocket, WebSocketDisconnect

from .history_audio_wire import MAX_REPLY_HISTORY_AUDIO_BYTES, receive_gateway_frame

DEFAULT_REPLY_HISTORY_CACHE_BYTES = 64 * 1024 * 1024
_AUDIO_URI_PREFIX = "data:audio/wav;base64,"
_AUDIO_URI_OVERHEAD = getsizeof(_AUDIO_URI_PREFIX)
_MEDIA_ID = re.compile(r"[a-f0-9]{64}")


class ReplyHistoryAudioMissing(ValueError):
    """A requested waveform is absent before the reply has been dispatched."""


class ReplyHistoryAudioOverloaded(Exception):
    """The process budget cannot admit this history while other replies hold audio."""


@dataclass
class _Audio:
    wav_bytes: int
    uri: str
    memory_bytes: int
    owners: int = 1


class ReplyHistoryAudioLease:
    """Hold one reference per waveform while a Reply is in flight."""

    def __init__(
        self, cache: ReplyHistoryAudioCache, audios: tuple[_Audio, ...], ordered: list[str],
    ) -> None:
        self._cache = cache
        self._audios = audios
        self._ordered = ordered

    def attach(self, payload: dict[str, Any]) -> None:
        if "audios" in payload:
            raise ValueError("history audio requires a Reply without inline audio")
        payload["audios"] = self._ordered

    def release(self) -> None:
        self._cache.release(self._audios)
        self._audios = ()
        self._ordered = []


class ReplyHistoryAudioCache:
    """Bound encoded history across connections and account for in-flight leases."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0
        self.evictions = 0
        self._windows: OrderedDict[object, dict[str, _Audio]] = OrderedDict()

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
        self, connection: object, spec: Any, data: memoryview,
    ) -> ReplyHistoryAudioLease:
        if not isinstance(spec, dict):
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
        return ReplyHistoryAudioLease(self, audios, [current[ref].uri for ref in refs])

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
        raise ReplyHistoryAudioOverloaded("Reply history audio budget is exhausted")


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


class ReplyHistoryService:
    """One session socket owns the window. A single-use key binds each inference."""

    def __init__(self, max_bytes: int) -> None:
        if max_bytes < 0:
            raise ValueError("Reply history budget must be nonnegative")
        self.cache = ReplyHistoryAudioCache(max_bytes)
        self.pending: dict[str, tuple[ReplyHistoryAudioLease, asyncio.TimerHandle, set[str]]] = {}

    def take(self, key: str) -> ReplyHistoryAudioLease | None:
        entry = self.pending.pop(key, None)
        if entry is None:
            return None
        lease, timer, keys = entry
        timer.cancel()
        keys.discard(key)
        return lease

    def discard(self, key: str) -> None:
        lease = self.take(key)
        if lease is not None:
            lease.release()

    async def serve(self, websocket: WebSocket) -> None:
        await websocket.accept()
        owner = object()
        keys: set[str] = set()
        try:
            while True:
                message, data = await receive_gateway_frame(websocket)
                if "release" in message:
                    key = message["release"]
                    if isinstance(key, str) and key in keys:
                        self.discard(key)
                    continue
                try:
                    if len(keys) >= 64:
                        raise ReplyHistoryAudioOverloaded("too many pending Reply requests")
                    lease = self.cache.restore(owner, message.get("reply_history_audio"), data)
                except ReplyHistoryAudioMissing:
                    await websocket.send_json({"type": "reply.history_audio.miss"})
                except (ReplyHistoryAudioOverloaded, ValueError) as exc:
                    overloaded = isinstance(exc, ReplyHistoryAudioOverloaded)
                    await websocket.send_json({
                        "type": "stage.error",
                        "code": "overloaded" if overloaded else "invalid_request",
                        "detail": str(exc),
                        "retryable": overloaded,
                    })
                else:
                    key = secrets.token_urlsafe(32)
                    keys.add(key)
                    # Bound reservations abandoned before the inference socket opens.
                    timer = asyncio.get_running_loop().call_later(30, self.discard, key)
                    self.pending[key] = lease, timer, keys
                    await websocket.send_json({"type": "history.ready", "key": key})
                finally:
                    del data, message
        except WebSocketDisconnect:
            pass
        except ValueError:
            await websocket.close(code=4400)
        finally:
            for key in tuple(keys):
                self.discard(key)
            self.cache.discard(owner)


def register_reply_history(app: FastAPI) -> ReplyHistoryService:
    service = ReplyHistoryService(int(os.environ.get(
        "SGLANG_OMNI_REPLY_HISTORY_CACHE_BYTES", str(DEFAULT_REPLY_HISTORY_CACHE_BYTES)
    )))
    app.websocket("/v1/chat/completions/realtime/history")(service.serve)

    @app.get("/health/reply-history-audio")
    async def history_health() -> dict[str, int]:
        return service.cache.stats()

    return service
