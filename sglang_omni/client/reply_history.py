# SPDX-License-Identifier: Apache-2.0
"""Build incremental WAV uploads for the inference-session Gateway."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import struct
from collections.abc import Awaitable, Callable, Sequence

from sglang_omni.serve.history_audio_wire import MAX_REPLY_HISTORY_AUDIO_BYTES


def _frame(request: dict, refs: list[str], uploads: dict[str, bytes]) -> str | bytes:
    spec = {
        "refs": refs,
        "uploads": [[ref, len(wav)] for ref, wav in uploads.items()],
    }
    header = json.dumps(
        {**request, "reply_history_audio": spec},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    if not uploads:
        return header
    raw = header.encode("utf-8")
    return b"".join((struct.pack("!I", len(raw)), raw, *uploads.values()))


class ReplyAudioWindow:
    """One window per Gateway connection. Recreate it on reconnect.

    Pass session.ready.reply_history_audio_bytes as max_bytes, or zero for
    inline audio on a legacy connection. Only confirmed digests are retained.
    """

    def __init__(self, max_bytes: int) -> None:
        if (
            type(max_bytes) is not int
            or not 0 <= max_bytes <= MAX_REPLY_HISTORY_AUDIO_BYTES
        ):
            raise ValueError("invalid Reply history audio limit")
        self._max_bytes = max_bytes
        self._confirmed: set[str] = set()
        self._lock = asyncio.Lock()

    async def submit(
        self,
        request: dict,
        wavs: Sequence[bytes],
        exchange: Callable[[str | bytes], Awaitable[dict]],
        *,
        deadline: float,
    ) -> dict:
        """Submit one Reply using complete WAVs in model slot order.

        exchange sends a frame and routes the first matching stage.accepted,
        stage.error or reply.history_audio.miss back to this call. Responses
        after acceptance belong to the caller. The absolute loop.time()
        deadline includes waiting for this window and one pre-acceptance retry.
        """
        request_id = request.get("request_id")
        payload = request.get("payload")
        if (
            request.get("type") != "stage.request"
            or request.get("stage") != "reply"
            or not isinstance(request_id, str)
            or not request_id
            or not isinstance(payload, dict)
            or "audios" in payload
            or "reply_history_audio" in request
        ):
            raise ValueError(
                "expected a Reply stage.request without inline or history audio"
            )
        if not all(isinstance(wav, bytes) and wav for wav in wavs):
            raise ValueError("expected nonempty WAV bytes for each audio slot")
        if self._max_bytes and sum(map(len, wavs)) > self._max_bytes:
            raise ValueError("Reply history audio exceeds its byte limit")

        loop = asyncio.get_running_loop()

        async def send(frame: str | bytes) -> dict:
            if loop.time() >= deadline:
                raise asyncio.TimeoutError
            response = await exchange(frame)
            if response.get("request_id") != request_id or response.get("type") not in (
                "stage.accepted",
                "stage.error",
                "reply.history_audio.miss",
            ):
                raise ValueError("unexpected Reply acknowledgement")
            return response

        async def submit_locked() -> dict:
            async with self._lock:
                if not self._max_bytes:
                    audios = [
                        "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
                        for wav in wavs
                    ]
                    body = {**request, "payload": {**payload, "audios": audios}}
                    return await send(
                        json.dumps(body, ensure_ascii=False, separators=(",", ":"))
                    )

                refs = [hashlib.sha256(wav).hexdigest() for wav in wavs]
                unique = dict(zip(refs, wavs))
                new = {k: v for k, v in unique.items() if k not in self._confirmed}
                response = await send(_frame(request, refs, new))
                if response["type"] == "reply.history_audio.miss":
                    self._confirmed.clear()
                    response = await send(_frame(request, refs, unique))
                if response["type"] == "stage.accepted":
                    self._confirmed = set(refs)
                return response

        return await asyncio.wait_for(submit_locked(), timeout=deadline - loop.time())
