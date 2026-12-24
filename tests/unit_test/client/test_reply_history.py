# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import json

import pytest

from sglang_omni.client.reply_history import ReplyAudioWindow
from sglang_omni.serve.history_audio_wire import receive_gateway_frame
from sglang_omni.serve.reply_history_audio import (
    ReplyHistoryAudioCache,
    ReplyHistoryAudioMissing,
)


def _request(rid="reply"):
    return {
        "type": "stage.request",
        "stage": "reply",
        "request_id": rid,
        "payload": {"text": "你好"},
    }


def _submit(window, wavs, exchange, rid="reply"):
    return window.submit(
        _request(rid), wavs, exchange, deadline=asyncio.get_running_loop().time() + 5
    )


def test_incremental_frames_restore_order_and_recover_a_missing_window():
    async def run():
        cache = ReplyHistoryAudioCache(4096)
        connection = object()
        uploads, restored = [], []

        async def exchange(frame):
            class Socket:
                async def receive(self):
                    key = "text" if isinstance(frame, str) else "bytes"
                    return {"type": "websocket.receive", key: frame}

            message, data = await receive_gateway_frame(Socket())
            manifest = message.pop("reply_history_audio")
            rid = message["request_id"]
            assert message == _request(rid)
            uploads.append((rid, bytes(data)))
            try:
                lease = cache.restore(connection, manifest, data)
            except ReplyHistoryAudioMissing:
                return {"type": "reply.history_audio.miss", "request_id": rid}
            payload = message["payload"]
            lease.attach(payload)
            restored.append(
                [base64.b64decode(uri.split(",")[1]) for uri in payload["audios"]]
            )
            lease.release()
            return {"type": "stage.accepted", "request_id": rid}

        a, b, c = b"first", b"second", b"third"
        window = ReplyAudioWindow(1024)
        await _submit(window, [a, b, a], exchange, "first")
        await _submit(window, [b, c, b], exchange, "append")
        await _submit(window, [c, b], exchange, "hit")
        cache.discard(connection)
        await _submit(window, [b, a, b], exchange, "recover")
        await _submit(window, [], exchange, "release")
        assert uploads == [
            ("first", a + b),
            ("append", c),
            ("hit", b""),
            ("recover", a),
            ("recover", b + a),
            ("release", b""),
        ]
        assert restored == [[a, b, a], [b, c, b], [c, b], [b, a, b], []]
        assert cache.used_bytes == 0

    asyncio.run(run())


@pytest.mark.parametrize(
    "event", ["stage.error", "reply.history_audio.miss", "wrong-id"]
)
def test_only_retry_a_matching_miss_once(event):
    async def run():
        frames = []

        async def exchange(frame):
            frames.append(frame)
            if event == "wrong-id":
                return {"type": "reply.history_audio.miss", "request_id": "other"}
            return {"type": event, "request_id": "reply"}

        window = ReplyAudioWindow(1024)
        if event == "wrong-id":
            with pytest.raises(ValueError, match="acknowledgement"):
                await _submit(window, [b"a"], exchange)
        else:
            assert (await _submit(window, [b"a"], exchange))["type"] == event
        assert len(frames) == (2 if event == "reply.history_audio.miss" else 1)

    asyncio.run(run())


def test_timeout_and_connection_errors_never_replay_or_confirm_uploads():
    async def run():
        window = ReplyAudioWindow(1024)
        frames = []

        async def exchange(frame):
            frames.append(frame)
            if len(frames) == 1:
                raise ConnectionError
            await asyncio.Event().wait()

        with pytest.raises(ConnectionError):
            await _submit(window, [b"a"], exchange)
        with pytest.raises(asyncio.TimeoutError):
            await window.submit(
                _request(),
                [b"a"],
                exchange,
                deadline=asyncio.get_running_loop().time() + 0.05,
            )
        assert len(frames) == 2
        assert isinstance(frames[0], bytes) and frames[0] == frames[1]

    asyncio.run(run())


def test_concurrent_window_submissions_wait_for_matching_acceptance():
    async def run():
        window = ReplyAudioWindow(1024)
        frames = []

        async def exchange(frame):
            frames.append(frame)
            rid = str(len(frames))
            await asyncio.sleep(0)
            return {"type": "stage.accepted", "request_id": rid}

        await asyncio.gather(
            _submit(window, [b"a"], exchange, "1"),
            _submit(window, [b"a"], exchange, "2"),
        )
        await _submit(ReplyAudioWindow(1024), [b"a"], exchange, "3")
        assert list(map(type, frames)) == [bytes, str, bytes]

    asyncio.run(run())


def test_slot_limit_includes_duplicates_and_legacy_inline_does_not_mutate_request():
    async def run():
        request = _request()
        frames = []

        async def exchange(frame):
            frames.append(frame)
            return {"type": "stage.accepted", "request_id": "reply"}

        with pytest.raises(ValueError, match="byte limit"):
            await _submit(ReplyAudioWindow(3), [b"ab", b"ab"], exchange)
        deadline = asyncio.get_running_loop().time() + 5
        await ReplyAudioWindow(0).submit(
            request, [b"ab", b"ab"], exchange, deadline=deadline
        )
        assert request == _request()
        assert len(frames) == 1 and isinstance(frames[0], str)
        expected = _request()
        expected["payload"]["audios"] = ["data:audio/wav;base64,YWI="] * 2
        assert json.loads(frames[0]) == expected

    asyncio.run(run())
