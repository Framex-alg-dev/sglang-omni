# SPDX-License-Identifier: Apache-2.0
"""Audio input equivalence on inline and leased history paths."""

import asyncio
import base64
import hashlib
import io
import struct
import wave

import numpy as np
import pytest

from sglang_omni.preprocessing.audio import AudioMediaIO
from sglang_omni.serve.reply_history_audio import ReplyHistoryService


def _wav(samples, rate):
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "none"))
        writer.writeframes(samples.tobytes())
    return output.getvalue()


@pytest.mark.parametrize("rate", [16000, 24000, 44100, 48000])
def test_pcm16_inline_matches_original_linear_interpolation(rate):
    pcm = np.arange(-32768, 32768, dtype="<i2")
    wav = _wav(pcm, rate)
    data = base64.b64encode(wav).decode()
    samples = pcm.astype(np.float32) / 32768.0
    expected = np.interp(
        np.linspace(0, len(pcm) - 1, round(len(pcm) / rate * 16000)),
        np.arange(len(pcm)),
        samples,
    ).astype(np.float32)
    for encoded in (data, data[:7] + "\r\n" + data[7:]):
        actual, sr = AudioMediaIO().load_base64("audio/wav", encoded)
        assert sr == 16000
        np.testing.assert_array_equal(actual, expected)


def test_inline_invalid_base64_rejected():
    with pytest.raises(ValueError):
        AudioMediaIO().load_base64("audio/wav", "A")


@pytest.mark.parametrize(
    "tag,bits,dtype", [(1, 32, "<i4"), (3, 32, "<f4"), (3, 64, "<f8")]
)
def test_stereo_wav_with_odd_metadata(tag, bits, dtype):
    audio = np.array([[0.25, 0.5], [-0.25, -1.0]], dtype=np.float32)
    data = (audio * (2**31 if tag == 1 else 1)).astype(dtype).tobytes()
    fmt = struct.pack("<HHIIHH", tag, 2, 16000, 4000 * bits, bits // 4, bits)
    chunks = b"JUNK\1\0\0\0x\0fmt " + struct.pack("<I", len(fmt)) + fmt
    chunks += b"data" + struct.pack("<I", len(data)) + data
    wav = b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks
    actual, _ = AudioMediaIO().load_bytes(wav)
    np.testing.assert_array_equal(actual, audio.mean(axis=1))


def test_unclaimed_history_key_expires_without_invalidating_live_window(monkeypatch):
    async def check():
        service = ReplyHistoryService(1024)
        wav = _wav(np.array([123, -123], dtype="<i2"), 16000)
        ref = hashlib.sha256(wav).hexdigest()
        timers = []
        loop = asyncio.get_running_loop()
        call_later = loop.call_later

        def record(delay, callback, *args, **kwargs):
            if callback == service.discard:
                timers.append((delay, callback, args))
            return call_later(delay, callback, *args, **kwargs)

        monkeypatch.setattr(loop, "call_later", record)
        frames = iter(
            [
                {"type": "websocket.receive", "bytes": _upload(wav, ref)},
                {"type": "websocket.disconnect"},
            ]
        )

        class Socket:
            async def accept(self):
                pass

            async def receive(self):
                return next(frames)

            async def send_json(self, event):
                assert event["type"] == "history.ready"
                delay, expire, args = timers.pop()
                assert delay == 30
                expire(*args)
                assert service.take(event["key"]) is None
                assert service.cache.stats()["windows"] == 1

        await service.serve(Socket())
        assert service.cache.used_bytes == 0
        assert not service.pending

    asyncio.run(check())


def _upload(wav, ref):
    from sglang_omni.serve.history_audio_wire import history_frame

    return history_frame({"refs": [ref], "uploads": [[ref, len(wav)]]}, memoryview(wav))
