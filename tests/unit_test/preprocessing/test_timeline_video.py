# SPDX-License-Identifier: Apache-2.0
"""Check Event 1115 decoding and resizing against the original pixel path."""

import base64
from unittest.mock import patch

import av
import pytest
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tv_f

from sglang_omni.preprocessing import video
from sglang_omni.utils.prepared_media_cache import PreparedMediaCache


def _write_clip(path, count, *, start=0, rate=2):
    rng = torch.Generator().manual_seed(1115)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.height, stream.width = 32, 48
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0", "preset": "ultrafast"}
        for i in range(start + count):
            rgb = torch.randint(256, (32, 48, 3), generator=rng, dtype=torch.uint8)
            if i < start:
                continue
            # Moving black/white edge exercises bicubic overshoot and frame order.
            rgb[:8, : 12 + i] = 0
            rgb[:8, 12 + i :] = 255
            frame = av.VideoFrame.from_ndarray(rgb.numpy(), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.mark.parametrize("count", [2, 20])
@pytest.mark.parametrize("size", [(32, 48), (56, 84), (16, 28)])
def test_timeline_pixels_match_original(tmp_path, monkeypatch, count, size):
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", "direct-1115-v1")
    monkeypatch.setattr(video.qwen_vision, "smart_resize", lambda *a, **kw: size)
    path = tmp_path / "window.mp4"
    _write_clip(path, count)
    with av.open(str(path)) as container:
        frames = [
            torch.from_numpy(frame.to_ndarray(format="rgb24"))
            for frame in container.decode(video=0)
        ]
    expected = tv_f.resize(
        torch.stack(frames).permute(0, 3, 1, 2),
        list(size),
        interpolation=InterpolationMode.BICUBIC,
        antialias=True,
    ).float()

    actual, fps = video.load_video_path(path, fps=2, max_frames=20)
    assert fps == 2.0
    assert actual.shape == (count, 3, *size)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)


def test_other_protocols_preserve_fractional_pixels(monkeypatch):
    monkeypatch.delenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", raising=False)
    pixels = torch.full((4, 3, 32, 48), 0.25)
    monkeypatch.setattr(video.qwen_vision, "get_video_reader_backend", lambda: "test")
    monkeypatch.setitem(
        video.qwen_vision.VIDEO_READER_BACKENDS, "test", lambda _: (pixels, 4.0)
    )
    monkeypatch.setattr(video.qwen_vision, "smart_resize", lambda *a, **kw: (32, 48))

    actual, fps = video.load_video_path("other.mp4")
    assert fps == 4.0
    assert torch.equal(actual, torch.full_like(pixels, 0.25))


def test_timeline_sliding_cache_reuses_only_matching_frames(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", "direct-1115-v1")
    monkeypatch.setattr(video.qwen_vision, "smart_resize", lambda *a, **kw: (28, 28))
    first, second = tmp_path / "a.mp4", tmp_path / "b.mp4"
    _write_clip(first, 20)
    _write_clip(second, 20, start=1)
    cache = PreparedMediaCache()
    scope = video.TimelineFrameCache(cache, "alice", 1)
    expected, _ = video.load_video_path(second)
    resize = video._resize_timeline_frames
    with patch.object(video, "_resize_timeline_frames", wraps=resize) as observed:
        old, _ = video.load_video_path(first, timeline_cache=scope)
        old.zero_()
        actual, fps = video.load_video_path(second, timeline_cache=scope)
        assert fps == 2 and torch.equal(actual, expected)
        assert [len(c.args[0]) for c in observed.call_args_list] == [20, 1]
        assert cache.current_bytes == 21 * 3 * 28 * 28
        actual.zero_()
        replay, _ = video.load_video_path(second, timeline_cache=scope)
        assert torch.equal(replay, expected)
        assert observed.call_count == 2


def test_timeline_frame_scope_and_resize_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", "direct-1115-v1")
    path = tmp_path / "test.mp4"
    _write_clip(path, 4)
    size = (56, 84)
    monkeypatch.setattr(video.qwen_vision, "smart_resize", lambda *a, **kw: size)
    cache = PreparedMediaCache()
    scope = video.TimelineFrameCache(cache, "alice", 1)
    resize = video._resize_timeline_frames
    with patch.object(video, "_resize_timeline_frames", wraps=resize) as observed:
        for key in (scope, scope._replace(owner="bob"), scope._replace(stream_epoch=2)):
            video.load_video_path(path, timeline_cache=key)
        assert observed.call_count == 3
        size = (16, 28)
        changed, _ = video.load_video_path(path, timeline_cache=scope)
        assert observed.call_count == 4
        assert changed.shape == (4, 3, *size)
        cache.release_session("alice")
        retained = cache.current_bytes
        video.load_video_path(path, timeline_cache=scope)
        assert observed.call_count == 5
        assert cache.current_bytes == retained == 4 * 3 * 56 * 84


@pytest.mark.parametrize("count,rate", [(1, 2), (21, 2), (4, 3)])
def test_timeline_invalid_window_does_not_fill_cache(tmp_path, monkeypatch, count, rate):
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", "direct-1115-v1")
    path = tmp_path / "invalid.mp4"
    _write_clip(path, count, rate=rate)
    cache = PreparedMediaCache()
    with pytest.raises(video.VideoDecodeError, match="1115_v1"):
        video.load_video_path(path, timeline_cache=video.TimelineFrameCache(cache, "s", 1))
    assert cache.current_bytes == 0


@pytest.mark.asyncio
async def test_timeline_cache_only_handles_single_inline_video(tmp_path, monkeypatch):
    from sglang_omni.models.qwen3_omni.components.preprocessor import Qwen3OmniPreprocessor

    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", "direct-1115-v1")
    monkeypatch.setattr(video.qwen_vision, "smart_resize", lambda *a, **kw: (28, 28))
    path = tmp_path / "inline.mp4"
    _write_clip(path, 4)
    inputs = ["data:video/mp4;base64," + base64.b64encode(path.read_bytes()).decode()]
    proc = Qwen3OmniPreprocessor.__new__(Qwen3OmniPreprocessor)
    proc._timeline_frames = PreparedMediaCache()
    meta = {"session_instance_id": "s", "stream_epoch": 4, "task": "timeline_detection"}
    connect = proc._timeline_video_connector
    assert connect(inputs, {}) is None
    assert connect(inputs, {**meta, "task": "session_reply"}) is None
    assert connect(["https://example.org/other.mp4"], meta) is None
    assert connect(inputs * 2, meta) is None
    connector = connect(inputs, meta)
    expected, _ = video.load_video_path(path)
    actual, fps, audio = await video.ensure_video_list_async(
        inputs, resource_connector=connector
    )
    assert audio is None and fps == [2.0]
    assert torch.equal(actual[0], expected)
    assert proc._timeline_frames.current_bytes == 4 * 3 * 28 * 28


def test_timeline_odd_yuv_size_bypasses_planar_digest(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    container = MagicMock()
    container.__enter__.return_value = container
    container.streams.video = [SimpleNamespace(average_rate=2)]
    frames = [av.VideoFrame(47, 31, "yuv420p") for _ in range(2)]
    container.decode.return_value = frames
    monkeypatch.setattr(video.av, "open", lambda *a, **kw: container)
    monkeypatch.setattr(video.qwen_vision, "smart_resize", lambda *a, **kw: (28, 56))
    expected = torch.zeros(2, 3, 28, 56)
    scope = video.TimelineFrameCache(PreparedMediaCache(), "a", 1)
    with patch.object(video, "_resize_timeline_frames", return_value=expected) as resize:
        result, fps = video._read_timeline_video({"video": "odd.mp4"}, scope)
    resize.assert_called_once_with(frames, (28, 56))
    assert result is expected and fps == 2
    assert scope.cache.current_bytes == 0
