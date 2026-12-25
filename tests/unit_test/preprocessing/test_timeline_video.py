# SPDX-License-Identifier: Apache-2.0
"""Check Event 1115 decoding and resizing against the original pixel path."""

import av
import pytest
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tv_f

from sglang_omni.preprocessing import video


def _write_clip(path, count):
    rng = torch.Generator().manual_seed(1115)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=2)
        stream.height, stream.width = 32, 48
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "0", "preset": "ultrafast"}
        for i in range(count):
            rgb = torch.randint(256, (32, 48, 3), generator=rng, dtype=torch.uint8)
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
