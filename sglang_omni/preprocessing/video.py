# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic video preprocessing utilities."""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

import av
import librosa
import torch
import xxhash
from qwen_vl_utils import vision_process as qwen_vision
from torchvision import io as torchvision_io
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as tv_f

from sglang_omni.utils.prepared_media_cache import PreparedMediaCache

from .base import MediaIO, _is_url
from .cache_key import compute_media_cache_key
from .resource_connector import global_thread_pool

logger = logging.getLogger(__name__)


class VideoDecodeError(RuntimeError):
    """Raised when video decoding fails."""


class TimelineFrameCache(NamedTuple):
    """Request-local scope for the worker's bounded cache of resized pixels."""

    cache: PreparedMediaCache
    owner: str
    stream_epoch: int


class VideoMediaIO(MediaIO[tuple[torch.Tensor, float, Any | None]]):
    """MediaIO implementation for video files with optional audio extraction."""

    def __init__(
        self,
        *,
        fps: float | None = None,
        max_frames: int | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        total_pixels: int | None = None,
        image_mode: str = "RGB",
        extract_audio: bool = False,
        audio_target_sr: int = 16000,
        timeline_cache: TimelineFrameCache | None = None,
        **kwargs,
    ) -> None:
        """Initialize VideoMediaIO.

        Args:
            fps: Target FPS for video loading.
            max_frames: Optional frame cap passed to the video reader backend.
            min_pixels: Optional lower resize budget per frame.
            max_pixels: Optional upper resize budget per frame.
            total_pixels: Optional total video pixel budget.
            image_mode: Target image mode (default: "RGB").
            extract_audio: If True, extract audio from video and return as third element.
            audio_target_sr: Target sample rate for audio extraction (default: 16000).
            timeline_cache: Optional 1115 session and frame cache.
            **kwargs: Additional arguments (for compatibility with MultiModalResourceConnector).
        """
        super().__init__()
        self.fps = fps
        self.max_frames = max_frames
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.image_mode = image_mode
        self.extract_audio = extract_audio
        self.audio_target_sr = audio_target_sr
        self.timeline_cache = timeline_cache
        self.kwargs = kwargs

    def _load_path(self, filepath: Path) -> tuple[torch.Tensor, float]:
        return load_video_path(
            filepath,
            fps=self.fps,
            max_frames=self.max_frames,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            total_pixels=self.total_pixels,
            timeline_cache=self.timeline_cache,
        )

    def load_bytes(self, data: bytes) -> tuple[torch.Tensor, float, Any | None]:
        """Load video from raw bytes, optionally extracting audio.

        Returns:
            Tuple of (video_tensor, sample_fps, audio_or_None).
            If extract_audio is False, the third element is None.
        """
        # qwen_vision._read_video_torchvision requires a file path,
        # so we need to write to a temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(data)

        try:
            if self.extract_audio:
                # Load video and extract audio from the same file
                video, sample_fps = self._load_path(tmp_path)
                audio = _extract_audio_from_path(tmp_path, self.audio_target_sr)
                return video, sample_fps, audio
            else:
                video, sample_fps = self._load_path(tmp_path)
                return video, sample_fps, None
        finally:
            # Clean up temporary file
            tmp_path.unlink(missing_ok=True)

    def load_base64(
        self,
        media_type: str,
        data: str,
    ) -> tuple[torch.Tensor, float, Any | None]:
        """Load video from base64-encoded data, optionally extracting audio."""
        return self.load_bytes(base64.b64decode(data))

    def load_file(self, filepath: Path) -> tuple[torch.Tensor, float, Any | None]:
        """Load video from a local file path, optionally extracting audio."""
        if self.extract_audio:
            # Load video and extract audio from the same file
            video, sample_fps = self._load_path(filepath)
            audio = _extract_audio_from_path(filepath, self.audio_target_sr)
            return video, sample_fps, audio
        else:
            video, sample_fps = self._load_path(filepath)
            return video, sample_fps, None


async def ensure_video_list_async(
    videos: Any,
    *,
    fps: float | None = None,
    max_frames: int | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    total_pixels: int | None = None,
    image_mode: str = "RGB",
    resource_connector: Any | None = None,
    extract_audio: bool = False,
    audio_target_sr: int = 16000,
) -> tuple[list[Any], list[float] | None, list[Any] | None]:
    """Asynchronously normalize video inputs into a list.

    Args:
        videos: Video input(s) - can be a path, URL, torch Tensor, or list.
        fps: Target FPS for video loading.
        max_frames: Optional frame cap passed to the video reader backend.
        min_pixels: Optional lower resize budget per frame.
        max_pixels: Optional upper resize budget per frame.
        total_pixels: Optional total video pixel budget.
        image_mode: Target image mode (default: "RGB").
        resource_connector: Optional MultiModalResourceConnector instance. If None, uses
                        the global connector.
        extract_audio: If True, extract audio from videos and return as third element.
        audio_target_sr: Target sample rate for audio extraction (default: 16000).

    Returns:
        Tuple of (normalized video list, sample_fps_list or None, extracted_audio_list or None).
        If extract_audio is False, the third element is None.
    """
    if videos is None:
        return [], None, None
    if isinstance(videos, list):
        items = videos
    else:
        items = [videos]
    normalized: list[Any] = []
    sample_fps_list: list[float] = []
    extracted_audios: list[Any] = [] if extract_audio else []
    all_paths = True

    # Import here to avoid circular dependency
    if resource_connector is None:
        from .resource_connector import get_global_resource_connector

        resource_connector = get_global_resource_connector()

    async def _load_video_with_audio(
        video_item: str | Path, is_url: bool
    ) -> tuple[Any, float, Any | None]:
        """Load video and optionally extract audio."""
        loop = asyncio.get_running_loop()

        if is_url:
            # Use fetch_video_async for URL videos, similar to fetch_image_async
            return await resource_connector.fetch_video_async(
                str(video_item),
                fps=fps,
                max_frames=max_frames,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                total_pixels=total_pixels,
                image_mode=image_mode,
                extract_audio=extract_audio,
                audio_target_sr=audio_target_sr,
            )
        else:
            # Local file path
            video_path = Path(video_item)
            if extract_audio:
                video_task = loop.run_in_executor(
                    global_thread_pool,
                    load_video_path,
                    video_path,
                    fps,
                    max_frames,
                    min_pixels,
                    max_pixels,
                    total_pixels,
                )
                audio_task = loop.run_in_executor(
                    global_thread_pool,
                    _extract_audio_from_path,
                    video_path,
                    audio_target_sr,
                )
                (video, sample_fps), audio = await asyncio.gather(
                    video_task, audio_task
                )
                return video, sample_fps, audio
            else:
                video, sample_fps = await loop.run_in_executor(
                    global_thread_pool,
                    load_video_path,
                    video_path,
                    fps,
                    max_frames,
                    min_pixels,
                    max_pixels,
                    total_pixels,
                )
                return video, sample_fps, None

    # Collect coroutines for URL and local file items
    coroutines: list[asyncio.Task[tuple[Any, float, Any | None]] | None] = []
    url_indices: list[int] = []

    # First pass: identify items that need loading
    for idx, video_item in enumerate(items):
        if isinstance(video_item, (str, Path)):
            if _is_url(video_item):
                # Create coroutine for async URL fetching with optional audio extraction
                coro = _load_video_with_audio(video_item, is_url=True)
                task = asyncio.create_task(coro)
                coroutines.append(task)
                url_indices.append(idx)
                normalized.append(None)  # Placeholder for video
                sample_fps_list.append(0.0)  # Placeholder for fps
                if extract_audio:
                    extracted_audios.append(None)  # Placeholder for audio
            elif Path(video_item).exists():
                # Load from local path with optional audio extraction
                coro = _load_video_with_audio(video_item, is_url=False)
                task = asyncio.create_task(coro)
                coroutines.append(task)
                url_indices.append(idx)
                normalized.append(None)  # Placeholder for video
                sample_fps_list.append(0.0)  # Placeholder for fps
                if extract_audio:
                    extracted_audios.append(None)  # Placeholder for audio
            else:
                # Path doesn't exist, treat as already processed
                normalized.append(video_item)
                all_paths = False
                if extract_audio:
                    extracted_audios.append(None)
        else:
            # Already processed (torch Tensor, etc.)
            normalized.append(video_item)
            all_paths = False
            if extract_audio:
                extracted_audios.append(None)

    # Wait for all loads to complete
    if coroutines:
        results = await asyncio.gather(*coroutines)
        # Fill in the results at the correct indices
        for url_idx, (video, sample_fps, audio) in zip(url_indices, results):
            normalized[url_idx] = video
            sample_fps_list[url_idx] = sample_fps
            if extract_audio:
                extracted_audios[url_idx] = audio

    if all_paths:
        return (
            normalized,
            sample_fps_list,
            extracted_audios if extract_audio else None,
        )
    return normalized, None, extracted_audios if extract_audio else None


def _extract_audio_from_path(video_path: Path, target_sr: int) -> Any | None:
    """Extract audio from a video file path."""
    if not _check_if_video_has_audio(video_path):
        return None
    try:
        audio, _ = librosa.load(str(video_path), sr=target_sr)
        return audio
    except Exception as e:
        logger.debug(f"Failed to extract audio from {video_path}: {e}")
        return None


def load_video_path(
    path: str | Path,
    fps: float | None = None,
    max_frames: int | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    total_pixels: int | None = None,
    *,
    timeline_cache: TimelineFrameCache | None = None,
) -> tuple[torch.Tensor, float]:
    """Load a local video into a torch tensor (T, C, H, W) on CPU."""
    path = Path(path)
    ele: dict[str, Any] = {"video": str(path)}
    if fps is not None:
        ele["fps"] = float(fps)
    if max_frames is not None:
        ele["max_frames"] = int(max_frames)
    if min_pixels is not None:
        ele["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        ele["max_pixels"] = int(max_pixels)
    if total_pixels is not None:
        ele["total_pixels"] = int(total_pixels)
    backend = qwen_vision.get_video_reader_backend()
    keep_timeline_frames = os.environ.get("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL") == "direct-1115-v1"
    try:
        if keep_timeline_frames:
            return _read_timeline_video(ele, timeline_cache)
        elif backend == "torchvision" and not callable(
            getattr(torchvision_io, "read_video", None)
        ):
            # torchvision 0.24+ can be installed without the legacy video I/O
            # extension.  PyAV is already a required runtime dependency here
            # and preserves the same linspace sampling contract used by the
            # qwen-vl-utils torchvision/decord readers.
            video, sample_fps = _read_video_pyav(ele)
        else:
            video, sample_fps = qwen_vision.VIDEO_READER_BACKENDS[backend](ele)
    except Exception as backend_exc:
        if keep_timeline_frames or backend == "torchvision":
            raise VideoDecodeError(
                f"Failed to decode video path={path}; video reader failed with "
                f"{type(backend_exc).__name__}: {backend_exc}"
            ) from backend_exc
        logger.warning("Video reader %s failed, falling back to PyAV", backend)
        try:
            video, sample_fps = _read_video_pyav(ele)
        except Exception as fallback_exc:
            raise VideoDecodeError(
                f"Failed to decode video path={path}; {backend} failed with "
                f"{type(backend_exc).__name__}: {backend_exc}; "
                f"PyAV failed with {type(fallback_exc).__name__}: "
                f"{fallback_exc}"
            ) from fallback_exc
    nframes, _, height, width = video.shape
    size = _video_resize_size(ele, nframes, height, width)
    return _resize_frames(video, size).float(), sample_fps


def _video_resize_size(
    ele: dict[str, Any], nframes: int, height: int, width: int
) -> tuple[int, int]:
    min_pixels = ele.get("min_pixels", qwen_vision.VIDEO_MIN_PIXELS)
    total_pixels = ele.get("total_pixels", qwen_vision.VIDEO_TOTAL_PIXELS)
    max_pixels = max(
        min(
            qwen_vision.VIDEO_MAX_PIXELS,
            total_pixels / nframes * qwen_vision.FRAME_FACTOR,
        ),
        int(min_pixels * 1.05),
    )
    max_pixels_supposed = ele.get("max_pixels", max_pixels)
    max_pixels = min(max_pixels_supposed, max_pixels)
    image_factor = int(os.environ.get("PARTIAL30_VIDEO_PATCH_FACTOR", qwen_vision.IMAGE_FACTOR))
    if "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = qwen_vision.smart_resize(
            ele["resized_height"],
            ele["resized_width"],
            factor=image_factor,
        )
    else:
        resized_height, resized_width = qwen_vision.smart_resize(
            height,
            width,
            factor=image_factor,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    return resized_height, resized_width


def _resize_frames(video: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return tv_f.resize(
        video, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True
    )


def _resize_timeline_frames(
    frames: list[av.VideoFrame], size: tuple[int, int]
) -> torch.Tensor:
    converter = av.video.reformatter.VideoReformatter()
    video = torch.stack(
        [
            torch.from_numpy(converter.reformat(frame, format="rgb24").to_ndarray())
            for frame in frames
        ]
    ).permute(0, 3, 1, 2)
    video = video.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    # Match torchvision's uint8 bicubic saturation and rounding exactly.
    return _resize_frames(video, size).clamp_(0, 255).round_()


def _read_timeline_video(
    ele: dict[str, Any], timeline_cache: TimelineFrameCache | None
) -> tuple[torch.Tensor, float]:
    """Validate a complete 1115 window before reusing any resized pixels."""
    with av.open(str(ele["video"]), mode="r") as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate or stream.base_rate or 0)
        frames = []
        for frame in container.decode(stream):
            frames.append(frame)
            if len(frames) > 20:
                break
    if not 2 <= len(frames) <= 20 or abs(rate - 2.0) > 0.01:
        raise ValueError("1115_v1 expects an already sampled 2 FPS window of 2–20 frames")

    height, width = frames[0].height, frames[0].width
    size = _video_resize_size(ele, len(frames), height, width)
    if (
        timeline_cache is None
        or height % 2
        or width % 2
        or any(
            f.format.name != "yuv420p" or (f.height, f.width) != (height, width)
            for f in frames
        )
    ):
        return _resize_timeline_frames(frames, size), rate

    cache, owner, stream_epoch = timeline_cache
    # Frame positions shift at each tick. PyAV's planar array excludes decoder
    # padding. Include both geometry and color metadata in the content key.
    keys = [
        (
            owner,
            stream_epoch,
            height,
            width,
            size,
            f.colorspace,
            f.color_range,
            xxhash.xxh3_128_digest(f.to_ndarray(format="yuv420p")),
        )
        for f in frames
    ]
    pixels = [cache.get(key) for key in keys]
    missing = [i for i, value in enumerate(pixels) if value is None]
    if missing:
        resized = _resize_timeline_frames([frames[i] for i in missing], size)
        for i, value in zip(missing, resized, strict=True):
            # Allocate one compact, independent buffer per frame. Never retain
            # a view into a full float32 window or hand cached storage to HF.
            pixels[i] = value.to(torch.uint8)
            cache.put(keys[i], pixels[i])
    return torch.stack(pixels).float(), rate


def _read_video_pyav(ele: dict[str, Any]) -> tuple[torch.Tensor, float]:
    """Decode through PyAV with qwen-vl-utils-compatible frame sampling."""

    path = str(ele["video"])
    decoded: list[torch.Tensor] = []
    with av.open(path, mode="r") as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate
        video_fps = float(rate) if rate is not None else 0.0
        if video_fps <= 0:
            raise ValueError("PyAV video stream has no positive frame rate")
        for frame in container.decode(stream):
            decoded.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))
    if not decoded:
        raise ValueError("PyAV video stream contains no frames")

    total_frames = len(decoded)
    start_frame, end_frame, selected_range = qwen_vision.calculate_video_frame_range(
        ele,
        total_frames,
        video_fps,
    )
    nframes = qwen_vision.smart_nframes(
        ele,
        total_frames=selected_range,
        video_fps=video_fps,
    )
    indices = (
        torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
    )
    video = torch.stack([decoded[index] for index in indices]).permute(0, 3, 1, 2)
    sample_fps = nframes / max(selected_range, 1e-6) * video_fps
    logger.info(
        "PyAV decoded video path=%s total_frames=%d selected_frames=%d fps=%.3f",
        path,
        total_frames,
        nframes,
        video_fps,
    )
    return video, sample_fps


def build_video_mm_inputs(hf_inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "pixel_values_videos": hf_inputs.get("pixel_values_videos"),
        "video_grid_thw": hf_inputs.get("video_grid_thw"),
        "video_second_per_grid": hf_inputs.get("video_second_per_grid"),
    }


def compute_video_cache_key(
    videos: Any,
    *,
    fps: float | None = None,
    max_frames: int | None = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    total_pixels: int | None = None,
) -> str | None:
    """Compute cache key from raw video inputs + effective decode params.

    Decode params change the resulting frame count and thus the encoder
    output length. They must be part of the cache key — otherwise an entry
    produced under one (fps, max_frames, pixel-limit) tuple could be
    returned for a request with different params, yielding ``video_embeds``
    whose length no longer matches the prompt placeholders.
    """
    base = compute_media_cache_key(videos, prefix="video")
    if base is None:
        return None
    decode_sig = (
        f"|fps={fps}|max_frames={max_frames}"
        f"|min_px={min_pixels}|max_px={max_pixels}|total_px={total_pixels}"
    )
    return base + decode_sig


def _check_if_video_has_audio(video_path: str | Path) -> bool:
    try:
        container = av.open(str(video_path))
        audio_streams = [
            stream for stream in container.streams if stream.type == "audio"
        ]
        container.close()
        return len(audio_streams) > 0
    except Exception as e:
        logger.debug(f"Failed to check audio in video {video_path}: {e}")
        return False
