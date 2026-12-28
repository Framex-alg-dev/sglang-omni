# SPDX-License-Identifier: Apache-2.0
"""Exercise the Event 1115 audio/video path before accepting connections."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from sglang_omni.client.types import GenerateRequest
from sglang_omni.utils.framex_service_logs import new_request_id

from .contracts import CONTRACT_VERSION, MediaKind, TimelineMediaChunk
from .direct_e50 import (
    DirectE50Profile,
    build_direct_e50_prefill_request,
    build_direct_e50_request,
    encode_hc_video_mp4,
)
from .event1115 import EVENT1115_PROTOCOL
from .window import AudioEvidenceStatus, EventDetectionWindow

if TYPE_CHECKING:
    from sglang_omni.client import Client

logger = logging.getLogger(__name__)
_AUDIO = Path(__file__).resolve().parents[2] / "assets" / "audio_encoder_warmup.wav"


def warmup_timeout_from_env() -> float | None:
    enabled = os.environ.get("SGLANG_OMNI_TIMELINE_WARMUP", "0").strip().lower()
    if enabled in {"", "0", "false", "off", "no"}:
        return None
    if enabled not in {"1", "true", "on", "yes"}:
        raise ValueError("SGLANG_OMNI_TIMELINE_WARMUP must be a boolean")
    name = "SGLANG_OMNI_TIMELINE_WARMUP_TIMEOUT_S"
    try:
        timeout = float(os.environ.get(name, "30"))
    except ValueError as exc:
        raise ValueError(f"{name} must be positive and finite") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return timeout


def _warmup_requests(
    model_id: str, session_id: str
) -> tuple[GenerateRequest, list[GenerateRequest]]:
    # The first live window ends at 1 s. Its aligned audio starts at 500 ms.
    jpeg = io.BytesIO()
    with Image.new("RGB", (320, 240), (96, 96, 96)) as image:
        image.save(jpeg, format="JPEG")
    # With a private MoE profile the steady-state prefill can use a different
    # Triton kernel. Exercise it before any live window has a deadline.
    frame_counts = (2, 3, 17) if os.environ.get("SGLANG_MOE_CONFIG_DIR") else (2, 3)
    frames = tuple(
        TimelineMediaChunk(
            session_id=session_id,
            identity_epoch=0,
            stream_epoch=0,
            sequence=i,
            kind=MediaKind.VIDEO,
            start_ms=stamp,
            end_ms=stamp + 500,
            encoding="jpeg",
            payload=jpeg.getvalue(),
        )
        for i, stamp in enumerate(range(500, frame_counts[-1] * 500 + 1, 500), 1)
    )
    # No Agent snapshot exists at startup. Use a private, short prompt and
    # leave the validated per-session prefix prefill to normal session startup.
    profile = DirectE50Profile(
        protocol=EVENT1115_PROTOCOL,
        system_prompt="Detect video events. Return N when no event occurs.",
        user_prompt="",
        prompt_version="timeline-warmup",
        max_tokens=4,
    )
    prefix = build_direct_e50_prefill_request(
        profile=profile,
        model_id=model_id,
        session_id=session_id,
        logical_request_id=new_request_id(),
    )
    # Exercise both the first window and the first one with a history frame.
    # The second step uses a different video length and prompt extension.
    audio = _AUDIO.read_bytes()
    windows = []
    for count in frame_counts:
        selected = frames[:count]
        end_ms = selected[-1].start_ms
        window = EventDetectionWindow(
            start_ms=0,
            current_start_ms=end_ms - 1000,
            end_ms=end_ms,
            history_frames=selected[:-2],
            current_frames=selected[-2:],
            audio_wav=audio,
            audio_status=AudioEvidenceStatus.COMPLETE,
            audio_start_ms=0,
        )
        request = build_direct_e50_request(
            profile=profile,
            model_id=model_id,
            session_id=session_id,
            window=window,
            video_mp4=encode_hc_video_mp4(
                selected, fps=profile.video_fps, preset="ultrafast"
            ),
            retry=False,
            logical_request_id=new_request_id(),
            contract_version=CONTRACT_VERSION,
            observer_epoch=0,
            stream_epoch=0,
        )
        if not request.metadata.get("audios"):
            raise ValueError("Timeline warmup WAV does not cover all windows")
        windows.append(request)
    return prefix, windows


async def warmup_timeline(client: Client, *, model_id: str, timeout_s: float) -> None:
    """Prime the cached-prefix path without publishing events or artifacts."""
    started = time.perf_counter()
    session_id = f"timeline-warmup-{new_request_id()}"
    prefix, windows = _warmup_requests(model_id, session_id)
    request_id = prefix.metadata["logical_request_id"]

    async def run() -> None:
        nonlocal request_id
        # A single uncached completion misses the first cached-prefix extend
        # that follows a normal session's text-only prefill.
        if not await client.prefill_completion_prefix(prefix, request_id=request_id):
            raise RuntimeError("Timeline warmup prefix prefill failed")
        for window in windows:
            request_id = window.metadata["logical_request_id"]
            await client.completion(window, request_id=request_id)

    try:
        await asyncio.wait_for(run(), timeout=timeout_s)
    except (Exception, asyncio.CancelledError):
        # Keep the original timeout, cancellation or inference error. The
        # launcher stops this worker if startup cannot complete.
        try:
            await client.abort_and_wait(request_id)
        except Exception:
            logger.exception("Timeline warmup abort failed")
        try:
            await client.release_session_cache(session_id)
        except Exception:
            logger.exception("Timeline warmup cache release failed")
        raise
    released = await client.release_session_cache(session_id)
    if not released["success"]:
        raise RuntimeError("Timeline warmup cache release failed")
    logger.info(
        "[TIMELINE_WARMUP] completed elapsed_ms=%.1f",
        (time.perf_counter() - started) * 1000,
    )
