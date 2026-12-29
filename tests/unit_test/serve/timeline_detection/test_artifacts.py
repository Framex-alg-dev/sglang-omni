# SPDX-License-Identifier: Apache-2.0
"""Verify that the event writer archives the first call of a session."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

from sglang_omni.client.types import GenerateRequest
from sglang_omni.serve.agent_prompt_snapshot import decode_timeline_prompt_snapshot
from sglang_omni.serve.timeline_detection import artifacts
from sglang_omni.serve.timeline_detection.contracts import TimelineSessionStart
from sglang_omni.serve.timeline_detection.window import (
    AudioEvidenceStatus,
    EventDetectionWindow,
)
from tests.unit_test.serve.test_agent_prompt_snapshot import _timeline_snapshot


def _recorder(root, snapshot=None):
    start = TimelineSessionStart(
        session_id="test-session",
        identity_epoch=1,
        stream_epoch=0,
        audio_format="pcm_s16le/16000/1",
        video_format="image/jpeg",
        model_id="event-model",
        prompt_snapshot=snapshot,
    )
    return artifacts.TimelineArtifactRecorder(
        root=root, start=start, model_version="event", prompt_version="v1", mode="events"
    )


def _record_event(recorder, end_ms: int) -> Path:
    window = EventDetectionWindow(
        start_ms=0,
        current_start_ms=end_ms - 1000,
        end_ms=end_ms,
        history_frames=(),
        current_frames=(),
        audio_wav=None,
        audio_status=AudioEvidenceStatus.MISSING,
    )
    call = recorder.record_event_call(
        stream_epoch=0,
        window=window,
        attempt=1,
        request=GenerateRequest(model="event-model", prompt="detect events"),
        video_mp4=b"video",
        image_jpegs=(),
        audio_wav=None,
        result={"event_ids": ["E1"]},
    )
    assert call is not None
    return call


def test_first_event_preserves_immutable_prompt_snapshot(tmp_path):
    raw = _timeline_snapshot()
    snapshot = decode_timeline_prompt_snapshot(raw)
    recorder = _recorder(tmp_path, snapshot)
    try:
        call = _record_event(recorder, 1000)
    finally:
        recorder.close()

    session = json.loads((call.parent / "session.json").read_bytes())["session"]
    assert session["prompt_snapshot"] == {k: v for k, v in raw.items() if k != "consumer"}
    assert isinstance(snapshot.item_sha256, MappingProxyType)
    assert snapshot.item_sha256 == raw["item_sha256"]
    assert (call / "input" / "video.mp4").read_bytes() == b"video"
    assert json.loads((call / "request.json").read_bytes())["window"]["end_ms"] == 1000
    assert json.loads((call / "result.json").read_bytes())["event_ids"] == ["E1"]
    assert (call / "ready.json").is_file()


def test_next_event_retries_failed_session_metadata(tmp_path, monkeypatch):
    write_json = artifacts._atomic_json
    failed = False

    def fail_once(path, data):
        nonlocal failed
        if path.name == "session.json" and not failed:
            failed = True
            raise OSError("temporary metadata write failure")
        write_json(path, data)

    monkeypatch.setattr(artifacts, "_atomic_json", fail_once)
    recorder = _recorder(tmp_path)
    try:
        first = _record_event(recorder, 1000)
        second = _record_event(recorder, 1500)
    finally:
        recorder.close()

    assert failed
    assert not (first / "ready.json").exists()
    session = json.loads((second.parent / "session.json").read_bytes())["session"]
    assert session["prompt_snapshot"] is None
    assert (second / "ready.json").is_file()
