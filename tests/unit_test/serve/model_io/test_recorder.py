import base64
import json
import logging
import threading
import time
from pathlib import Path

from sglang_omni.serve.model_io import recorder as recorder_module
from sglang_omni.serve.model_io.recorder import ModelIORecorder


def _wait_for_ready(root: Path) -> Path:
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        matches = list(
            root.glob("*/dt=*/root=*/turn=*/request=*/invocation=*/ready.json")
        )
        if matches:
            return matches[0]
        time.sleep(0.01)
    raise AssertionError("archive writer did not produce ready.json")


def test_recorder_extracts_inline_media_and_commits_manifest_last(
    tmp_path: Path, monkeypatch
) -> None:
    events = []
    monkeypatch.setattr(
        "sglang_omni.serve.model_io.recorder.emit_service_event",
        lambda *args, **kwargs: events.append((args, kwargs)),
    )
    recorder = ModelIORecorder(tmp_path, queue_size=2, max_bytes=1_000_000)
    audio = b"RIFF-test-audio"
    assert recorder.record(
        stage="router",
        input_value={
            "messages": [{"role": "user", "content": "hello"}],
            "metadata": {
                "audios": ["data:audio/wav;base64," + base64.b64encode(audio).decode()]
            },
        },
        output_value={
            "text": "0",
            "audio": {"data": base64.b64encode(audio).decode()},
        },
        context={
            "request_id": "req_1",
            "root_session_id": "session_1",
            "agent_session_id": "agent_session_1",
            "turn_id": "turn_1",
            "model_id": "router-model",
            "model_version": "v1",
        },
        started_at=1_800_000_000,
        completed_at=1_800_000_001,
        invocation_id="inv_1",
    )
    ready_path = _wait_for_ready(tmp_path)
    call_dir = ready_path.parent
    ready = json.loads(ready_path.read_text())
    manifest = json.loads((call_dir / "manifest.json").read_text())
    request = json.loads((call_dir / "input/request.json").read_text())
    result = json.loads((call_dir / "output/result.json").read_text())
    media_ref = request["metadata"]["audios"][0]

    assert manifest["schema_version"] == "omni-model-io.v1"
    assert manifest["root_session_id"] == "session_1"
    assert manifest["turn_id"] == "turn_1"
    assert manifest["duration_ms"] == 1000.0
    assert ready["manifest_path"] == "manifest.json"
    assert (call_dir / media_ref["$media"]).read_bytes() == audio
    assert (call_dir / result["audio"]["data"]["$media"]).read_bytes() == audio
    assert "base64" not in (call_dir / "input/request.json").read_text()
    recorder.close()
    archive_event = next(event for event in events if event[0][1] == "artifact.archive.persisted")
    assert archive_event[1]["agent_session_id"] == "agent_session_1"


def test_action_archive_keeps_batch_and_channel_for_the_uploader(tmp_path: Path, monkeypatch) -> None:
    events = []
    monkeypatch.setattr(
        "sglang_omni.serve.model_io.recorder.emit_service_event",
        lambda _, event, **fields: events.append((event, fields)),
    )
    recorder = ModelIORecorder(tmp_path, queue_size=2, max_bytes=100_000)
    try:
        assert recorder.record(stage="action", input_value={}, output_value={},
                               context={"action_batch_id": "action_batch_1", "channel": "expression"})
        manifest = json.loads((_wait_for_ready(tmp_path).parent / "manifest.json").read_text())
    finally:
        recorder.close()
    assert (manifest["action_batch_id"], manifest["channel"]) == ("action_batch_1", "expression")
    event = next(fields for name, fields in events if name == "artifact.archive.persisted")
    assert (event["action_batch_id"], event["channel"]) == ("action_batch_1", "expression")


def test_disabled_recorder_is_fail_open() -> None:
    recorder = ModelIORecorder(None)
    assert not recorder.record(
        stage="reply",
        input_value={},
        output_value={},
        context={},
    )


def test_close_drains_a_full_queue_and_joins_writer(tmp_path, monkeypatch) -> None:
    events = []
    monkeypatch.setattr(
        "sglang_omni.serve.model_io.recorder.emit_service_event",
        lambda _, event, **fields: events.append((event, fields)),
    )
    recorder = ModelIORecorder(tmp_path, queue_size=1)
    write_started = threading.Event()
    release_write = threading.Event()
    original_write = recorder._write

    def blocked_write(item):
        write_started.set()
        assert release_write.wait(2)
        original_write(item)

    monkeypatch.setattr(recorder, "_write", blocked_write)
    assert recorder.record(
        stage="reply", input_value={"index": 1}, output_value={},
        context={"session_id": "session", "turn_id": "turn"},
    )
    assert write_started.wait(2)
    assert recorder.record(
        stage="reply", input_value={"index": 2}, output_value={},
        context={"session_id": "session", "turn_id": "turn"},
    )

    for index in range(4):
        assert not recorder.record(
            stage="reply", input_value={}, output_value={},
            context={"request_id": f"dropped-{index}", "turn_id": "turn"},
        )
    assert not events
    closer = threading.Thread(target=lambda: recorder.close(timeout=2))
    closer.start()
    release_write.set()
    closer.join(2)

    assert not closer.is_alive()
    assert recorder._thread is not None and not recorder._thread.is_alive()
    assert recorder._queue.empty()
    assert len(list(tmp_path.rglob("ready.json"))) == 2
    drop, = [fields for event, fields in events if event == "artifact.archive.dropped"]
    assert drop["reason"] == "queue_full"
    assert drop["dropped_count"] == 4
    assert drop["request_id"] == "dropped-0"
    assert drop["level"] == logging.WARNING


def test_local_byte_cap_reports_drops_when_closing(tmp_path, monkeypatch) -> None:
    events = []
    monkeypatch.setattr(
        "sglang_omni.serve.model_io.recorder.emit_service_event",
        lambda _, event, **fields: events.append((event, fields)),
    )
    (tmp_path / "existing").write_bytes(b"filled")
    recorder = ModelIORecorder(tmp_path, queue_size=4, max_bytes=1)
    try:
        for _ in range(3):
            assert recorder.record(
                stage="event", input_value={}, output_value={},
                context={"request_id": "invalid ID", "session_id": "valid-session"},
            )
    finally:
        assert recorder.close()
    drops = [fields for event, fields in events if event == "artifact.archive.dropped"]
    assert sum(item["dropped_count"] for item in drops) == 3
    assert {item["reason"] for item in drops} == {"local_byte_cap"}
    assert all(item["request_id"] is None and item["root_session_id"] == "valid-session" for item in drops)


def test_failed_bundle_is_removed_before_the_next_archive(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(
        recorder_module, "emit_service_event",
        lambda _, event, **fields: events.append((event, fields)),
    )
    write_json = recorder_module._atomic_json

    def fail_first_request_write(path, value):
        if path.name == "request.json" and "invocation=failed" in path.parts:
            assert list(path.parent.parent.glob("media/*.wav"))
            raise OSError("transient spool write failure")
        return write_json(path, value)

    monkeypatch.setattr(recorder_module, "_atomic_json", fail_first_request_write)
    recorder = ModelIORecorder(tmp_path, max_bytes=4096)
    audio = base64.b64encode(bytes(8192)).decode()
    try:
        assert recorder.record(
            stage="reply", input_value={"audios": [f"data:audio/wav;base64,{audio}"]},
            output_value={}, context={"request_id": "failed-request"}, invocation_id="failed",
        )
        assert recorder.record(
            stage="reply", input_value={}, output_value={},
            context={"request_id": "next-request"}, invocation_id="next",
        )
    finally:
        assert recorder.close()

    assert not list(tmp_path.rglob("invocation=failed"))
    ready, = tmp_path.rglob("ready.json")
    assert ready.parent.name == "invocation=next"
    assert [event for event, _ in events] == [
        "artifact.archive.failed", "artifact.archive.persisted",
    ]


def test_spool_usage_reuses_scan_below_cap_and_rechecks_near_cap(tmp_path, monkeypatch):
    limit = 16 * 1024**3
    scans = iter((limit // 2, limit, limit // 2))
    monkeypatch.setattr(recorder_module, "_tree_bytes", lambda _: next(scans))
    recorder = ModelIORecorder(None, max_bytes=limit)
    recorder.root = tmp_path

    assert not recorder._at_local_byte_cap()
    assert not recorder._at_local_byte_cap()
    recorder._spool_bytes = limit - 1024
    assert recorder._at_local_byte_cap()
    assert recorder._at_local_byte_cap()
    recorder._usage_refresh_at = 0.0
    assert not recorder._at_local_byte_cap()


def test_spool_scan_excludes_symbolic_links(tmp_path):
    direct = tmp_path / "archive"
    direct.mkdir()
    (direct / "ready.json").write_bytes(b"ready")
    (tmp_path / "archive-link").symlink_to(direct, target_is_directory=True)
    (tmp_path / "file-link").symlink_to(direct / "ready.json")
    assert recorder_module._tree_bytes(tmp_path) == len(b"ready")


def test_close_reports_timeout_without_losing_stop_request(tmp_path, monkeypatch) -> None:
    recorder = ModelIORecorder(tmp_path, queue_size=1)
    write_started = threading.Event()
    release_write = threading.Event()
    original_write = recorder._write

    def blocked_write(item):
        write_started.set()
        assert release_write.wait(2)
        original_write(item)

    monkeypatch.setattr(recorder, "_write", blocked_write)
    assert recorder.record(
        stage="reply", input_value={}, output_value={},
        context={"session_id": "session", "turn_id": "turn"},
    )
    assert write_started.wait(2)

    assert recorder.close(timeout=0.01) is False
    release_write.set()
    assert recorder._thread is not None
    recorder._thread.join(2)
    assert not recorder._thread.is_alive()
