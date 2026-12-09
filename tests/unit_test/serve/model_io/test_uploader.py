import hashlib
import json
import os
from pathlib import Path

from sglang_omni.serve.model_io import uploader
from sglang_omni.serve.model_io.spool import tree_bytes
from sglang_omni.serve.model_io.uploader import upload_pending


class FakeCOSClient:
    def __init__(self) -> None:
        self.uploads: list[dict[str, object]] = []

    def upload_file(self, **kwargs: object) -> None:
        self.uploads.append(kwargs)


def _write_bundle(root: Path, invocation: str = "inv_1", *, padding: int = 0) -> Path:
    call_dir = (
        root
        / "action"
        / "dt=2027-01-15"
        / "root=session_1"
        / "turn=turn_1"
        / "request=req_1"
        / f"invocation={invocation}"
    )
    payload_path = call_dir / "input/request.json"
    payload_path.parent.mkdir(parents=True)
    payload_path.write_text(json.dumps({"prompt": "hello" + "x" * padding}) + "\n")
    payload = payload_path.read_bytes()
    manifest = {
        "schema_version": "omni-model-io.v1",
        "artifact_id": invocation,
        "stage": "action",
        "request_id": "req_1",
        "root_session_id": "session_1",
        "turn_id": "turn_1",
        "started_at": "2027-01-15T16:00:00+00:00",
        "files": [
            {
                "path": "input/request.json",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "content_type": "application/json",
            }
        ],
    }
    manifest_path = call_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest) + "\n")
    manifest_payload = manifest_path.read_bytes()
    (call_dir / "ready.json").write_text(
        json.dumps(
            {
                "schema_version": "omni-model-io-ready.v1",
                "artifact_id": invocation,
                "manifest_path": "manifest.json",
                "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
                "object_count": 2,
                "total_bytes": len(payload) + len(manifest_payload),
            }
        )
    )
    return call_dir


def test_uploader_sends_manifest_last_and_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    call_dir = _write_bundle(tmp_path)
    client = FakeCOSClient()
    events = []
    monkeypatch.setattr(
        "sglang_omni.serve.model_io.uploader.emit_service_event",
        lambda *args, **kwargs: events.append((args, kwargs)),
    )
    manifest_path = call_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["agent_session_id"] = "agent_session_1"
    manifest["action_batch_id"] = "action_batch_1"
    manifest["channel"] = "body"
    manifest_path.write_text(json.dumps(manifest) + "\n")
    ready_path = call_dir / "ready.json"
    ready = json.loads(ready_path.read_text())
    ready["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ready["total_bytes"] = (
        (call_dir / "input/request.json").stat().st_size
        + manifest_path.stat().st_size
    )
    ready_path.write_text(json.dumps(ready))

    first = upload_pending(
        tmp_path,
        client=client,
        bucket="bucket-1",
        now=100,
        local_retention_seconds=1000,
    )

    assert first == {"uploaded": 1, "failed": 0, "skipped": 0, "pruned": 0}
    keys = [str(item["Key"]) for item in client.uploads]
    expected_root = (
        "omni/session_1/2027-01-16/"
        "action__turn_1__req_1__inv_1"
    )
    assert keys == [f"{expected_root}.input.json", f"{expected_root}.manifest.json"]
    assert all(item["ServerSideEncryption"] == "AES256" for item in client.uploads)
    assert json.loads((call_dir / ".cos-uploaded.json").read_text())[
        "manifest_key"
    ] == f"{expected_root}.manifest.json"

    second = upload_pending(
        tmp_path,
        client=client,
        bucket="bucket-1",
        now=101,
        local_retention_seconds=1000,
    )
    assert second["skipped"] == 1
    assert len(client.uploads) == 2
    committed = next(
        event for event in events
        if event[0][1] == "artifact.upload.completed"
    )
    assert committed[1]["agent_session_id"] == "agent_session_1"
    assert committed[1]["action_batch_id"] == "action_batch_1"
    assert committed[1]["channel"] == "body"


def test_uploader_retries_checksum_failure_without_remote_commit(
    tmp_path: Path,
) -> None:
    call_dir = _write_bundle(tmp_path)
    (call_dir / "input/request.json").write_text("corrupted")
    client = FakeCOSClient()

    counters = upload_pending(
        tmp_path,
        client=client,
        bucket="bucket-1",
        now=100,
    )

    assert counters["failed"] == 1
    assert client.uploads == []
    assert not (call_dir / ".cos-uploaded.json").exists()
    retry = json.loads((call_dir / ".cos-retry.json").read_text())
    assert retry["attempts"] == 1
    assert retry["next_attempt_at"] > 100


def test_capacity_prunes_oldest_confirmed_copy_only(tmp_path: Path) -> None:
    class OfflineCOS(FakeCOSClient):
        def upload_file(self, **kwargs: object) -> None:
            raise OSError("COS unavailable")

    old = _write_bundle(tmp_path, "inv_z", padding=8192)
    new = _write_bundle(tmp_path, "inv_a", padding=8192)
    os.utime(old / "ready.json", (1, 1))
    os.utime(new / "ready.json", (2, 2))
    (old / ".cos-retry.json").write_text('{"next_attempt_at": 20}')
    cloud = FakeCOSClient()
    assert upload_pending(tmp_path, client=cloud, bucket="bucket-1", now=10)["uploaded"] == 1
    assert (new / ".cos-uploaded.json").is_file()
    assert upload_pending(tmp_path, client=cloud, bucket="bucket-1", now=20)["uploaded"] == 1
    assert (old / ".cos-uploaded.json").is_file()
    pending = _write_bundle(tmp_path, "inv_pending")
    writing = pending.with_name("invocation=inv_writing")
    writing.mkdir()
    (writing / "partial.wav").write_bytes(bytes(512))
    used = tree_bytes(tmp_path)
    cap = used * 100 // 90

    counters = upload_pending(
        tmp_path, client=OfflineCOS(), bucket="bucket-1", now=21, local_max_bytes=cap,
    )

    assert counters == {"uploaded": 0, "failed": 1, "skipped": 1, "pruned": 1}
    assert len(cloud.uploads) == 4
    assert not old.exists()
    assert new.is_dir()
    assert pending.is_dir() and not (pending / ".cos-uploaded.json").exists()
    assert (writing / "partial.wav").stat().st_size == 512
    assert tree_bytes(tmp_path) <= cap * 70 // 100


def test_capacity_keeps_recent_copy_below_high_watermark(tmp_path: Path) -> None:
    call_dir = _write_bundle(tmp_path, padding=8192)
    client = FakeCOSClient()
    upload_pending(tmp_path, client=client, bucket="bucket-1", now=10, local_max_bytes=0)
    cap = tree_bytes(tmp_path) * 100 // 80
    counters = upload_pending(
        tmp_path, client=client, bucket="bucket-1", now=11, local_max_bytes=cap,
    )
    assert counters["skipped"] == 1 and counters["pruned"] == 0
    assert (call_dir / ".cos-uploaded.json").is_file()


def test_full_spool_reclaims_bundle_uploaded_in_same_pass(tmp_path: Path) -> None:
    call_dir = _write_bundle(tmp_path, padding=8192)
    cap = tree_bytes(tmp_path)
    client = FakeCOSClient()
    counters = upload_pending(tmp_path, client=client, bucket="bucket-1", now=10, local_max_bytes=cap)
    assert counters["uploaded"] == counters["pruned"] == 1
    assert client.uploads[-1]["Key"].endswith(".manifest.json")
    assert not call_dir.exists()


def test_invalid_receipt_is_preserved_under_pressure(tmp_path: Path) -> None:
    call_dir = _write_bundle(tmp_path)
    marker = call_dir / ".cos-uploaded.json"
    marker.write_text('{"uploaded_at": 10}')
    other = _write_bundle(tmp_path, "inv_other")
    client = FakeCOSClient()
    counters = upload_pending(tmp_path, client=client, bucket="bucket-1", now=11, local_max_bytes=1)
    assert counters["failed"] == counters["pruned"] == 1
    assert marker.is_file() and (call_dir / "input/request.json").is_file()
    assert not other.exists()
    assert len(client.uploads) == 2


def test_expiry_and_capacity_are_independent(tmp_path: Path) -> None:
    call_dir = _write_bundle(tmp_path)
    client = FakeCOSClient()
    upload_pending(tmp_path, client=client, bucket="bucket-1", now=10)
    within_retention = upload_pending(
        tmp_path, client=client, bucket="bucket-1", now=19, local_max_bytes=0,
        local_retention_seconds=10,
    )
    assert within_retention["pruned"] == 0 and call_dir.is_dir()
    expired = upload_pending(
        tmp_path, client=client, bucket="bucket-1", now=20, local_max_bytes=0,
        local_retention_seconds=10,
    )
    assert expired["pruned"] == 1 and not call_dir.exists()


def test_interrupted_local_prune_resumes_without_reupload(tmp_path: Path, monkeypatch) -> None:
    call_dir = _write_bundle(tmp_path)
    client = FakeCOSClient()
    uploader.upload_pending(tmp_path, client=client, bucket="bucket-1", now=10)
    rmtree = uploader.shutil.rmtree

    def interrupt_removal(path: Path) -> None:
        (path / ".cos-uploaded.json").unlink()
        raise OSError("simulated interruption after partial deletion")

    with monkeypatch.context() as patch:
        patch.setattr(uploader.shutil, "rmtree", interrupt_removal)
        partial = uploader.upload_pending(tmp_path, client=client, bucket="bucket-1", now=11, local_max_bytes=1)
    assert partial["pruned"] == 0 and not call_dir.exists()
    tombstone, = call_dir.parent.glob(".cos-pruned-invocation=*")
    assert (tombstone / "input/request.json").exists()
    assert uploader.shutil.rmtree is rmtree
    finished = uploader.upload_pending(tmp_path, client=client, bucket="bucket-1", now=12, local_max_bytes=1)
    assert finished["pruned"] == 1 and not tombstone.exists()
    assert len(client.uploads) == 2
