"""Exercise real ASGI lifecycles and the real window worker without a GPU."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import httpx
import msgpack
import pytest
import torch

from sglang_omni.client.client import Client
from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.proto import AdminResult, CompleteMessage, RequestState, SubmitMessage
from sglang_omni.proto.admin import ACTION_ABORT_SETTLEMENT
from sglang_omni.scheduling.messages import OutgoingMessage
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.serve.runtime_monitor import DecisionWorkload, WorkloadSnapshot
from sglang_omni.serve.task_brain.service import (
    TaskBrainServiceConfig,
    create_task_brain_app,
)
from sglang_omni.serve.task_classification.client_model import (
    SglangClientTaskClassificationModel,
)
from sglang_omni.serve.task_classification.pipeline import TaskClassificationPipeline
from sglang_omni.serve.task_classification.service import (
    create_decision_services_app,
    create_task_classification_app,
)
from sglang_omni.serve.timeline_detection import client_model as timeline_module
from sglang_omni.serve.timeline_detection import service as timeline_service
from sglang_omni.serve.timeline_detection.client_model import (
    SglangClientTimelineDetectionModel,
)
from sglang_omni.serve.timeline_detection.contracts import TimelineDiscontinuity
from sglang_omni.serve.timeline_detection.direct_e50 import DirectE50Profile
from sglang_omni.serve.timeline_detection.service import create_timeline_detection_app
from tests.unit_test.fixtures.pipeline_fakes import FakeRelay, make_stage_payload
from tests.unit_test.pipeline.helpers import make_stage
from tests.unit_test.serve.task_classification.test_service import _body
from tests.unit_test.serve.task_classification.test_task_brain_service import _payload
from tests.unit_test.serve.timeline_detection.test_client_model import (
    feed_first_window,
    frame,
    start,
)
from tests.unit_test.serve.timeline_detection.test_service import _Model, _session_start

AUTH = {"Authorization": "Bearer test-health-token"}


async def settled(awaitable):
    return await asyncio.wait_for(awaitable, timeout=3)


class Socket:
    """In-process ASGI transport; all synchronization uses protocol events."""

    def __init__(self, app, path, *, authorized=True):
        self.incoming = asyncio.Queue()
        self.outgoing = asyncio.Queue()
        self.task = asyncio.create_task(
            app(
                {
                    "type": "websocket",
                    "asgi": {"version": "3.0"},
                    "scheme": "ws",
                    "path": path,
                    "raw_path": path.encode(),
                    "query_string": b"",
                    "root_path": "",
                    "http_version": "1.1",
                    "headers": (
                        [(b"authorization", b"Bearer test-health-token")]
                        if authorized
                        else []
                    ),
                    "client": ("test", 1),
                    "server": ("test", 80),
                    "subprotocols": [],
                },
                self.incoming.get,
                self.outgoing.put,
            )
        )
        self.incoming.put_nowait({"type": "websocket.connect"})

    async def accepted(self):
        assert (await settled(self.outgoing.get()))["type"] == "websocket.accept"

    def send(self, value):
        self.incoming.put_nowait(
            {"type": "websocket.receive", "text": json.dumps(value)}
        )

    async def receive(self):
        return json.loads((await settled(self.outgoing.get()))["text"])

    def disconnect(self):
        self.incoming.put_nowait({"type": "websocket.disconnect", "code": 1000})


def http(app):
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers=AUTH,
    )


async def monitor(client, active, pending, kind, *, state=None):
    before = time.time_ns() // 1_000_000
    response = await client.get("/health")
    assert response.status_code == 200
    value = response.json()["monitor"]
    assert set(value) == {
        "schema",
        "observed_at",
        "active",
        "pending",
        "state",
        "workload_kind",
        "sessions_complete",
    }  # No prompt, media, token, session identity or per-request detail.
    assert value["schema"] == "framex.runtime.v1"
    assert before <= value["observed_at"] <= time.time_ns() // 1_000_000
    assert value["active"] == active and type(value["active"]) is int
    assert value["pending"] == pending and type(value["pending"]) is int
    assert value["workload_kind"] == kind
    assert value["state"] == (state or ("busy" if active or pending else "idle"))
    assert value["sessions_complete"] is False
    return value


class BlockingRouter:
    model_id = "turn-router"
    model_version = "prompt-v1"

    def __init__(self):
        self.calls = asyncio.Queue()
        self.cancel_started = asyncio.Event()
        self.cancel_release = asyncio.Event()
        self.cancel_release.set()

    async def classify(self, request):
        result = asyncio.get_running_loop().create_future()
        self.calls.put_nowait(result)
        try:
            return await result
        except asyncio.CancelledError:
            self.cancel_started.set()
            await self.cancel_release.wait()
            raise


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "invalid_output", "error", "cancel"])
async def test_router_http_lifetime_and_response_contract(outcome):
    model = BlockingRouter()
    app = create_task_classification_app(
        TaskClassificationPipeline(model), token="test-health-token"
    )
    async with http(app) as client:
        task = asyncio.create_task(
            client.post("/v1/task-classification", content=_body("hello"))
        )
        result = await settled(model.calls.get())
        await monitor(client, 1, 0, "classification_request")
        # Repeated health reads do not finish, renew or otherwise change work.
        await monitor(client, 1, 0, "classification_request")
        assert not task.done() and model.calls.empty()
        if outcome == "cancel":
            model.cancel_release.clear()
            task.cancel()
            await settled(model.cancel_started.wait())
            await monitor(client, 1, 0, "classification_request")
            model.cancel_release.set()
            with pytest.raises(asyncio.CancelledError):
                await settled(task)
        elif outcome == "error":
            result.set_exception(RuntimeError("backend failed"))
            with pytest.raises(RuntimeError, match="backend failed"):
                await settled(task)
        else:
            result.set_result("0" if outcome == "success" else "invalid")
            response = await settled(task)
            assert response.status_code == (200 if outcome == "success" else 502)
            if outcome == "success":
                assert response.json()["route_code"] == 0
                assert response.json()["route"] == "BRAIN1"
                assert "monitor" not in response.json()
        await monitor(client, 0, 0, "classification_request")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome", ["success", "invalid_output", "error", "disconnect", "cancel"]
)
async def test_router_websocket_idle_committed_and_cleanup(outcome):
    model = BlockingRouter()
    app = create_task_classification_app(
        TaskClassificationPipeline(model), token="test-health-token"
    )
    socket = Socket(app, "/v1/task-classification/realtime")
    await socket.accepted()
    async with http(app) as client:
        await monitor(client, 0, 0, "classification_request")
        socket.send(
            {
                "type": "request.start",
                "contract_version": 2,
                "request_id": "r",
                "payload": msgpack.unpackb(_body("hello"), raw=False),
            }
        )
        assert (await socket.receive())["type"] == "request.ready"
        await monitor(client, 0, 0, "classification_request")
        socket.send({"type": "request.commit", "request_id": "r"})
        result = await settled(model.calls.get())
        await monitor(client, 1, 0, "classification_request")
        if outcome in {"disconnect", "cancel"}:
            model.cancel_release.clear()
            if outcome == "disconnect":
                socket.disconnect()
            else:
                socket.task.cancel()
            await settled(model.cancel_started.wait())
            await monitor(client, 1, 0, "classification_request")
            model.cancel_release.set()
            if outcome == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await settled(socket.task)
            else:
                await settled(socket.task)
        elif outcome == "error":
            result.set_exception(RuntimeError("backend failed"))
            with pytest.raises(RuntimeError, match="backend failed"):
                await settled(socket.task)
        else:
            result.set_result("0" if outcome == "success" else "invalid")
            response = await socket.receive()
            assert response["type"] == (
                "response.completed" if outcome == "success" else "error"
            )
            await settled(socket.task)
        await monitor(client, 0, 0, "classification_request")


@pytest.mark.asyncio
async def test_router_counts_concurrent_calls_and_isolates_apps():
    model = BlockingRouter()
    app = create_task_classification_app(
        TaskClassificationPipeline(model), token="test-health-token"
    )
    other = create_task_classification_app(
        TaskClassificationPipeline(BlockingRouter()), token="test-health-token"
    )
    async with http(app) as client, http(other) as other_client:
        tasks = [
            asyncio.create_task(
                client.post("/v1/task-classification", content=_body("hello"))
            )
            for _ in range(2)
        ]
        results = [await settled(model.calls.get()) for _ in tasks]
        await monitor(client, 2, 0, "classification_request")
        await monitor(other_client, 0, 0, "classification_request")
        results[0].set_result("0")
        await settled(tasks[0])
        await monitor(client, 1, 0, "classification_request")
        results[1].set_result("1")
        await settled(tasks[1])
        await monitor(client, 0, 0, "classification_request")


class SnapshotModel(_Model):
    def __init__(self, snapshot=WorkloadSnapshot(0, 0)):
        super().__init__()
        self.snapshot = snapshot
        self.close_started = asyncio.Event()
        self.close_release = asyncio.Event()
        self.close_release.set()
        self.close_calls = 0

    def workload_snapshot(self):
        return self.snapshot

    async def close(self):
        self.close_calls += 1
        self.close_started.set()
        await self.close_release.wait()
        await super().close()


class FailingCloseModel(SnapshotModel):
    async def close(self):
        await super().close()
        raise RuntimeError("close failed")


async def timeline_socket(app, session_id="session-1"):
    socket = Socket(app, "/v1/timeline")
    await socket.accepted()
    socket.send({**_session_start(), "session_id": session_id})
    assert (await socket.receive())["type"] == "session.ready"
    return socket


@pytest.mark.asyncio
async def test_timeline_idle_sessions_aggregate_and_remain_until_close():
    first, second = SnapshotModel(), SnapshotModel()
    available = iter([first, second])
    app = create_timeline_detection_app(
        lambda _: next(available), token="test-health-token"
    )
    async with http(app) as client:
        one = await timeline_socket(app)
        two = await timeline_socket(app, "session-2")
        await monitor(client, 0, 0, "window_task")
        first.snapshot = WorkloadSnapshot(1, 1)
        second.snapshot = WorkloadSnapshot(1, 0)
        await monitor(client, 2, 1, "window_task")
        first.close_release.clear()
        one.disconnect()
        await settled(first.close_started.wait())
        await monitor(client, 2, 1, "window_task")
        first.close_release.set()
        await settled(one.task)
        await monitor(client, 1, 0, "window_task")
        two.send({"type": "session.close"})
        assert (await two.receive())["type"] == "session.closed"
        two.disconnect()
        await settled(two.task)
        await monitor(client, 0, 0, "window_task")
        assert first.close_calls == second.close_calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("unsupported", ["missing", "raises", "invalid"])
async def test_timeline_incomplete_snapshot_is_unknown(unsupported):
    model = _Model() if unsupported == "missing" else SnapshotModel()
    if unsupported == "invalid":
        model.snapshot = {"active": 0, "pending": 0}
    if unsupported == "raises":

        def read():
            raise RuntimeError("snapshot unavailable")

        model.workload_snapshot = read
    available = iter([SnapshotModel(WorkloadSnapshot(1, 1)), model])
    app = create_timeline_detection_app(
        lambda _: next(available), token="test-health-token"
    )
    async with http(app) as client:
        one, two = await timeline_socket(app), await timeline_socket(app, "session-2")
        assert (await client.get("/health")).json()["monitor"] is None
        two.disconnect()
        await settled(two.task)
        await monitor(client, 1, 1, "window_task")
        one.disconnect()
        await settled(one.task)
        await monitor(client, 0, 0, "window_task")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["constructor", "start", "cancel", "cleanup_failure"])
async def test_timeline_tracks_partial_start_and_cancelled_cleanup(stage):
    class StartingModel(SnapshotModel):
        async def start(self, request):
            if stage == "start":
                raise RuntimeError("start failed")

        async def close(self):
            await super().close()
            if stage == "cleanup_failure":
                raise RuntimeError("close failed")

    model = StartingModel(WorkloadSnapshot(1, 0))
    if stage == "constructor":
        model.model_id = "wrong-model"
    model.close_release.clear()
    app = create_timeline_detection_app(lambda _: model, token="test-health-token")
    socket = Socket(app, "/v1/timeline")
    await socket.accepted()
    socket.send(_session_start())
    if stage in {"cancel", "cleanup_failure"}:
        assert (await socket.receive())["type"] == "session.ready"
        if stage == "cancel":
            socket.task.cancel()
        else:
            socket.disconnect()
    await settled(model.close_started.wait())
    async with http(app) as client:
        await monitor(client, 1, 0, "window_task")
        model.close_release.set()
        if stage == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await settled(socket.task)
        elif stage == "cleanup_failure":
            with pytest.raises(RuntimeError, match="close failed"):
                await settled(socket.task)
        else:
            await settled(socket.task)
        if stage == "cleanup_failure":
            assert (await client.get("/health")).json()["monitor"] is None
        else:
            await monitor(client, 0, 0, "window_task")
        assert model.close_calls == 1


@pytest.mark.asyncio
async def test_timeline_cleanup_failure_monitor_recovers_and_resets(monkeypatch):
    now = 1_000.0
    monkeypatch.setattr(timeline_service, "monotonic", lambda: now)
    closing = SnapshotModel(WorkloadSnapshot(1, 0))
    later = SnapshotModel(WorkloadSnapshot(1, 0))
    closing.close_release.clear()
    later.close_release.clear()
    models = iter([FailingCloseModel(), closing, later, FailingCloseModel()])
    app = create_timeline_detection_app(
        lambda _: next(models),
        token="test-health-token",
        cleanup_failure_ttl_seconds=10,
    )

    async def fail_cleanup():
        socket = await timeline_socket(app)
        socket.disconnect()
        with pytest.raises(RuntimeError, match="close failed"):
            await settled(socket.task)

    async with http(app) as client:
        await fail_cleanup()
        assert (await client.get("/health")).json()["monitor"] is None
        socket = await timeline_socket(app)
        socket.disconnect()
        await settled(closing.close_started.wait())
        now += 11
        assert (await client.get("/health")).json()["monitor"] is None
        closing.close_release.set()
        await settled(socket.task)
        await monitor(client, 0, 0, "window_task")

        socket = await timeline_socket(app)
        socket.disconnect()
        await settled(later.close_started.wait())
        await monitor(client, 1, 0, "window_task")
        later.close_release.set()
        await settled(socket.task)
        await monitor(client, 0, 0, "window_task")

        await fail_cleanup()
        assert (await client.get("/health")).json()["monitor"] is None
        now += 9
        assert (await client.get("/health")).json()["monitor"] is None
        now += 2
        await monitor(client, 0, 0, "window_task")


@pytest.mark.asyncio
async def test_timeline_graceful_close_reports_cleanup_failure_once(monkeypatch):
    events = []

    def record_event(_service, event, **fields):
        events.append((event, fields))

    monkeypatch.setattr(timeline_service, "emit_service_event", record_event)
    model = FailingCloseModel()
    app = create_timeline_detection_app(lambda _: model, token="test-health-token")
    socket = await timeline_socket(app)
    socket.send({"type": "session.close"})
    assert await settled(socket.outgoing.get()) == {
        "type": "websocket.close",
        "code": 1011,
        "reason": "",
    }
    await settled(socket.task)
    failures = [fields for event, fields in events if event == "ws.request.failed"]
    assert len(failures) == 1
    assert failures[0]["phase"] == "session_close"
    assert failures[0]["reason_code"] == "internal_error"
    assert failures[0]["error_type"] == "RuntimeError"
    assert [fields["reason"] for event, fields in events if event == "ws.closed"] == [
        "internal_error"
    ]
    assert model.close_calls == 1
    async with http(app) as client:
        assert (await client.get("/health")).json()["monitor"] is None


class BlockingCompletion(BlockingRouter):
    async def completion(self, request, **kwargs):
        return SimpleNamespace(text=await self.classify(request))

    async def abort_and_wait(self, request_id):
        # The fake completion finishes cancellation before its caller returns.
        assert self.cancel_release.is_set()


@pytest.mark.asyncio
async def test_decision_services_health_aggregates_classifier_and_brain_admission():
    backend = BlockingCompletion()
    workload = DecisionWorkload()
    brain_config = TaskBrainServiceConfig(
        token="brain-secret",
        model_id="turn-router",
        model_version="brain-v1",
        max_concurrency=1,
    )
    brain_auth = {"Authorization": f"Bearer {brain_config.token}"}
    app = create_decision_services_app(
        classifier_app=create_task_classification_app(
            TaskClassificationPipeline(
                SglangClientTaskClassificationModel(
                    backend, model_id="turn-router", model_version="prompt-v1"
                )
            ),
            token="test-health-token",
            decision_workload=workload,
        ),
        brain_app=create_task_brain_app(
            backend, config=brain_config, decision_workload=workload
        ),
    )

    async with http(app) as client:
        async def assert_counts(classifying, brain_active, brain_waiting):
            classifier = await client.get("/classifier/health")
            brain = await client.get("/brain/health", headers=brain_auth)
            assert classifier.status_code == brain.status_code == 200
            body = brain.json()
            brain_monitor = body.pop("monitor")
            classifier_monitor = classifier.json()["monitor"]
            assert type(classifier_monitor.pop("observed_at")) is int
            assert type(brain_monitor.pop("observed_at")) is int
            active = classifying + brain_active
            assert classifier_monitor == brain_monitor == {
                "schema": "framex.runtime.v1",
                "workload_kind": "decision_request",
                "sessions_complete": False,
                "active": active,
                "pending": brain_waiting,
                "state": "busy" if active or brain_waiting else "idle",
                "active_classification": classifying,
                "active_brain": brain_active,
                "pending_brain": brain_waiting,
            }
            assert body == {
                "ok": True,
                "contract": "task-decision-v1",
                "model_id": "turn-router",
                "model_version": "brain-v1",
                "admission": {"active": brain_active, "waiting": brain_waiting},
            }

        async def complete():
            return await client.post(
                "/brain/v1/chat/completions", headers=brain_auth, json=_payload()
            )

        async def wait_until_queued():
            while True:
                brain = await client.get("/brain/health", headers=brain_auth)
                if brain.json()["admission"]["waiting"] == 1:
                    return
                await asyncio.sleep(0)

        await assert_counts(0, 0, 0)
        first = asyncio.create_task(complete())
        first_result = await settled(backend.calls.get())
        await assert_counts(0, 1, 0)

        second = asyncio.create_task(complete())
        await settled(wait_until_queued())
        await assert_counts(0, 1, 1)

        classify = asyncio.create_task(
            client.post("/classifier/v1/task-classification", content=_body("hello"))
        )
        classify_result = await settled(backend.calls.get())
        await assert_counts(1, 1, 1)
        classify_result.set_result("0")
        assert (await settled(classify)).status_code == 200

        first_result.set_result("{}")
        assert (await settled(first)).status_code == 200
        second_result = await settled(backend.calls.get())
        await assert_counts(0, 1, 0)
        second_result.set_result("{}")
        assert (await settled(second)).status_code == 200
        await assert_counts(0, 0, 0)


def window_model(client, monkeypatch):
    monkeypatch.setattr(
        timeline_module, "encode_hc_video_mp4", lambda *args, **kwargs: b"fake-video"
    )
    return SglangClientTimelineDetectionModel(
        client,
        start(),
        model_version="test",
        inference_interval_ms=1_000,
        direct_profile=DirectE50Profile("test-system", "test-user", "test-prompt"),
    )


@pytest.mark.asyncio
async def test_window_pending_replacement_real_append_and_generation(monkeypatch):
    client = BlockingCompletion()
    model = window_model(client, monkeypatch)
    await model.start(start())
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)
    await feed_first_window(model)
    assert model.workload_snapshot() == WorkloadSnapshot(0, 1)
    first = await settled(client.calls.get())
    assert model.workload_snapshot() == WorkloadSnapshot(1, 0)
    # Several new assembled windows supersede each other, never accumulating.
    for sequence, at in enumerate(range(3_500, 8_001, 500), start=9):
        await model.append(frame(at, sequence))
        assert model.workload_snapshot().pending <= 1
    assert model.workload_snapshot() == WorkloadSnapshot(1, 1)
    first.set_result("N")
    second = await settled(client.calls.get())
    assert (await settled(model.next_observations())).evidence_end_ms == 3_000
    second.set_result("N")
    latest = await settled(model.next_observations())
    assert latest.evidence_end_ms == 7_000
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)

    for sequence, at in enumerate(range(8_500, 10_001, 500), start=20):
        await model.append(frame(at, sequence))
    old = await settled(client.calls.get())
    await model.append(frame(10_500, 24))
    assert model.workload_snapshot() == WorkloadSnapshot(1, 1)
    await model.discontinuity(
        TimelineDiscontinuity(
            session_id="session-1",
            identity_epoch=2,
            old_stream_epoch=0,
            new_stream_epoch=1,
            reason="test",
        )
    )
    assert model.workload_snapshot() == WorkloadSnapshot(1, 0)
    for sequence, at in enumerate(range(0, 4_001, 500), start=1):
        await model.append(replace(frame(at, sequence), stream_epoch=1))
    assert model.workload_snapshot() == WorkloadSnapshot(1, 1)
    old.set_result("N")
    new = await settled(client.calls.get())
    new.set_result("N")
    result = await settled(model.next_observations())
    assert result.stream_epoch == 1
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)
    await model.close()
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["failure", "cancel", "close"])
async def test_window_failure_cancellation_and_close(monkeypatch, outcome):
    client = BlockingCompletion()
    model = window_model(client, monkeypatch)
    await model.start(start())
    waiter = asyncio.create_task(model.next_observations())
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)
    await feed_first_window(model)
    result = await settled(client.calls.get())
    if outcome == "failure":
        result.set_exception(RuntimeError("backend failed"))
        with pytest.raises(RuntimeError, match="timeline event inference failed"):
            await settled(waiter)
    else:
        client.cancel_release.clear()
        if outcome == "cancel":
            model._worker.cancel()
            closing = model._worker
        else:
            for sequence, at in enumerate(range(3_500, 5_001, 500), start=9):
                await model.append(frame(at, sequence))
            closing = asyncio.create_task(model.close())
        await settled(client.cancel_started.wait())
        assert model.workload_snapshot().active == 1
        client.cancel_release.set()
        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await settled(closing)
        else:
            await settled(closing)
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
    await model.close()
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)


@pytest.fixture
def event_coordinator(monkeypatch):
    coordinator = Coordinator(
        "inproc://event-complete", "inproc://event-abort",
        entry_stage="encode", terminal_stages=["decode"],
    )
    for stage in ("encode", "decode"):
        coordinator.register_stage(stage, f"inproc://event-{stage}")
    submitted = asyncio.Queue()
    admin = asyncio.Queue()
    aborts = []

    async def submit(_stage, _endpoint, message):
        submitted.put_nowait(message.request_id)

    async def send_admin(stage, _endpoint, message):
        admin.put_nowait((stage, message.operation))

    async def broadcast_abort(message):
        aborts.append(message.request_id)

    monkeypatch.setattr(coordinator, "_running", True)
    monkeypatch.setattr(coordinator.control_plane, "submit_to_stage", submit)
    monkeypatch.setattr(coordinator.control_plane, "send_admin", send_admin)
    monkeypatch.setattr(coordinator.control_plane, "broadcast_abort", broadcast_abort)
    monkeypatch.setattr(timeline_module, "encode_hc_video_mp4", lambda *a, **k: b"video")
    profile = DirectE50Profile(
        "test-system", "test-user", "test-prompt", protocol="direct-1115-v1"
    )
    monkeypatch.setattr(
        DirectE50Profile, "from_environment", classmethod(lambda *a, **k: profile)
    )
    return coordinator, submitted, admin, aborts


async def event_cancellation_receipts(admin, request_id):
    receipts = []
    for _ in range(2):
        stage, operation = await settled(admin.get())
        assert operation.action == ACTION_ABORT_SETTLEMENT
        assert operation.payload == {"request_id": request_id}
        receipts.append(
            AdminResult(
                op_id=operation.op_id, stage=stage, action=operation.action,
                success=True, data={"request_cleanup_confirmed": True},
            )
        )
    assert {receipt.stage for receipt in receipts} == {"encode", "decode"}
    return receipts


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["confirmed", "unconfirmed", "timeout"])
async def test_event_disconnect_waits_for_stage_cleanup(monkeypatch, event_coordinator, outcome):
    coordinator, submitted, admin, aborts = event_coordinator
    clock = [0.0]
    monkeypatch.setattr(timeline_service, "monotonic", lambda: clock[0])
    monkeypatch.setattr(timeline_service, "CANCELLATION_RETRY_SECONDS", 0.01)
    models = []

    def factory(request):
        client = Client(coordinator)
        # Isolate window inference. Prefix cancellation is covered separately.
        monkeypatch.setattr(client, "prefill_completion_prefix", None)
        model = SglangClientTimelineDetectionModel(client, request, model_version="test")
        models.append(model)
        return model

    app = create_timeline_detection_app(
        factory, token="test-health-token", cleanup_failure_ttl_seconds=1,
    )
    async with app.router.lifespan_context(app), http(app) as health:
        socket = await timeline_socket(app)
        await feed_first_window(models[0])
        request_id = await settled(submitted.get())
        socket.disconnect()

        first, last = await event_cancellation_receipts(admin, request_id)
        coordinator._handle_admin_result(first)
        await monitor(health, 1, 0, "window_task")
        assert coordinator.get_request_info(request_id).state == RequestState.RUNNING
        assert not socket.task.done()

        if outcome == "confirmed":
            other_socket = await timeline_socket(app)
            await feed_first_window(models[1])
            other_id = await settled(submitted.get())
            assert other_id != request_id
            await monitor(health, 2, 0, "window_task")
        elif outcome == "unconfirmed":
            last.data["request_cleanup_confirmed"] = False

        if outcome != "timeout":
            coordinator._handle_admin_result(last)
        await settled(socket.task)
        assert coordinator.get_request_info(request_id) is None
        if outcome == "confirmed":
            assert not aborts
            assert coordinator.get_request_info(other_id).state == RequestState.RUNNING
            await monitor(health, 1, 0, "window_task")
            other_socket.disconnect()
            for receipt in await event_cancellation_receipts(admin, other_id):
                coordinator._handle_admin_result(receipt)
            await settled(other_socket.task)
            await monitor(health, 0, 0, "window_task")
        else:
            assert aborts == [request_id]
            for now in (0.0, 2.0):
                clock[0] = now
                value = (await health.get("/health")).json()
                assert value["ok"] is True
                assert value["monitor"] is None
            if outcome == "timeout":
                coordinator._handle_admin_result(last)
            retry_receipts = await event_cancellation_receipts(admin, request_id)
            assert retry_receipts[0].op_id != first.op_id
            assert (await health.get("/health")).json()["monitor"] is None
            for receipt in retry_receipts:
                coordinator._handle_admin_result(receipt)

            async def recovered():
                while (await health.get("/health")).json()["monitor"] is None:
                    await asyncio.sleep(0)

            await settled(recovered())
            await monitor(health, 0, 0, "window_task")


@pytest.mark.asyncio
async def test_event_backend_error_waits_for_parallel_stage_cleanup(monkeypatch, event_coordinator):
    coordinator, submitted, admin, aborts = event_coordinator
    compute_started = asyncio.Event()
    release_compute = threading.Event()
    loop = asyncio.get_running_loop()
    models = []

    def encode(payload):
        loop.call_soon_threadsafe(compute_started.set)
        if not release_compute.wait(timeout=5):
            raise TimeoutError("test did not release encoder")
        return payload

    encode_stage = make_stage(name="encode", scheduler=SimpleScheduler(encode))
    original_broadcast = coordinator.control_plane.broadcast_abort
    original_send_admin = coordinator.control_plane.send_admin

    async def broadcast(message):
        encode_stage._on_abort(message.request_id)
        await original_broadcast(message)

    async def send_admin(stage, endpoint, message):
        if stage == "encode":
            await encode_stage._handle_message(message)
        await original_send_admin(stage, endpoint, message)

    async def admin_result(message):
        coordinator._handle_admin_result(message.result)

    def factory(request):
        client = Client(coordinator)
        monkeypatch.setattr(client, "prefill_completion_prefix", None)
        model = SglangClientTimelineDetectionModel(client, request, model_version="test")
        models.append(model)
        return model

    monkeypatch.setattr(coordinator.control_plane, "broadcast_abort", broadcast)
    monkeypatch.setattr(coordinator.control_plane, "send_admin", send_admin)
    monkeypatch.setattr(
        encode_stage.control_plane, "send_admin_result", admin_result, raising=False
    )
    app = create_timeline_detection_app(factory, token="test-health-token")
    await encode_stage.start()
    try:
        async with app.router.lifespan_context(app), http(app) as health:
            socket = await timeline_socket(app)
            await feed_first_window(models[0])
            request_id = await settled(submitted.get())
            await encode_stage._on_submit(
                SubmitMessage(request_id, make_stage_payload(request_id=request_id))
            )
            await settled(compute_started.wait())
            await coordinator._handle_completion(
                CompleteMessage(
                    request_id, "decode", False, error="parallel pipeline stage failed"
                )
            )
            receipts = await event_cancellation_receipts(admin, request_id)
            coordinator._handle_admin_result(
                next(receipt for receipt in receipts if receipt.stage == "decode")
            )
            assert coordinator.get_request_info(request_id) is None
            assert aborts == [request_id]
            await monitor(health, 1, 0, "window_task")
            assert socket.outgoing.empty()

            release_compute.set()
            assert (await socket.receive())["code"] == "model_failure"
            socket.disconnect()
            await settled(socket.task)
            await monitor(health, 0, 0, "window_task")
    finally:
        release_compute.set()
        await encode_stage.stop()


@pytest.mark.asyncio
async def test_event_disconnect_waits_for_real_stage_relay(monkeypatch, event_coordinator):
    coordinator, submitted, admin, aborts = event_coordinator
    reading = asyncio.Event()
    release_read = asyncio.Event()
    writing_finished = asyncio.Event()
    release_write = asyncio.Event()
    receipts = asyncio.Queue()

    class HeldRelay(FakeRelay):
        async def put_async(self, *args, **kwargs):
            op = await super().put_async(*args, **kwargs)
            wait_for_completion = op.wait_for_completion

            async def finish(timeout):
                writing_finished.set()
                await release_write.wait()
                await wait_for_completion(timeout)

            op.wait_for_completion = finish
            return op

        async def get_async(self, *args, **kwargs):
            reading.set()
            await release_read.wait()
            return await super().get_async(*args, **kwargs)

    relay = HeldRelay()
    endpoints = {"encode": "inproc://encode", "decode": "inproc://decode"}
    encode = make_stage(
        name="encode", relay=relay, endpoints=endpoints,
        get_next=lambda *_: "decode", scheduler=SimpleScheduler(lambda payload: payload),
    )
    decode = make_stage(
        name="decode", relay=relay, endpoints=endpoints,
        scheduler=SimpleScheduler(lambda payload: payload),
    )
    stages = {"encode": encode, "decode": decode}
    models = []

    def factory(request):
        client = Client(coordinator)
        monkeypatch.setattr(client, "prefill_completion_prefix", None)
        model = SglangClientTimelineDetectionModel(client, request, model_version="test")
        models.append(model)
        return model

    async def send_payload(_target, _endpoint, message):
        decode._schedule_receive_task(message)

    async def send_ack(_target, _endpoint, message):
        encode._comm.ack_transfer(message)

    async def send_admin(stage, _endpoint, message):
        await stages[stage]._handle_message(message)
        admin.put_nowait(stage)

    async def admin_result(message):
        receipts.put_nowait(message.result.stage)
        coordinator._handle_admin_result(message.result)

    monkeypatch.setattr(encode.control_plane, "send_to_stage", send_payload)
    monkeypatch.setattr(decode.control_plane, "send_to_stage", send_ack)
    monkeypatch.setattr(coordinator.control_plane, "send_admin", send_admin)
    for stage in stages.values():
        monkeypatch.setattr(stage.control_plane, "send_admin_result", admin_result, raising=False)

    app = create_timeline_detection_app(factory, token="test-health-token")
    encode._running = True
    outbox = asyncio.create_task(encode._drain_outbox_external())
    try:
        async with app.router.lifespan_context(app), http(app) as health:
            socket = await timeline_socket(app)
            await feed_first_window(models[0])
            request_id = await settled(submitted.get())
            encode._active_requests.add(request_id)
            payload = make_stage_payload(request_id=request_id, data={"data": torch.arange(4)})
            encode.scheduler.outbox.put(OutgoingMessage(request_id, "result", payload))
            await settled(reading.wait())
            socket.disconnect()
            assert {await settled(admin.get()), await settled(admin.get())} == {"encode", "decode"}
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(socket.task), timeout=0.05)
            await monitor(health, 1, 0, "window_task")
            release_read.set()
            await settled(writing_finished.wait())
            assert await settled(receipts.get()) == "decode"
            assert receipts.empty()
            await monitor(health, 1, 0, "window_task")
            release_write.set()
            await settled(socket.task)
            await monitor(health, 0, 0, "window_task")
            assert not decode._receive_tasks
            assert not encode._comm._pending
            assert decode.scheduler.inbox.empty()
            assert not aborts
    finally:
        release_read.set()
        release_write.set()
        outbox.cancel()
        await asyncio.gather(outbox, return_exceptions=True)
        encode._comm.close()
        decode._comm.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["cancel", "disconnect", "timeout"])
async def test_event_prefix_cleanup_keeps_monitor_busy(monkeypatch, event_coordinator, interruption):
    coordinator, submitted, admin, aborts = event_coordinator

    def factory(request):
        return SglangClientTimelineDetectionModel(
            Client(coordinator), request, model_version="test",
        )

    if interruption == "timeout":
        monkeypatch.setattr(timeline_module, "DIRECT_E50_PREFILL_TIMEOUT_SECONDS", 0.1)
    app = create_timeline_detection_app(factory, token="test-health-token")
    async with http(app) as health:
        socket = Socket(app, "/v1/timeline")
        await socket.accepted()
        socket.send(_session_start())
        request_id = await settled(submitted.get())
        await monitor(health, 0, 0, "window_task", state="loading")
        if interruption == "cancel":
            socket.task.cancel()
        elif interruption == "disconnect":
            # A pipelined header must not prevent the reader from seeing disconnect.
            socket.send({"type": "session.close"})
            socket.disconnect()
        receipts = await event_cancellation_receipts(admin, request_id)
        await monitor(health, 1, 0, "window_task")
        for receipt in receipts:
            coordinator._handle_admin_result(receipt)
        if interruption == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await settled(socket.task)
        else:
            if interruption == "timeout":
                assert (await socket.receive())["type"] == "session.ready"
                socket.disconnect()
            else:
                assert socket.outgoing.empty()
            await settled(socket.task)
        assert not aborts
        assert coordinator.get_request_info(request_id) is None
        await monitor(health, 0, 0, "window_task")


@pytest.mark.asyncio
async def test_timeline_keeps_pipelined_message_during_start():
    starting = asyncio.Event()
    release = asyncio.Event()

    class StartingModel(SnapshotModel):
        async def start(self, request):
            starting.set()
            await release.wait()
            await super().start(request)

    app = create_timeline_detection_app(lambda _: StartingModel(), token="test-health-token")
    socket = Socket(app, "/v1/timeline")
    await socket.accepted()
    socket.send(_session_start())
    await settled(starting.wait())
    socket.send({"type": "session.close"})
    release.set()
    assert (await socket.receive())["type"] == "session.ready"
    assert (await socket.receive())["type"] == "session.closed"
    socket.disconnect()
    await settled(socket.task)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_prefill_is_loading_not_window_work(monkeypatch, cancel):
    class Prefill(BlockingCompletion):
        async def prefill_completion_prefix(self, *args, **kwargs):
            return await self.classify(None)

    client = Prefill()
    model = window_model(client, monkeypatch)
    starting = asyncio.create_task(model.start(start()))
    result = await settled(client.calls.get())
    snapshot = model.workload_snapshot()
    assert snapshot == WorkloadSnapshot(0, 0, warming=True)
    assert snapshot.to_monitor("window_task")["state"] == "loading"
    if cancel:
        starting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await settled(starting)
    else:
        result.set_result(True)
        await settled(starting)
    await model.close()
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["timeline", "router"])
async def test_health_auth_and_unstarted_websockets(kind):
    model = BlockingRouter()
    app = (
        create_timeline_detection_app(
            lambda _: SnapshotModel(), token="test-health-token"
        )
        if kind == "timeline"
        else create_task_classification_app(
            TaskClassificationPipeline(model), token="test-health-token"
        )
    )
    path = "/v1/timeline" if kind == "timeline" else "/v1/task-classification/realtime"
    workload_kind = "window_task" if kind == "timeline" else "classification_request"
    async with http(app) as client:
        for authorization in ["", "Bearer wrong", "test-health-token"]:
            response = await client.get(
                "/health", headers={"Authorization": authorization}
            )
            assert response.status_code == 404
            assert response.json()["detail"] == "not found"
            assert set(response.json()) == {"detail", "error"}
            assert set(response.json()["error"]) == {"request_id"}
        rejected = Socket(app, path, authorized=False)
        assert (await settled(rejected.outgoing.get()))["code"] == 4404
        await settled(rejected.task)
        idle = Socket(app, path)
        await idle.accepted()
        await monitor(client, 0, 0, workload_kind)
        idle.disconnect()
        await settled(idle.task)
        if kind == "router":
            response = await client.post(
                "/v1/task-classification", content=msgpack.packb({})
            )
            assert response.status_code == 422 and model.calls.empty()
        await monitor(client, 0, 0, workload_kind)


@pytest.mark.asyncio
async def test_window_retry_and_output_backpressure(monkeypatch):
    client = BlockingCompletion()
    model = window_model(client, monkeypatch)
    await model.start(start())
    await feed_first_window(model)
    first = await settled(client.calls.get())
    first.set_result("invalid")
    retry = await settled(client.calls.get())
    assert model.workload_snapshot() == WorkloadSnapshot(1, 0)
    retry.set_result("N")
    # Worker places first output in its bounded result queue, then waits for work.
    await settled(model._windows.join())
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)
    for sequence, at in enumerate(range(3_500, 5_001, 500), start=9):
        await model.append(frame(at, sequence))
    second = await settled(client.calls.get())
    publishing = asyncio.Event()
    original_publish = model._publish_output

    async def publish(*args, **kwargs):
        publishing.set()
        return await original_publish(*args, **kwargs)

    monkeypatch.setattr(model, "_publish_output", publish)
    second.set_result("N")
    await settled(publishing.wait())
    assert model.workload_snapshot() == WorkloadSnapshot(1, 0)
    assert (await settled(model.next_observations())).evidence_end_ms == 3_000
    assert (await settled(model.next_observations())).evidence_end_ms == 4_000
    assert model.workload_snapshot() == WorkloadSnapshot(0, 0)
    await model.close()


@pytest.mark.asyncio
async def test_repeated_handler_cancellation_keeps_closing_model_visible():
    model = SnapshotModel(WorkloadSnapshot(1, 1))
    model.close_release.clear()
    app = create_timeline_detection_app(lambda _: model, token="test-health-token")
    socket = await timeline_socket(app)
    socket.task.cancel()
    await settled(model.close_started.wait())
    socket.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await settled(socket.task)
    async with http(app) as client:
        await monitor(client, 1, 1, "window_task")
        model.close_release.set()
        # A loop barrier after close's waiter is released lets cleanup finish.
        await asyncio.sleep(0)
        await monitor(client, 0, 0, "window_task")
        assert model.close_calls == 1


@pytest.mark.asyncio
async def test_router_debug_classification_uses_same_counter():
    backend = BlockingCompletion()
    pipeline = TaskClassificationPipeline(
        SglangClientTaskClassificationModel(
            backend,
            model_id="turn-router",
            model_version="omni-turn-router-v1.0",
        )
    )
    app = create_task_classification_app(pipeline, token="test-health-token")
    async with http(app) as client:
        state = (await client.get("/v1/prompt-debug/state")).json()
        payload = msgpack.unpackb(_body("hello"), raw=False)
        payload["router_profile"] = "v1.0"
        body = {
            "payload": payload,
            "expected_state_sha256": state["state_sha256"],
            "rules": {
                "system_prompt": "test",
                "mcp_scope": "test",
                "multimodal_scope": "test",
            },
            "operation": "run",
        }
        task = asyncio.create_task(client.post("/v1/prompt-debug/evaluate", json=body))
        result = await settled(backend.calls.get())
        await monitor(client, 1, 0, "classification_request")
        result.set_result("0")
        assert (await settled(task)).status_code == 200
        await monitor(client, 0, 0, "classification_request")
        body["operation"] = "preview"
        assert (
            await client.post("/v1/prompt-debug/evaluate", json=body)
        ).status_code == 200
        assert backend.calls.empty()
        await monitor(client, 0, 0, "classification_request")


async def gateway_socket(app, session_id):
    socket = Socket(app, "/v1/inference-session")
    await socket.accepted()
    socket.send(
        {"type": "session.open", "contract_version": 4, "session_id": session_id}
    )
    assert (await socket.receive())["type"] == "session.ready"
    return socket


async def gateway_counts(client, connections, stages, speech):
    health = (await client.get("/health")).json()
    stats = health.pop("monitor")
    assert health == (await client.get("/ready")).json()
    assert stats["connections"] == connections
    assert stats["active_stages"] == stages
    assert stats["active_speech"] == speech
    assert set(stats) == {
        "schema",
        "observed_at",
        "workload_kind",
        "active",
        "pending",
        "state",
        "sessions_complete",
        "connections",
        "active_stages",
        "active_speech",
        "last_finished_at",
    }
    assert stats["schema"] == "framex.runtime.v1"
    assert stats["workload_kind"] == "gateway_request"
    assert stats["active"] == stages + speech
    assert stats["pending"] == 0
    assert stats["state"] == ("busy" if stages or speech else "idle")
    assert stats["sessions_complete"] is False
    return stats


@pytest.mark.asyncio
async def test_gateway_counts_real_tasks_across_sockets_and_cancel_cleanup(monkeypatch):
    from sglang_omni.serve.inference_gateway import app as gw
    from tests.unit_test.serve.test_inference_gateway import _config

    stage = BlockingRouter()
    speech = BlockingRouter()

    async def run_stage(self, *args):
        await stage.classify(None)

    async def run_speech(self, *args):
        await speech.classify(None)

    monkeypatch.setattr(gw._Session, "_run_stage", run_stage)
    monkeypatch.setattr(gw._Session, "_run_speech", run_speech)
    config = _config(reply_speech=gw.GatewaySpeechConfig(endpoint="http://tts/stream"))
    app = gw.create_inference_gateway_app(config)
    async with (
        http(app) as client,
        http(gw.create_inference_gateway_app(config)) as other,
    ):
        a = await gateway_socket(app, "one")
        b = await gateway_socket(app, "two")
        assert (await gateway_counts(client, 2, 0, 0))["last_finished_at"] is None
        for socket in (a, b):
            socket.send(
                {
                    "type": "stage.request",
                    "stage": "reply",
                    "request_id": "same",
                    "payload": {},
                }
            )
            assert (await socket.receive())["type"] == "stage.accepted"
        first, second = await settled(stage.calls.get()), await settled(
            stage.calls.get()
        )
        b.send(
            {
                "type": "speech.request",
                "request_id": "tts",
                "text": "ok",
                "voice": "v",
                "instruction": "i",
            }
        )
        assert (await b.receive())["type"] == "speech.accepted"
        audio = await settled(speech.calls.get())
        await gateway_counts(client, 2, 2, 1)
        await gateway_counts(other, 0, 0, 0)
        first.set_result(None)
        audio.set_exception(RuntimeError("provider failure"))
        stage.cancel_release.clear()
        b.send({"type": "request.cancel", "request_id": "same"})
        await settled(stage.cancel_started.wait())
        assert second.cancelled()
        await gateway_counts(client, 2, 1, 0)
        stage.cancel_release.set()
        b.disconnect()
        await settled(b.task)
        stats = await gateway_counts(client, 1, 0, 0)
        assert 0 < stats["last_finished_at"] <= stats["observed_at"]
        a.disconnect()
        await settled(a.task)
        await gateway_counts(client, 0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("speculate", [False, True])
async def test_gateway_reservation_probe_and_disconnect_are_not_business_tasks(
    monkeypatch, speculate
):
    from sglang_omni.serve.inference_gateway import app as gw
    from tests.unit_test.serve.test_inference_gateway import _config

    stage = BlockingRouter()
    stage.cancel_release.clear()

    async def run_stage(self, *args):
        # Probe and flush tasks cannot contribute to model occupancy.
        self.availability_probes["reply"] = asyncio.create_task(asyncio.Event().wait())
        self.segment_flush_tasks["reply"] = asyncio.create_task(asyncio.Event().wait())
        await stage.classify(None)

    monkeypatch.setattr(gw._Session, "_run_stage", run_stage)

    async def speculate_speech(self, state):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        gw._Session, "_run_adaptive_speculative_speech", speculate_speech
    )
    app = gw.create_inference_gateway_app(
        _config(
            adaptive_plain_reply_speech=speculate,
            reply_speech=(
                gw.GatewaySpeechConfig(endpoint="http://tts/stream")
                if speculate
                else None
            ),
        )
    )
    async with http(app) as client:
        socket = await gateway_socket(app, "session")
        socket.send(
            {
                "type": "stage.request",
                "stage": "reply",
                "payload": {},
                "request_id": "r",
                "speech_speculation": {
                    "request_id": "reserved",
                    "voice": "v",
                    "instruction": "i",
                    "generation_id": "g",
                    "output_epoch": "1",
                },
            }
        )
        assert (await socket.receive())["type"] == "stage.accepted"
        await settled(stage.calls.get())
        await gateway_counts(client, 1, 1, int(speculate))
        socket.disconnect()
        await settled(stage.cancel_started.wait())
        await gateway_counts(client, 0, 1, 0)
        stage.cancel_release.set()
        await settled(socket.task)
        await gateway_counts(client, 0, 0, 0)
