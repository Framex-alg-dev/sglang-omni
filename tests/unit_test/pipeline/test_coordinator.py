# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import gc
from queue import Queue

import pytest

from sglang_omni.pipeline.coordinator import Coordinator
from sglang_omni.pipeline.tp_control import TPLeaderFanout
from sglang_omni.proto import (
    AdminMessage, AdminOperation, AdminResult, AdminResultMessage,
    CompleteMessage, OmniRequest, StreamMessage,
)
from tests.unit_test.fixtures.pipeline_fakes import RecordingCoordinatorControlPlane


def test_coordinator_multi_terminal_completion_and_abort_contracts() -> None:
    """Preserves multi-terminal completion and abort cancellation semantics."""

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator._submit_request("req-1", {"text": "hello"})
        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "hi"})
        )
        assert not coordinator._completion_futures["req-1"].done()
        await coordinator._handle_completion(
            CompleteMessage("req-1", "code2wav", True, result={"audio": "ok"})
        )
        assert coordinator._completion_futures["req-1"].result() == {
            "decode": {"text": "hi"},
            "code2wav": {"audio": "ok"},
        }

        await coordinator._submit_request("req-2", "hello")
        future = coordinator._completion_futures["req-2"]
        assert await coordinator.abort("req-2") is True
        assert control_plane.aborts[0].request_id == "req-2"
        with pytest.raises(asyncio.CancelledError):
            await future

    asyncio.run(_run())


def test_coordinator_resolves_active_terminal_subset_per_request() -> None:
    async def _run() -> None:
        def terminal_stages(request: OmniRequest) -> list[str]:
            assert isinstance(request, OmniRequest)
            if request.metadata.get("audio"):
                return ["decode", "code2wav"]
            return ["decode"]

        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
            terminal_stages_resolver=terminal_stages,
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator._submit_request(
            "text-req",
            OmniRequest(inputs="hello", metadata={"audio": False}),
        )
        await coordinator._handle_completion(
            CompleteMessage("text-req", "decode", True, result={"text": "hi"})
        )
        assert coordinator._completion_futures["text-req"].result() == {"text": "hi"}

        await coordinator._submit_request("raw-text-req", "hello")
        await coordinator._handle_completion(
            CompleteMessage("raw-text-req", "decode", True, result={"text": "raw"})
        )
        assert coordinator._completion_futures["raw-text-req"].result() == {
            "text": "raw"
        }

        await coordinator._submit_request(
            "audio-req",
            OmniRequest(inputs="hello", metadata={"audio": True}),
        )
        await coordinator._handle_completion(
            CompleteMessage("audio-req", "decode", True, result={"text": "hi"})
        )
        assert not coordinator._completion_futures["audio-req"].done()
        await coordinator._handle_completion(
            CompleteMessage(
                "audio-req",
                "code2wav",
                True,
                result={"audio": "ok"},
            )
        )
        assert coordinator._completion_futures["audio-req"].result() == {
            "decode": {"text": "hi"},
            "code2wav": {"audio": "ok"},
        }

    asyncio.run(_run())


def test_coordinator_rejects_invalid_resolved_terminal_subset() -> None:
    async def _run() -> None:
        for resolved, error in (
            ([], "no terminal stages"),
            (["decode", "missing"], "outside the static terminal stages"),
            ("decode", "must return a sequence"),
        ):
            coordinator = Coordinator(
                "inproc://complete",
                "inproc://abort",
                entry_stage="preprocess",
                terminal_stages=["decode", "code2wav"],
                terminal_stages_resolver=lambda request, resolved=resolved: resolved,
            )
            coordinator.control_plane = RecordingCoordinatorControlPlane()
            coordinator.register_stage("preprocess", "inproc://preprocess")

            with pytest.raises(ValueError, match=error):
                await coordinator._submit_request("req-1", OmniRequest(inputs="hello"))
            assert coordinator._requests == {}
            assert coordinator.control_plane.submitted == []

    asyncio.run(_run())


def test_coordinator_stream_cleans_queue_when_terminal_resolver_rejects() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
            terminal_stages_resolver=lambda request: [],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        with pytest.raises(ValueError, match="no terminal stages"):
            await stream.__anext__()
        await stream.aclose()

        assert coordinator._stream_queues == {}
        assert coordinator._completion_futures == {}
        assert coordinator.control_plane.submitted == []

    asyncio.run(_run())


def test_coordinator_stream_uses_request_terminal_subset_after_cleanup() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
            terminal_stages_resolver=lambda request: ["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        events = []

        async def _consume() -> None:
            async for event in coordinator.stream("req-1", OmniRequest(inputs="hello")):
                events.append(event)

        task = asyncio.create_task(_consume())
        for _ in range(10):
            if "req-1" in coordinator._requests:
                break
            await asyncio.sleep(0)
        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "hi"})
        )
        await asyncio.wait_for(task, timeout=1)

        assert [event.from_stage for event in events] == ["decode"]

    asyncio.run(_run())


def test_coordinator_stream_received_event_pairs_terminal_chunk(monkeypatch) -> None:
    events: list[dict] = []
    monkeypatch.setattr(
        "sglang_omni.pipeline.coordinator._emit_event",
        lambda **kwargs: events.append(kwargs),
    )

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        queue: asyncio.Queue = asyncio.Queue()
        coordinator._stream_queues["req-1"] = queue

        await coordinator._handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "hi"},
                modality="text",
                chunk_id=1,
            )
        )

        routed = queue.get_nowait()
        assert routed.chunk_id == 1

    asyncio.run(_run())

    receive_events = [
        event
        for event in events
        if event["event_name"] == "stage_stream_chunk_received"
    ]
    assert len(receive_events) == 1
    assert receive_events[0]["stage"] == "coordinator"
    assert receive_events[0]["metadata"] == {
        "from_stage": "decode",
        "chunk_id": 1,
        "modality": "text",
    }


def test_stream_message_round_trips_terminal_chunk_id() -> None:
    msg = StreamMessage(
        request_id="req-1",
        from_stage="decode",
        chunk={"text": "hi"},
        modality="text",
        chunk_id=3,
    )

    round_trip = StreamMessage.from_dict(msg.to_dict())

    assert round_trip.chunk_id == 3
    assert round_trip.modality == "text"


def test_coordinator_failure_completion_fails_fast_and_cleans_state() -> None:
    """Preserves fail-fast behavior and cleanup after any terminal failure."""

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator._submit_request("req-1", "hello")
        future = coordinator._completion_futures["req-1"]
        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "hi"})
        )
        assert coordinator._partial_results["req-1"] == {"decode": {"text": "hi"}}

        await coordinator._handle_completion(
            CompleteMessage("req-1", "code2wav", False, error="boom")
        )

        with pytest.raises(RuntimeError, match="boom"):
            await future
        assert "req-1" not in coordinator._requests
        assert "req-1" not in coordinator._partial_results
        assert control_plane.aborts[-1].request_id == "req-1"

    asyncio.run(_run())


def test_coordinator_fail_pending_requests_resolves_waiters() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator._submit_request("req-1", "hello")
        future = coordinator._completion_futures["req-1"]

        await coordinator.fail_pending_requests(RuntimeError("stage died"))

        with pytest.raises(RuntimeError, match="stage died"):
            await future
        assert coordinator._requests == {}
        assert coordinator._partial_results == {}

    asyncio.run(_run())


async def _drive_stream_until_registered(coordinator: Coordinator, request_id: str):
    """Start consuming a stream and return (task, error_sink, future) once the
    request's completion future has been created."""
    error_sink: list[str] = []

    async def _consume() -> None:
        try:
            async for _msg in coordinator.stream(request_id, "hello"):
                pass
        except RuntimeError as exc:
            error_sink.append(str(exc))

    task = asyncio.create_task(_consume())
    for _ in range(100):
        if request_id in coordinator._completion_futures:
            break
        await asyncio.sleep(0)
    future = coordinator._completion_futures[request_id]
    return task, error_sink, future


def test_coordinator_stream_early_close_aborts_and_cleans_state() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator._stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "hello"},
                modality="text",
            )
        )
        await first_chunk
        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert "req-1" not in coordinator._requests
        assert "req-1" not in coordinator._stream_queues
        assert "req-1" not in coordinator._completion_futures

    asyncio.run(_run())


def test_stream_close_after_one_terminal_aborts_remaining_terminal_work() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode", "code2wav"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", "hello")
        first_terminal = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator._requests:
                break
            await asyncio.sleep(0)
        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "done"})
        )
        assert (await first_terminal).from_stage == "decode"
        assert coordinator._partial_results["req-1"] == {"decode": {"text": "done"}}

        await stream.aclose()

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert coordinator._requests == {}
        assert coordinator._partial_results == {}
        assert coordinator._completion_futures == {}
        assert coordinator._stream_queues == {}

    asyncio.run(_run())


def test_coordinator_stream_natural_completion_does_not_abort() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        async def _consume() -> list[CompleteMessage | StreamMessage]:
            return [
                message
                async for message in coordinator.stream(
                    "req-1", OmniRequest(inputs="hello")
                )
            ]

        task = asyncio.create_task(_consume())
        for _ in range(100):
            if "req-1" in coordinator._requests:
                break
            await asyncio.sleep(0)
        await coordinator._handle_completion(
            CompleteMessage(
                request_id="req-1",
                from_stage="decode",
                success=True,
                result={"text": "hello"},
            )
        )
        messages = await task

        assert len(messages) == 1
        assert control_plane.aborts == []
        assert "req-1" not in coordinator._requests
        assert "req-1" not in coordinator._stream_queues
        assert "req-1" not in coordinator._completion_futures

    asyncio.run(_run())


def test_duplicate_stream_preserves_existing_non_stream_request() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        await coordinator._submit_request("req-1", "original")
        original_request = coordinator._requests["req-1"]
        original_future = coordinator._completion_futures["req-1"]

        duplicate = coordinator.stream("req-1", "duplicate")
        with pytest.raises(ValueError, match="already exists"):
            await anext(duplicate)

        assert coordinator._requests["req-1"] is original_request
        assert coordinator._completion_futures["req-1"] is original_future
        assert "req-1" not in coordinator._stream_queues
        assert control_plane.aborts == []

        assert await coordinator.abort("req-1") is True
        with pytest.raises(asyncio.CancelledError):
            await original_future

    asyncio.run(_run())


def test_completed_stream_allows_request_id_reuse_after_owner_closes() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", "original")
        terminal_event = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator._requests:
                break
            await asyncio.sleep(0)
        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "done"})
        )
        assert (await terminal_event).result == {"text": "done"}

        old_future = coordinator._completion_futures["req-1"]
        old_queue = coordinator._stream_queues["req-1"]
        assert "req-1" not in coordinator._requests

        with pytest.raises(ValueError, match="already exists"):
            await coordinator._submit_request("req-1", "replacement")
        assert coordinator._completion_futures["req-1"] is old_future
        assert coordinator._stream_queues["req-1"] is old_queue

        await stream.aclose()
        assert "req-1" not in coordinator._completion_futures
        assert "req-1" not in coordinator._stream_queues
        await coordinator._submit_request("req-1", "replacement")
        assert coordinator._requests["req-1"].request_id == "req-1"

    asyncio.run(_run())


def test_stream_abort_reserves_request_id_while_broadcast_is_in_flight() -> None:
    class BlockingAbortControlPlane(RecordingCoordinatorControlPlane):
        def __init__(self) -> None:
            super().__init__()
            self.abort_started = asyncio.Event()
            self.release_abort = asyncio.Event()

        async def broadcast_abort(self, msg) -> None:
            self.aborts.append(msg)
            self.abort_started.set()
            await self.release_abort.wait()

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = BlockingAbortControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", "original")
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator._requests:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "partial"},
                modality="text",
            )
        )
        await first_chunk

        close_task = asyncio.create_task(stream.aclose())
        await control_plane.abort_started.wait()

        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", True, result={"text": "done"})
        )
        assert "req-1" not in coordinator._requests
        assert "req-1" in coordinator._abort_tasks

        with pytest.raises(ValueError, match="already exists"):
            await coordinator._submit_request("req-1", "replacement")

        control_plane.release_abort.set()
        await close_task
        assert coordinator._abort_tasks == {}
        assert coordinator._completion_futures == {}
        assert coordinator._stream_queues == {}

    asyncio.run(_run())


def test_stream_cancellation_is_preserved_after_abort_cleanup() -> None:
    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        next_event = asyncio.create_task(anext(coordinator.stream("req-1", "hello")))
        for _ in range(100):
            if "req-1" in coordinator._requests:
                break
            await asyncio.sleep(0)

        next_event.cancel()
        with pytest.raises(asyncio.CancelledError):
            await next_event

        assert [msg.request_id for msg in control_plane.aborts] == ["req-1"]
        assert coordinator._requests == {}
        assert coordinator._completion_futures == {}
        assert coordinator._stream_queues == {}
        assert coordinator._abort_tasks == {}

    asyncio.run(_run())


def test_coordinator_stream_abort_failure_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingAbortControlPlane(RecordingCoordinatorControlPlane):
        async def broadcast_abort(self, msg) -> None:
            self.aborts.append(msg)
            raise RuntimeError("abort transport unavailable")

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        control_plane = FailingAbortControlPlane()
        coordinator.control_plane = control_plane
        coordinator.register_stage("preprocess", "inproc://preprocess")

        stream = coordinator.stream("req-1", OmniRequest(inputs="hello"))
        first_chunk = asyncio.create_task(anext(stream))
        for _ in range(100):
            if "req-1" in coordinator._stream_queues:
                break
            await asyncio.sleep(0)
        await coordinator._handle_stream(
            StreamMessage(
                request_id="req-1",
                from_stage="decode",
                chunk={"text": "hello"},
                modality="text",
            )
        )
        await first_chunk
        await stream.aclose()

        assert "req-1" not in coordinator._stream_queues
        assert "req-1" not in coordinator._completion_futures

    with caplog.at_level("WARNING"):
        asyncio.run(_run())
    assert "Failed to abort request req-1" in caplog.text


def test_coordinator_stream_abort_cancels_future_without_unretrieved_exception() -> (
    None
):
    """Aborting a streaming request cancels its completion future instead of
    setting an exception no one retrieves, so the event loop never reports a
    'Future exception was never retrieved' error."""

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        loop = asyncio.get_running_loop()
        handler_contexts: list = []
        loop.set_exception_handler(
            lambda _loop, context: handler_contexts.append(context)
        )

        task, error_sink, future = await _drive_stream_until_registered(
            coordinator, "req-1"
        )

        assert await coordinator.abort("req-1") is True
        await asyncio.wait_for(task, timeout=1)

        # Stream terminated via its queue; the future is cancelled rather than
        # carrying an un-retrieved exception.
        assert error_sink == ["aborted"]
        assert future.cancelled() is True
        assert "req-1" not in coordinator._completion_futures

        # Dropping the future must not trip the loop's exception handler.
        del future
        gc.collect()
        assert not any(
            "never retrieved" in str(ctx.get("message", "")) for ctx in handler_contexts
        )

    asyncio.run(_run())


def test_coordinator_stream_fail_pending_requests_cancels_future() -> None:
    """A coordinator failure reaches the stream without leaving an exception
    on its unused completion future."""

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        loop = asyncio.get_running_loop()
        handler_contexts: list = []
        loop.set_exception_handler(
            lambda _loop, context: handler_contexts.append(context)
        )

        task, error_sink, future = await _drive_stream_until_registered(
            coordinator, "req-1"
        )

        await coordinator.fail_pending_requests(RuntimeError("stage died"))
        await asyncio.wait_for(task, timeout=1)

        assert error_sink == ["stage died"]
        assert future.cancelled() is True
        assert "req-1" not in coordinator._completion_futures

        del future
        gc.collect()
        assert not any(
            "never retrieved" in str(ctx.get("message", "")) for ctx in handler_contexts
        )

    asyncio.run(_run())


def test_coordinator_stream_stage_failure_cancels_future() -> None:
    """A stage failure on a streaming request cancels the completion future
    (which the stream consumer never awaits) rather than setting an exception
    that would be reported as never retrieved."""

    async def _run() -> None:
        coordinator = Coordinator(
            "inproc://complete",
            "inproc://abort",
            entry_stage="preprocess",
            terminal_stages=["decode"],
        )
        coordinator.control_plane = RecordingCoordinatorControlPlane()
        coordinator.register_stage("preprocess", "inproc://preprocess")

        task, error_sink, future = await _drive_stream_until_registered(
            coordinator, "req-1"
        )

        await coordinator._handle_completion(
            CompleteMessage("req-1", "decode", False, error="boom")
        )
        await asyncio.wait_for(task, timeout=1)

        assert error_sink == ["boom"]
        assert future.cancelled() is True
        assert "req-1" not in coordinator._completion_futures

    asyncio.run(_run())


def test_cancelled_submit_releases_future_before_confirmed_abort(monkeypatch) -> None:
    async def run() -> None:
        coordinator = Coordinator("inproc://complete", "inproc://abort", entry_stage="encode")
        coordinator.register_stage("encode", "inproc://encode")
        control_plane = RecordingCoordinatorControlPlane()
        coordinator.control_plane = control_plane
        entered = asyncio.Event()

        async def submit(*args):
            entered.set()
            await asyncio.Future()

        async def send_admin(stage, endpoint, message):
            operation = message.operation
            coordinator._handle_admin_result(AdminResult(
                op_id=operation.op_id, stage=stage, action=operation.action,
                success=True, data={"request_cleanup_confirmed": True},
            ))

        monkeypatch.setattr(control_plane, "submit_to_stage", submit)
        monkeypatch.setattr(control_plane, "send_admin", send_admin)
        await coordinator.start()
        request = asyncio.create_task(coordinator.submit("camera", {"text": "test"}))
        await asyncio.wait_for(entered.wait(), timeout=1)
        future = coordinator._completion_futures["camera"]
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(request, timeout=1)
        assert future.cancelled()
        assert "camera" not in coordinator._completion_futures
        assert coordinator.get_request_info("camera") is not None
        await asyncio.wait_for(coordinator.abort_and_wait("camera"), timeout=1)
        assert coordinator.get_request_info("camera") is None
        await coordinator.stop()

    asyncio.run(run())


def test_confirmed_abort_waits_for_all_stages_and_deduplicates_waiters() -> None:
    async def run() -> None:
        coordinator = Coordinator("inproc://complete", "inproc://abort", entry_stage="encode")
        coordinator.register_stage("encode", "inproc://encode")
        coordinator.register_stage("thinker", "inproc://thinker")
        sent = asyncio.Queue()

        class DelayedCleanup(RecordingCoordinatorControlPlane):
            async def send_admin(self, stage, endpoint, message):
                await sent.put((stage, message.operation))

        coordinator.control_plane = DelayedCleanup()
        coordinator._running = True
        await coordinator._submit_request("camera", {"text": "test"})
        model_result = coordinator._completion_futures["camera"]
        cleanup = asyncio.create_task(coordinator.abort_and_wait("camera"))
        duplicate = asyncio.create_task(coordinator.abort_and_wait("camera"))
        for expected in ("encode", "thinker"):
            stage, operation = await asyncio.wait_for(sent.get(), timeout=1)
            assert stage == expected
            assert operation.payload == {"request_id": "camera"}
            assert not cleanup.done() and not model_result.done()
            coordinator._handle_admin_result(AdminResult(
                op_id=operation.op_id, stage=stage, action=operation.action, success=True,
                data={"request_cleanup_confirmed": True},
            ))
        await asyncio.wait_for(asyncio.gather(cleanup, duplicate), timeout=1)
        assert sent.empty()
        assert "camera" not in coordinator._requests
        with pytest.raises(asyncio.CancelledError):
            await model_result

    asyncio.run(run())


def test_slow_cleanup_does_not_block_cancelling_an_unrelated_request() -> None:
    async def run() -> None:
        coordinator = Coordinator("inproc://complete", "inproc://abort", entry_stage="thinker")
        coordinator.register_stage("thinker", "inproc://thinker")
        coordinator._running = True
        sent = asyncio.Queue()

        class DelayedCleanup(RecordingCoordinatorControlPlane):
            async def send_admin(self, stage, endpoint, message):
                await sent.put(message.operation)

        coordinator.control_plane = DelayedCleanup()

        def settle(operation):
            coordinator._handle_admin_result(AdminResult(
                op_id=operation.op_id, stage="thinker", action=operation.action, success=True,
                data={"request_cleanup_confirmed": True},
            ))

        body = asyncio.create_task(coordinator.abort_and_wait("body"))
        body_op = await asyncio.wait_for(sent.get(), timeout=1)
        expression = asyncio.create_task(coordinator.abort_and_wait("expression"))
        expression_op = await asyncio.wait_for(sent.get(), timeout=1)
        assert [op.payload["request_id"] for op in (body_op, expression_op)] == ["body", "expression"]
        settle(expression_op)
        await asyncio.wait_for(expression, timeout=1)
        assert not body.done()
        settle(body_op)
        await asyncio.wait_for(body, timeout=1)

    asyncio.run(run())


def test_tp_admin_results_are_demultiplexed_by_operation_and_rank() -> None:
    async def run() -> None:
        work_queues = [Queue(), Queue()]
        result_queues = [Queue(), Queue()]
        fanout = TPLeaderFanout(
            "thinker", follower_work_queues=work_queues, follower_abort_queues=[],
            follower_admin_result_queues=result_queues,
        )
        try:
            for op_id in ("expired", "body", "expression"):
                await fanout.fanout_control(AdminMessage(AdminOperation(op_id, "test")))
            with pytest.raises(asyncio.TimeoutError):
                await fanout.collect_admin_results("expired", timeout_s=0)
            body = asyncio.create_task(fanout.collect_admin_results("body", timeout_s=1))
            expression = asyncio.create_task(fanout.collect_admin_results("expression", timeout_s=1))
            for rank, q in enumerate(result_queues):
                for op_id in ("expired", "expression"):
                    q.put(AdminResultMessage(AdminResult(op_id, "thinker", "test", True, rank=rank + 1)))
            assert [msg.result.rank for msg in await expression] == [1, 2]
            assert not body.done()
            for rank, q in enumerate(result_queues):
                q.put(AdminResultMessage(AdminResult("body", "thinker", "test", True, rank=rank + 1)))
            assert [msg.result.op_id for msg in await body] == ["body", "body"]
        finally:
            fanout.close()

    asyncio.run(run())
