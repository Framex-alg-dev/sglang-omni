import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest


def reply(**kwargs):
    return GenerateRequest(
        prompt="hi",
        output_modalities=["text"],
        metadata={"session_instance_id": "s", "runtime_workload_class": "committed_reply"},
        **kwargs,
    )


@pytest.mark.parametrize("max_tokens,expected_attempts", [(1, 1), (32, 2)])
def test_empty_retry_is_bounded(max_tokens, expected_attempts):
    async def run():
        empty = {"partial_kv_eos": True, "finish_reason": "stop", "text": ""}
        coordinator = SimpleNamespace(submit=AsyncMock(return_value=empty))
        client = Client(coordinator)
        chunks = [chunk async for chunk in client.generate(
            reply(stream=False, max_tokens=max_tokens), request_id="public"
        )]
        assert coordinator.submit.await_count == expected_attempts
        assert len(chunks) == 1
        assert chunks[0].request_id == "public"
        assert chunks[0].finish_reason == "stop"
        assert not client._reply_attempts

    asyncio.run(run())


def test_abort_and_wait_targets_active_retry():
    async def run():
        started = asyncio.Event()
        aborted = asyncio.Event()
        attempts = []

        async def submit(rid, request):
            attempts.append(rid)
            if len(attempts) == 1:
                return {"partial_kv_eos": True}
            started.set()
            await aborted.wait()
            raise asyncio.CancelledError()

        async def abort_and_wait(rid):
            assert rid == attempts[1] and rid != "public"
            aborted.set()

        client = Client(SimpleNamespace(submit=submit, abort_and_wait=abort_and_wait))

        async def consume():
            return [chunk async for chunk in client.generate(reply(stream=False), "public")]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(started.wait(), 2)
        await client.abort_and_wait("public")
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not client._reply_attempts

    asyncio.run(run())


def test_streamed_content_prevents_replay():
    from sglang_omni.proto import StreamMessage

    async def run():
        calls = []

        async def stream(rid, request):
            calls.append(rid)
            yield StreamMessage(request_id=rid, from_stage="decode", chunk="ok")
            yield SimpleNamespace(result={"partial_kv_eos": True, "finish_reason": "stop"})

        client = Client(SimpleNamespace(stream=stream))
        chunks = [c async for c in client.generate(reply(), "public")]
        assert calls == ["public"]
        assert chunks[0].text == "ok"
        assert [c.finish_reason for c in chunks] == [None, "stop"]

    asyncio.run(run())


@pytest.mark.parametrize("params", [{"stop": ["end"]}, {"json_schema": "{}"}])
def test_explicit_stop_or_constraint_prevents_replay(params):
    async def run():
        coordinator = SimpleNamespace(submit=AsyncMock(return_value={"partial_kv_eos": True}))
        client = Client(coordinator)
        chunks = [c async for c in client.generate(reply(stream=False, extra_params=params))]
        assert len(chunks) == 1
        assert coordinator.submit.await_count == 1

    asyncio.run(run())
