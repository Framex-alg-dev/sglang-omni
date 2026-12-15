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


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("flag", ["first_token_eos", "partial_kv_eos"])
def test_only_retry_is_cold(stream, flag):
    async def run():
        seen = []

        async def submit(rid, request):
            seen.append((rid, request))
            return {flag: True, "text": "", "finish_reason": "stop"}

        async def generate(rid, request):
            yield SimpleNamespace(result=await submit(rid, request))

        client = Client(SimpleNamespace(stream=generate, submit=submit))
        chunks = [c async for c in client.generate(reply(stream=stream), "public")]
        (rid, initial), (retry_id, retry) = seen
        assert rid == "public" and retry_id != rid
        assert "_reply_cold_retry" not in initial.metadata
        assert retry.metadata == {**initial.metadata, "_reply_cold_retry": True}
        assert initial.inputs == retry.inputs
        assert len(chunks) == 1 and chunks[0].request_id == rid

    asyncio.run(run())


@pytest.mark.parametrize("locale", ["zh", "en"])
def test_voice_retry_preserves_history(monkeypatch, locale):
    from sglang_omni.client.types import Message

    monkeypatch.setenv("OMNI_DEV_VOICE_RULES", "1")

    async def run():
        coordinator = SimpleNamespace(
            submit=AsyncMock(side_effect=[
                {"first_token_eos": True, "text": "", "finish_reason": "stop"},
                {"text": "ok", "finish_reason": "stop"},
            ])
        )
        client = Client(coordinator)
        request = GenerateRequest(
            messages=[
                Message(role="system", content="history"),
                Message(role="user", content=[{"type": "audio"}]),
            ],
            metadata={
                "session_instance_id": "s",
                "runtime_workload_class": "committed_reply",
                "runtime_prompt_language": locale,
                "audios": ["data:audio/wav;base64,AAAA"],
            },
            stream=False,
            output_modalities=["text"],
        )
        chunks = [c async for c in client.generate(request, "public")]
        first, second = [call.args[1] for call in coordinator.submit.await_args_list]
        assert first.inputs["messages"][:-1] == second.inputs["messages"][:-1]
        assert first.inputs["audios"] == second.inputs["audios"]
        assert first.inputs["messages"][-1] != second.inputs["messages"][-1]
        assert second.metadata["_reply_cold_retry"] is True
        assert chunks[0].text == "ok"

    asyncio.run(run())
