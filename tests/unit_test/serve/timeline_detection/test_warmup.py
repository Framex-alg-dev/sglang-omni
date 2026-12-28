# SPDX-License-Identifier: Apache-2.0
"""Event startup must warm the actual media path before accepting sessions."""

import asyncio
import base64
import io
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import av
import pytest

from sglang_omni.serve.timeline_detection import warmup
from sglang_omni.serve.timeline_detection.contracts import CONTRACT_VERSION

_ENABLED = "SGLANG_OMNI_TIMELINE_WARMUP"
_TIMEOUT = "SGLANG_OMNI_TIMELINE_WARMUP_TIMEOUT_S"


def test_warmup_is_opt_in(monkeypatch):
    monkeypatch.delenv(_ENABLED, raising=False)
    monkeypatch.delenv(_TIMEOUT, raising=False)
    assert warmup.warmup_timeout_from_env() is None
    monkeypatch.setenv(_ENABLED, "1")
    assert warmup.warmup_timeout_from_env() == 30
    monkeypatch.setenv(_TIMEOUT, "2.5")
    assert warmup.warmup_timeout_from_env() == 2.5
    monkeypatch.setenv(_ENABLED, "invalid")
    with pytest.raises(ValueError, match=_ENABLED):
        warmup.warmup_timeout_from_env()


@pytest.mark.parametrize("timeout", ["0", "-1", "inf", "nan", "invalid"])
def test_invalid_timeout(monkeypatch, timeout):
    monkeypatch.setenv(_ENABLED, "on")
    monkeypatch.setenv(_TIMEOUT, timeout)
    with pytest.raises(ValueError, match=_TIMEOUT):
        warmup.warmup_timeout_from_env()


@pytest.fixture
def client():
    return SimpleNamespace(
        prefill_completion_prefix=AsyncMock(return_value=True),
        completion=AsyncMock(),
        abort_and_wait=AsyncMock(),
        release_session_cache=AsyncMock(return_value={"success": True}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("private_moe", [False, True])
async def test_warmup_windows_in_private_session(client, monkeypatch, private_moe):
    monkeypatch.delenv("SGLANG_OMNI_TIMELINE_SYSTEM_PROMPT_PATH", raising=False)
    if private_moe:
        monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", "/private-moe")
        histories = (0, 1, 15)
    else:
        monkeypatch.delenv("SGLANG_MOE_CONFIG_DIR", raising=False)
        histories = (0, 1)
    owners = set()
    for _ in range(2):
        client.completion.reset_mock()
        await warmup.warmup_timeline(client, model_id="event", timeout_s=2)
        prefix_args, prefix_kwargs = client.prefill_completion_prefix.await_args
        prefix = prefix_args[0]
        assert prefix.metadata["prefill_only"]
        owner = prefix.metadata["session_instance_id"]
        assert owner not in owners
        owners.add(owner)
        client.release_session_cache.assert_awaited_with(owner)
        ids = {prefix_kwargs["request_id"]}
        assert client.completion.await_count == len(histories)
        for history, (args, kwargs) in zip(histories, client.completion.await_args_list):
            request = args[0]
            meta = request.metadata
            assert request.model == "event"
            assert meta["task"] == "timeline_detection"
            assert meta["contract_version"] == CONTRACT_VERSION
            assert meta["session_instance_id"] == meta["session_id"] == owner
            assert meta["logical_request_id"] == kwargs["request_id"]
            ids.add(kwargs["request_id"])
            assert prefix.messages[0].content == request.messages[0].content
            assert meta["history_frame_count"] == history
            assert meta["current_frame_count"] == 2
            assert meta["audio_start_ms"] == 500
            video = base64.b64decode(meta["videos"][0].split(",", 1)[1])
            with av.open(io.BytesIO(video)) as container:
                assert container.streams.video[0].average_rate == 2
                assert len(list(container.decode(video=0))) == 2 + history
            audio = base64.b64decode(meta["audios"][0].split(",", 1)[1])
            with wave.open(io.BytesIO(audio)) as wav:
                assert wav.getparams()[:4] == (1, 2, 16000, 8000 * (history + 1))
        assert len(ids) == len(histories) + 1
    assert (
        client.prefill_completion_prefix.await_count
        == client.release_session_cache.await_count
        == 2
    )
    client.abort_and_wait.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "cancel", "error"])
async def test_failure_settles_request_and_releases_cache(client, failure):
    order = []

    async def fail(request, *, request_id):
        if failure == "timeout":
            await asyncio.Event().wait()
        if failure == "cancel":
            raise asyncio.CancelledError
        raise RuntimeError("backend error")

    client.completion.side_effect = fail
    client.abort_and_wait.side_effect = lambda rid: order.append(("abort", rid))
    client.release_session_cache.side_effect = lambda owner: order.append(
        ("release", owner)
    )
    expected = {
        "timeout": asyncio.TimeoutError,
        "cancel": asyncio.CancelledError,
        "error": RuntimeError,
    }[failure]
    with pytest.raises(expected):
        await warmup.warmup_timeline(client, model_id="event", timeout_s=0.1)
    args, kwargs = client.completion.await_args
    assert order == [
        ("abort", kwargs["request_id"]),
        ("release", args[0].metadata["session_instance_id"]),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed_window", [2, 3])
async def test_window_failure_cancels_only_its_request(client, monkeypatch, failed_window):
    monkeypatch.setenv("SGLANG_MOE_CONFIG_DIR", "/private-moe")
    client.completion.side_effect = [None] * (failed_window - 1) + [
        RuntimeError("window failed")
    ]
    with pytest.raises(RuntimeError, match="window failed"):
        await warmup.warmup_timeline(client, model_id="event", timeout_s=2)
    assert client.completion.await_count == failed_window
    args, kwargs = client.completion.await_args
    client.abort_and_wait.assert_awaited_once_with(kwargs["request_id"])
    client.release_session_cache.assert_awaited_once_with(
        args[0].metadata["session_instance_id"]
    )


@pytest.mark.asyncio
async def test_failed_prefix_never_starts_media_or_leaks_session(client):
    client.prefill_completion_prefix.return_value = False
    with pytest.raises(RuntimeError, match="prefix prefill"):
        await warmup.warmup_timeline(client, model_id="event", timeout_s=2)
    args, kwargs = client.prefill_completion_prefix.await_args
    client.abort_and_wait.assert_awaited_once_with(kwargs["request_id"])
    client.release_session_cache.assert_awaited_once_with(
        args[0].metadata["session_instance_id"]
    )
    client.completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_release_blocks_readiness(client):
    client.release_session_cache.return_value = {"success": False}
    with pytest.raises(RuntimeError, match="release"):
        await warmup.warmup_timeline(client, model_id="event", timeout_s=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["off", "on", "failed"])
async def test_launcher_waits_before_serving(monkeypatch, client, mode):
    from sglang_omni.serve import launcher

    monkeypatch.setenv("SGLANG_OMNI_SERVICE_ROLE", "timeline-detection")
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_DETECTION_TOKEN", "test")
    monkeypatch.setenv("SGLANG_OMNI_MODEL_VERSION", "test")
    monkeypatch.setenv("SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL", "direct-1115-v1")
    monkeypatch.setenv(_ENABLED, "0" if mode == "off" else "1")
    monkeypatch.setenv(_TIMEOUT, "12")
    runner = Mock(start=AsyncMock(), stop=AsyncMock(), wait_failed=lambda: None)
    monkeypatch.setattr(launcher, "validate_model_release_from_env", Mock())
    monkeypatch.setattr(launcher, "_find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", lambda config: runner)
    monkeypatch.setattr(launcher, "_placement_log_summary", Mock())
    runner.prep.placement_plan.gpus = {}
    monkeypatch.setattr(launcher, "Client", lambda coordinator: client)
    monkeypatch.setattr(launcher, "ProfilerControlClient", Mock())
    order = []

    async def start(backend, *, model_id, timeout_s):
        assert backend is client and model_id == "event" and timeout_s == 12
        if mode == "failed":
            raise RuntimeError("startup failed")
        order.append("warm")

    async def serve(server):
        order.append("serve")

    monkeypatch.setattr(warmup, "warmup_timeline", start)
    monkeypatch.setattr(launcher.uvicorn.Server, "serve", serve)
    config = SimpleNamespace(name="pipeline")
    if mode == "failed":
        with pytest.raises(RuntimeError, match="startup failed"):
            await launcher._run_server(config, model_name="event")
        assert order == []
    else:
        await launcher._run_server(config, model_name="event")
        assert order == (["warm", "serve"] if mode == "on" else ["serve"])
    runner.stop.assert_awaited_once()
