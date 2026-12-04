"""Measure Reply Omni text latency after WebSocket commit with 50 audio turns."""

import argparse
import asyncio
import audioop
import base64
import io
import json
from pathlib import Path
import statistics
import time
import uuid
import wave

import websockets

MODEL_NAME = "qwen3-omni-reply-audio-fp8"
RATE = 16_000


def audio_uri(file, samples, gain):
    data = file.read_bytes()
    with wave.open(io.BytesIO(data), "rb") as reader:
        if (
            reader.getframerate(),
            reader.getnchannels(),
            reader.getsampwidth(),
            reader.getnframes(),
        ) != (RATE, 1, 2, samples):
            raise ValueError(f"Invalid WAV format or manifest sample count: {file}")
        if gain != 1.0:
            params = reader.getparams()
            pcm = reader.readframes(samples)
    if gain != 1.0:
        adjusted = io.BytesIO()
        with wave.open(adjusted, "wb") as writer:
            writer.setparams(params)
            writer.writeframes(audioop.mul(pcm, 2, gain))
        data = adjusted.getvalue()
    return "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")


def build_payload(fixture_dir, case, turns, namespace, gain, model):
    history = case["history_audio"][:turns * 2]
    expected_roles = ["user", "assistant"] * turns
    if [clip["role"] for clip in history] != expected_roles or case["current_audio"]["role"] != "user":
        raise ValueError("Expected paired user and assistant audio followed by the current user audio")
    messages = [case["system_message"]]
    messages.extend({"role": clip["role"], "content": [{"type": "audio"}]} for clip in history)
    messages.append({"role": "user", "content": [case["last_user_control"], {"type": "audio"}]})
    clips = [*history, case["current_audio"]]
    payload = {
        **case["request"],
        "model": model,
        "messages": messages,
        "audios": [audio_uri(fixture_dir / c["file"], c["samples"], gain) for c in clips],
        "session_instance_id": namespace,
        "stream": True,
        "modalities": ["text"],
        "max_tokens": 48,
    }
    return payload, sum(clip["samples"] for clip in clips) / RATE


def elapsed_ms(start):
    return round((time.perf_counter() - start) * 1000, 1)


async def receive(ws, timeout):
    frame = json.loads(await asyncio.wait_for(ws.recv(), timeout))
    if frame.get("type") in ("error", "response.failed"):
        raise RuntimeError(str(frame)[:700])
    return frame


async def probe(endpoint, timeout, payload, duration, workload, turns, request_id=None):
    request_id = request_id or "audio-context-" + uuid.uuid4().hex
    start = json.dumps({
        "type": "request.start",
        "contract_version": 2,
        "request_id": request_id,
        "payload": payload,
    })
    async with websockets.connect(endpoint, compression=None, max_size=4 << 20, open_timeout=10) as ws:
        began = time.perf_counter()
        await ws.send(start)
        ready = await receive(ws, timeout)
        if ready.get("type") != "request.ready" or ready.get("request_id") != request_id:
            raise RuntimeError(f"Expected request.ready, got {str(ready)[:500]}")
        upload_ms = elapsed_ms(began)
        await ws.send(json.dumps({"type": "request.commit", "request_id": request_id}))
        committed = time.perf_counter()
        first_text_ms = None
        usage = {}
        finish_reason = None
        while True:
            frame = await receive(ws, timeout)
            frame_type = frame.get("type")
            if frame_type == "response.completed":
                done_ms = elapsed_ms(committed)
                break
            if frame_type != "response.delta":
                continue
            response = frame["response"]
            usage = response.get("usage") or usage
            for choice in response.get("choices", []):
                delta = choice.get("delta") or {}
                if delta.get("audio") is not None:
                    raise RuntimeError("Received audio in a text-only response")
                if first_text_ms is None and delta.get("content"):
                    first_text_ms = elapsed_ms(committed)
                finish_reason = choice.get("finish_reason") or finish_reason
    if first_text_ms is None:
        raise RuntimeError("Request completed without a text delta")
    result = {
        "workload": workload,
        "request_id": request_id,
        "historical_turns": turns,
        "clips": len(payload["audios"]),
        "input_audio_s": round(duration, 3),
        "full_upload_and_ready_ms": upload_ms,
        "first_text_packet_after_commit_ms": first_text_ms,
        "done_after_commit_ms": done_ms,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": finish_reason,
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


async def run(args):
    case = json.loads((args.fixture_dir / "case50.json").read_text(encoding="utf-8"))
    continuation = "audio-context-continuation-" + uuid.uuid4().hex
    runs = [
        ("fresh_1", 50, uuid.uuid4().hex, 0.966),
        ("fresh_2", 50, uuid.uuid4().hex, 0.978),
        ("fresh_3", 50, uuid.uuid4().hex, 0.990),
        ("one_turn_before", 49, continuation, 1.0),
        ("same_session_next_turn", 50, continuation, 1.0),
    ]
    results = []
    for workload, turns, namespace, gain in runs:
        payload, duration = build_payload(args.fixture_dir, case, turns, namespace, gain, args.model)
        results.append(await probe(args.endpoint, args.timeout, payload, duration, workload, turns))
    values = [row["first_text_packet_after_commit_ms"] for row in results[:3]]
    report = {
        "results": results,
        "fresh_50_first_text_ms": {
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        },
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="ws:// or wss:// worker endpoint")
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reply-audio-context-results.json"))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--timeout", type=float, default=35, help="Seconds allowed per receive")
    asyncio.run(run(parser.parse_args()))
