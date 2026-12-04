"""Measure the 50-turn Reply path and capture text for CPU-cache A/B checks."""

import argparse
import asyncio
import json
from pathlib import Path
import time
import uuid

import websockets

from bench import MODEL_NAME, build_payload


async def probe(endpoint, payload, label, timeout):
    request_id = f"cpu-cache-{label}-{uuid.uuid4().hex[:12]}"
    start = {
        "type": "request.start",
        "contract_version": 2,
        "request_id": request_id,
        "payload": payload,
    }
    async with websockets.connect(
        endpoint, compression=None, max_size=4 << 20, open_timeout=10
    ) as ws:
        started = time.perf_counter()
        await ws.send(json.dumps(start))
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout))
        if ready.get("type") != "request.ready":
            raise RuntimeError(f"request.ready expected: {str(ready)[:400]}")
        ready_ms = (time.perf_counter() - started) * 1000
        await ws.send(json.dumps({"type": "request.commit", "request_id": request_id}))
        committed = time.perf_counter()
        first_ms = None
        text_parts = []
        usage = {}
        while True:
            frame = json.loads(await asyncio.wait_for(ws.recv(), timeout))
            if frame.get("type") in ("error", "response.failed"):
                raise RuntimeError(str(frame)[:500])
            if frame.get("type") == "response.completed":
                done_ms = (time.perf_counter() - committed) * 1000
                break
            if frame.get("type") != "response.delta":
                continue
            response = frame.get("response") or {}
            usage = response.get("usage") or usage
            for choice in response.get("choices") or []:
                content = (choice.get("delta") or {}).get("content")
                if content:
                    if first_ms is None:
                        first_ms = (time.perf_counter() - committed) * 1000
                    text_parts.append(content)
        if first_ms is None:
            raise RuntimeError("No text response")
    row = {
        "label": label,
        "ready_ms": round(ready_ms, 1),
        "first_text_ms": round(first_ms, 1),
        "done_ms": round(done_ms, 1),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "text": "".join(text_parts),
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


async def run(args):
    case = json.loads((args.fixture_dir / "case50.json").read_text())
    seed_case = {**case, "current_audio": case["history_audio"][98]}
    rows = []

    async def send(case_data, turns, gain, session, label, greedy=False):
        payload, _ = build_payload(
            args.fixture_dir, case_data, turns, session, gain, args.model
        )
        if greedy:
            payload.update(temperature=0, top_p=1, top_k=1)
        rows.append(await probe(args.endpoint, payload, label, args.timeout))

    await send(case, 50, 0.952, uuid.uuid4().hex, "warmup")
    for trial, gain in enumerate((0.963, 0.977, 0.991), 1):
        session = uuid.uuid4().hex
        await send(case, 50, gain, uuid.uuid4().hex, f"fresh50_{trial}")
        await send(seed_case, 49, gain, session, f"seed49_{trial}")
        await send(case, 50, gain, session, f"append50_{trial}")
        await send(case, 50, gain, session, f"repeat50_{trial}")
    quality_session = uuid.uuid4().hex
    await send(seed_case, 49, 1.0, quality_session, "quality_seed49", greedy=True)
    await send(case, 50, 1.0, quality_session, "quality_append50", greedy=True)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--timeout", type=float, default=60)
    asyncio.run(run(parser.parse_args()))
