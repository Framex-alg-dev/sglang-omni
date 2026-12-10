# SPDX-License-Identifier: Apache-2.0
"""Replay the frozen Lily R35 request against one isolated Omni Reply worker."""

import argparse
import asyncio
import gzip
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from websockets.asyncio.client import connect

FIXTURE_SHA256 = "eae33f93127a85c0fea7cc79ab1cb033adb02ca31c85a0fbeb27d7761f59574b"
SEED = 260703
EOS = 151645
NORMAL_FIRST_TOKEN = 104198
FIRST_TOKEN_LOG = re.compile(r"LILY_R35_FIRST_TOKEN (lily-r35-[0-9a-f]+) (\d+)")


def load_fixture(path):
    raw = gzip.decompress(path.read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FIXTURE_SHA256:
        raise ValueError(f"Expected the frozen Lily R35 payload, got SHA-256 {digest}")
    target = json.loads(raw)

    # The preceding round lacks the last assistant/user pair. Move the reply
    # control to its final user message, matching how that round was rendered.
    messages = target["messages"][:-2]
    control = target["messages"][-1]["content"][0]
    last = messages[-1]
    messages[-1] = dict(last, content=[control, *last["content"]])
    audio_count = sum(
        part["type"] == "audio"
        for message in messages
        if isinstance(message["content"], list)
        for part in message["content"]
    )
    previous = dict(target, messages=messages, audios=target["audios"][:audio_count])
    return previous, target


async def replay(url, payload, session, *, max_tokens=None):
    rid = f"lily-r35-{uuid.uuid4().hex}"
    params = dict(payload, seed=SEED, session_instance_id=session)
    if max_tokens is not None:
        params["max_tokens"] = max_tokens
    text = ""
    commit_at = first_result_at = finish_reason = None

    async with connect(url, compression=None, max_size=32 << 20) as socket:
        await socket.send(
            json.dumps(
                {
                    "type": "request.start",
                    "contract_version": 2,
                    "request_id": rid,
                    "payload": params,
                }
            )
        )
        while True:
            raw = await asyncio.wait_for(socket.recv(), timeout=90)
            received_at = time.perf_counter()
            event = json.loads(raw)
            kind = event["type"]
            if kind == "request.ready":
                commit_at = time.perf_counter()
                await socket.send(
                    json.dumps({"type": "request.commit", "request_id": rid})
                )
            elif kind == "response.delta":
                for choice in event["response"].get("choices", []):
                    content = (choice.get("delta") or {}).get("content") or ""
                    finish_reason = choice.get("finish_reason") or finish_reason
                    if first_result_at is None and (content or finish_reason):
                        first_result_at = received_at
                    text += content
            elif kind == "response.completed":
                break
            elif kind in {"error", "response.cancelled", "response.failed"}:
                raise RuntimeError(f"{rid}: received {kind}")

    if commit_at is None or first_result_at is None or finish_reason is None:
        raise RuntimeError(f"{rid}: incomplete response")
    return {
        "request_id": rid,
        "first_result_ms": round((first_result_at - commit_at) * 1000, 3),
        "finish_reason": finish_reason,
        "visible_chars": len(text.strip()),
    }


def read_trace(log_dir, worker_log, request_ids):
    tokens = {}
    with worker_log.open() as stream:
        for line in stream:
            match = FIRST_TOKEN_LOG.search(line)
            if match and match[1] in request_ids:
                tokens[match[1]] = int(match[2])

    cached = {}
    for path in log_dir.rglob("performance_api*.jsonl"):
        with path.open() as stream:
            for line in stream:
                if "gpu_physical_batch_selected" not in line or "lily-r35-" not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    # The worker may be appending the last line.
                    continue
                for member in event.get("members", []):
                    rid = member["request_id"]
                    if rid in request_ids and rid not in cached:
                        cached[rid] = member["cached_tokens"]
    return tokens, cached


async def attach_trace(args, rows):
    request_ids = {row["request_id"] for row in rows}
    deadline = time.monotonic() + 10
    while True:
        tokens, cached = read_trace(args.log_dir, args.worker_log, request_ids)
        missing_tokens = request_ids - tokens.keys()
        missing_cache = request_ids - cached.keys()
        if not missing_tokens and not missing_cache:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Missing worker token probe for {sorted(missing_tokens)}; "
                f"missing GPU prefill records for {sorted(missing_cache)}"
            )
        await asyncio.sleep(0.2)
    for row in rows:
        rid = row["request_id"]
        row.update(first_token_id=tokens[rid], cached_tokens=cached[rid])


async def main(args):
    previous, target = load_fixture(args.fixture)
    url = f"ws://127.0.0.1:{args.port}/v1/chat/completions/realtime"
    cross = (5590, EOS, 0) if args.mode == "baseline" else (0, NORMAL_FIRST_TOKEN, 23)
    expected = {
        "cross-turn": cross,
        "cold": (0, NORMAL_FIRST_TOKEN, 23),
        "exact-replay": (5858, NORMAL_FIRST_TOKEN, 23),
    }
    for run in range(1, args.runs + 1):
        rolling = uuid.uuid4().hex
        cold = uuid.uuid4().hex
        await replay(url, previous, rolling, max_tokens=1)
        rows = []
        for arm, session in (
            ("cross-turn", rolling),
            ("cold", cold),
            ("exact-replay", cold),
        ):
            row = await replay(url, target, session)
            rows.append(dict(run=run, mode=args.mode, arm=arm, **row))
        await attach_trace(args, rows)
        mismatches = []
        for row in rows:
            print(json.dumps(row), flush=True)
            found = (row["cached_tokens"], row["first_token_id"], row["visible_chars"])
            want = expected[row["arm"]]
            if found != want:
                mismatches.append(f"{row['arm']}: got {found}, expected {want}")
        if mismatches:
            raise RuntimeError(
                "R35 result mismatch (cache, first token, visible chars): "
                + "; ".join(mismatches)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", type=Path, required=True, help="Frozen R35.json.gz"
    )
    parser.add_argument(
        "--worker-log", type=Path, required=True, help="Worker stdout/stderr log"
    )
    parser.add_argument(
        "--log-dir", type=Path, required=True, help="Worker's structured log root"
    )
    parser.add_argument("--port", type=int, default=19365)
    parser.add_argument(
        "--mode", choices=("baseline", "exact-prompt"), default="baseline"
    )
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if not args.worker_log.is_file() or not args.log_dir.is_dir():
        parser.error(
            "--worker-log and --log-dir must point to the isolated worker's logs"
        )
    asyncio.run(main(args))
