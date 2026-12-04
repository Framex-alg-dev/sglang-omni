"""Replay the 50-turn text, audio, and same-session cache cases."""

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import uuid

from bench import MODEL_NAME, build_payload, probe

GAINS = (.963, .977, .991)
FIRST_TEXT = "first_text_packet_after_commit_ms"


def describe(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    if not values:
        return None
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def summarize(groups):
    return {
        name: {field: describe(rows, field) for field in (FIRST_TEXT, "done_after_commit_ms", "prompt_tokens")}
        for name, rows in groups.items()
    }


async def request(args, case, turns, gain, workload, session=None, text_history=False):
    session = session or uuid.uuid4().hex
    payload, duration = build_payload(args.fixture_dir, case, 0 if text_history else turns, session, gain, args.model)
    if text_history:
        payload["messages"][1:1] = case["history_text"]
    request_id = f"omni-infra-{workload}-{uuid.uuid4().hex[:12]}"
    return await probe(args.endpoint, args.timeout, payload, duration, workload, turns, request_id)


async def paired(args, case):
    groups = {"audio_history": [], "text_history": []}
    for i, gain in enumerate(GAINS, 1):
        order = tuple(groups) if i % 2 else tuple(reversed(groups))
        for mode in order:
            row = await request(args, case, 50, gain, f"{mode}_{i}", text_history=mode == "text_history")
            groups[mode].append(row)
    return {"runs": groups, "summary": summarize(groups)}


async def cache(args, case):
    groups = {mode: [] for mode in ("fresh_50", "seed_49", "continuation_50", "repeat_50")}
    seed = {**case, "current_audio": case["history_audio"][98]}
    for i, gain in enumerate(GAINS, 1):
        session = uuid.uuid4().hex
        cases = (
            ("fresh_50", case, 50, None),
            ("seed_49", seed, 49, session),
            ("continuation_50", case, 50, session),
            ("repeat_50", case, 50, session),
        )
        for mode, data, turns, session_id in cases:
            groups[mode].append(await request(args, data, turns, gain, f"{mode}_{i}", session=session_id))
    return {"runs": groups, "summary": summarize(groups)}


async def main(args):
    case = json.loads((args.fixture_dir / "case50.json").read_text(encoding="utf-8"))
    if len(case["history_text"]) != 100 or len(case["history_audio"]) != 100:
        raise ValueError("The fixture must contain 50 user/assistant pairs.")
    report = {
        "model": args.model,
        "historical_turns": 50,
        "runs_per_mode": len(GAINS),
        "max_output_tokens": 48,
    }
    if not args.skip_warmup:
        report["warmup"] = [
            await request(args, case, 50, .952, "warmup_audio"),
            await request(args, case, 50, .952, "warmup_text", text_history=True),
        ]
    if args.suite in ("paired", "all"):
        report["paired"] = await paired(args, case)
    if args.suite in ("cache", "all"):
        report["cache"] = await cache(args, case)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Worker's complete ws:// or wss:// endpoint")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--suite", choices=("paired", "cache", "all"), default="paired")
    parser.add_argument("--fixture-dir", type=Path, default=Path(__file__).resolve().parent / "fixture")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument("--timeout", type=float, default=60, help="Seconds allowed per receive")
    parser.add_argument("--skip-warmup", action="store_true", help="Use an already-warmed worker")
    asyncio.run(main(parser.parse_args()))
