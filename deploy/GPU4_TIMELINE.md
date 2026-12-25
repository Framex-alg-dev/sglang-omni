# GPU4 timeline service

GPU4 runs one standalone Qwen3-Omni timeline pipeline on port 18008. Its
continuous audio/video windows are intentionally isolated from classifier,
Brain, action and reply inference.

## Event 1115 on Timeline v3

For a dedicated Event 1115 FP8 worker, use
[`config_gpu4_timeline_1115.example.yaml`](config_gpu4_timeline_1115.example.yaml)
as the `--config` file. Mount the matching model at `/model` or set
`model_path` to its local directory. Keep the release manifest, prompt and
credentials for that model. The tested settings use
`SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL=direct-1115-v1`, a 10,000 ms window and
`SGLANG_OMNI_TIMELINE_INFERENCE_INTERVAL_MS=500`.

In this pipeline, preprocessing, Thinker and decoding run in the same process.
Thinker resets the PyTorch intra-op thread count during startup. The decode
factory runs afterwards, so `runtime_overrides.decode.cpu_num_threads`
also sets the CPU budget for video preprocessing. This profile uses eight
threads per operation in each worker and keeps Thinker's request limit at one.

Size the thread pool against available CPU cores across all replicas. Check
the startup log for `CPU intra-op threads after decoder initialization`, then
measure per-session latency and skipped windows with overlapping streams.
Remove the `decode` override to restore the previous thread policy. Other
profiles and the systemd unit keep their existing settings.

### Optional first-window warmup

Set `SGLANG_OMNI_TIMELINE_WARMUP=1` on a dedicated Timeline worker to prefill
a short private prompt and run the first two audio/video windows against
that prefix before opening the HTTP listener. The default is off. The worker
encodes neutral frames at 2 FPS and aligns the packaged warmup WAV to each
window. The second window includes the first history frame. The worker
discards the results and requests cache release for the temporary session.
Normal sessions still validate and prefill their own Agent prompts.

Allow extra startup time in the readiness probe. The inference timeout
`SGLANG_OMNI_TIMELINE_WARMUP_TIMEOUT_S` covers all three calls. It defaults
to 30 seconds and must be positive and finite. Input preparation and cleanup
are outside this timeout. A failed warmup or cache release prevents the
worker from accepting traffic.
Check for `[TIMELINE_WARMUP] completed` before the server starts. To roll back,
unset the flag and restart the worker.

## Earlier profiles

For the opt-in Partial30 checkpoint-1750 profile with a 1-second cadence, see
[GPU4_TIMELINE_PARTIAL30.md](GPU4_TIMELINE_PARTIAL30.md). Its integration assets
do not automatically change or restart an existing service. The setup below
describes the legacy default profile.

| Capability | Endpoint | Scheduling |
| --- | --- | --- |
| timeline observer | `WS /v1/timeline` | video-driven sliding-window inference every 3 seconds |

Timeline contract v3 treats video as the window clock. A complete synchronized
audio span is attached when available; after a 350 ms grace period, missing,
gapped, or lagging audio produces a pure-image request instead of blocking the
window. The service never synthesizes silence for missing audio.

Install without starting:

1. Copy `config_gpu4_timeline.example.yaml` to `config_gpu4_timeline.yaml`.
2. Copy `gpu4-timeline.env.example` to `gpu4-timeline.env`, replace the token,
   and run `chmod 600`.
3. Generate and configure the immutable timeline model release manifest.
4. Install `sglang-omni-gpu4-timeline.service` as a systemd unit.
5. Verify physical GPU4 is free and port 18008 is unused before starting.
