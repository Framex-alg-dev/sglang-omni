# Stable Body and Expression batching for R14 Action

Use this opt-in mode on dedicated R14 Action workers. On FP8, changing
the other rows in a prefill batch can change the winning action code.
This mode keeps one decision point together and separates decisions from
different sessions. It trades some throughput for more repeatable outputs.

## Configuration

Use TP=1, a scoped radix cache, page size 1 and a chunked prefill size of
8192. Keep the model, catalog, prompt bundle and preprocessing identical
across workers. Set the following on **every** Action worker before startup.

```sh
export SGLANG_OMNI_SCOPED_RADIX_CACHE=1
export SGLANG_OMNI_ACTION_WARMUP=1
export SGLANG_OMNI_WARM_ACTION_BATCH=1
export SGLANG_OMNI_ACTION_STABLE_PAIRS=1
export SGLANG_OMNI_ACTION_SCORE_MAX_INFLIGHT=4
```

The API limit of four lets both channels of two concurrent sessions reach
the scheduler. The model accepts a maximum of two requests per stable
decision. Set `runtime_overrides.thinker.server_args_overrides.max_running_requests`
to 2, or use the [four-slot example](../../deploy/config_action_r14_dual.example.yaml)
on dual-session workers with weights mounted at `/model`. Leave
`SGLANG_OMNI_ACTION_GROUPING` unset. Stable pairs take precedence over that
legacy policy. The experimental `SGLANG_OMNI_ACTION_BATCH_FOUR` flag has
been retired.

## Scheduling

- A fresh session, channel, R14 scope or system token fingerprint triggers
  individual prefill. With a cold cache, the scheduler splits the verified
  public prefix from the private tail. The fingerprint is a scheduling hint.
  The existing scoped cache still controls KV access and eviction.
- An all-R14 queue waits for the running batch to drain. A chunked R14
  request continues alone. Once both keys are warm, the oldest request
  pairs only with its opposite channel for the same session, turn and
  logical request. Body goes first regardless of arrival order.
- A warm head waits at most 12 ms from enqueue for a missing peer before
  proceeding alone when the worker is free. This window does not limit
  time spent behind work already running. Mixed queues use normal scheduling.

## Limits and rollback

Validate on the intended traffic. Late or missing channels, partial cache
hits, eviction, resource limits and different kernels can change batch
shapes. Do not rely on bitwise equivalence to a previous deployment.
Avoid sharing a worker with long-running generation tasks because the
drain step can increase queueing time.

Compare action codes, candidate IDs, both output tokens and expression
keep/apply decisions across repeated inputs and fresh worker launches.
Measure latency from the first channel send to the receipt of both
responses. Report warmup separately. Validate decision quality using
labeled inputs before rollout.

To roll back, unset `SGLANG_OMNI_ACTION_STABLE_PAIRS`, restore the previous
API and model limits and restart the workers. The original two-slot
configuration uses both limits set to 2 and warm batching enabled.
