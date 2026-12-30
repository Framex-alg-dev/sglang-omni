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

## Optional prefill CUDA graphs

On a dedicated `SGLANG_OMNI_SERVICE_ROLE=action-decision` worker using
the settings above, set `SGLANG_OMNI_ACTION_PREFILL_GRAPH=1` before model
initialization. Use two model slots for this mode. The following settings
under `runtime_overrides.thinker.server_args_overrides` cover the eight
total extension lengths in the R14 short-text replay on SGLang 0.5.16.

```yaml
chunked_prefill_size: 8192
max_running_requests: 2
disable_radix_cache: false
cuda_graph_backend_prefill: full
cuda_graph_bs_prefill: [119, 121, 123, 125, 127, 129, 131, 133]
```

The full graph captures the inner text model. The outer wrapper supplies
each batch's live text embeddings to SGLang at replay and selects the same
three-axis rotary positions during capture as in eager mode. Skipping the
embedding step can produce invalid codes or trigger prefix completion.

The fast path checks both rows' verified prefix boundaries, identity,
order and cache hits. It requires an exact token bucket and two full-graph
request slots. Single rows, partial prefixes, mixed decisions, media and
other lengths keep the ordinary embedding path. Recheck bucket coverage,
token IDs, prefix completions, output codes and memory after changing the
prompt, catalog, model or runtime. Use a diagnostic run to confirm actual
graph hits before comparing latency with instrumentation disabled.

### Optional single-row replay for a new session

A new R14 session starts with one row per channel. If the complete public
prefix is already in the scoped cache, the worker can replay just the
remaining text for that row. This preserves the single-row batch shape
and leaves the scheduler's seen keys and the KV access rules unchanged.

In addition to the two-slot configuration above, set
`SGLANG_OMNI_ACTION_SINGLE_PREFILL_GRAPH=1` before startup. The following
list replaces `cuda_graph_bs_prefill` for the short-text replay. The first
16 sizes cover the observed Body and Expression suffixes for new sessions.
The remaining eight cover warm pairs.

```yaml
cuda_graph_bs_prefill: [88, 89, 90, 91, 92, 93, 94, 95, 97, 98, 99, 100, 101, 102, 103, 104, 119, 121, 123, 125, 127, 129, 131, 133]
```

The cached length must equal the verified public prefix boundary. A new
snapshot still requires processing its public prefix. Partial hits, longer
private hits, intermediate chunks and media keep the regular single-row
path. Both modes use the same bucket list, so recheck coverage and outputs
for both shapes when changing it. Extra buckets cost memory and capture
time. Measure startup through the first usable response separately.

To keep only warm-pair replay, unset the single-row flag and restore the
eight original sizes. To disable all prefill replay, unset both graph
flags and remove both prefill graph settings from the YAML. Restart the
worker after either change.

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
