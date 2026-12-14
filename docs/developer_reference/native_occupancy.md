# Native workload counters

The inference gateway, timeline detector and task classifier add a `monitor`
object to `GET /health`. Existing authentication, health fields, readiness
routes and inference messages are unchanged. Reading the snapshot does not
start a job, consume a result or extend a session.

| Service | workload_kind | active | pending |
| --- | --- | --- | --- |
| Gateway | `gateway_request` | Unfinished stage and speech tasks across all sockets, including speculation | 0 |
| Event | `window_task` | Windows from dequeue through output publication or cleanup, plus interrupted prefix prefill awaiting cancellation | Windows in the model queues |
| Standalone Router | `classification_request` | Calls to classify via HTTP, WS or prompt debugging | 0 |
| Decision services | `decision_request` | Classifier calls and admitted Brain requests | Brain requests waiting for admission |

In the decision-services deployment, `/classifier/health` and `/brain/health`
read the same process-level counters. `active_classification` and
`active_brain` sum to `active`, and `pending_brain` equals `pending`.

The gateway and classifier have no separate local admission queue. Waiting for
an upstream result counts as active. Gateway `active_stages` and
`active_speech` sum to `active`. `connections` counts accepted WebSockets
separately. A reservation, health probe or idle connection creates no task.
`last_finished_at` is null until a task finishes, including failure or cancellation.
A closing socket can have work in cancellation cleanup.

For schema `framex.runtime.v1`, `observed_at` and `last_finished_at` are Unix
milliseconds. Any active or pending work gives `busy`. Otherwise prefix warmup
gives `loading`, and a complete zero count gives `idle`. The Event monitor is
busy while failed or interrupted inference or prefix prefill awaits confirmation from
the model stages, including in-flight relay transfers and CUDA work on the Qwen3
Omni image and audio encoder streams for that request. If the first
cancellation confirmation fails, Event returns `"monitor": null` and
retries the same request in the background. Reporting resumes after the stages
confirm cleanup for all unresolved requests. Other cleanup failures make the
monitor null for 300 seconds by default. Each such failure restarts the interval.
After it expires, snapshots resume once outstanding cleanups finish and all
remaining models can provide counts. Missing, stale or contradictory
observations cannot establish idleness.

Counters cover one application process. Use one process per monitored endpoint
or aggregate all worker snapshots before reporting totals. Counts across
services can describe the same request. They measure work, not GPU utilization
or unique sessions. The response has no request IDs or session contents and
sets `sessions_complete` to false. Never use these counters alone to authorize
a restart.
