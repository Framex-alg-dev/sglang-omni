# Native workload counters

The inference gateway, timeline detector and task classifier add a `monitor`
object to `GET /health`. Existing authentication, health fields, readiness
routes and inference messages are unchanged. Reading the snapshot does not
start a job, consume a result or extend a session.

| Service | workload_kind | active | pending |
| --- | --- | --- | --- |
| Gateway | `gateway_request` | Unfinished stage and speech tasks across all sockets, including speculation | 0 |
| Event | `window_task` | Windows from dequeue through output publication or cleanup | Windows in the model queues |
| Router | `classification_request` | Calls to classify via HTTP, WS or prompt debugging | 0 |

The gateway and router have no separate local admission queue. Waiting for
an upstream result counts as active. Gateway `active_stages` and
`active_speech` sum to `active`. `connections` counts accepted WebSockets
separately. A reservation, health probe or idle connection creates no task.
`last_finished_at` is null until a task finishes, including failure or cancellation.
A closing socket can have work in cancellation cleanup.

For schema `framex.runtime.v1`, `observed_at` and `last_finished_at` are Unix
milliseconds. Any active or pending work gives `busy`. Otherwise prefix warmup
gives `loading`, and a complete zero count gives `idle`. If an event model
cannot provide a snapshot or cleanup fails, `monitor` is null. Missing, stale
or contradictory observations cannot establish idleness.

Counters cover one application process. Use one process per monitored endpoint
or aggregate all worker snapshots before reporting totals. Counts across
services can describe the same request. They measure work, not GPU utilization
or unique sessions. The response has no request IDs or session contents and
sets `sessions_complete` to false. Never use these counters alone to authorize
a restart.
