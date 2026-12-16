# Inference route reporting

Gateway `GET /ready` and `GET /health` include a `routes` object with
`schema = framex.routes.v1` and `targets` keyed by `classifier`, `brain`, `reply`,
`body`, and `expression`. Each value is lowercase hex SHA-256 of UTF-8
`lowercase_hostname:effective_port`. Strip brackets from IPv6 and use 80 or 443
for an implicit port. Use these fingerprints only for diagnostics and never
for authentication. The report carries no URLs, headers, media, request IDs
or per-session state.

Gateway stages use the WebSocket URI parser and the Router decision endpoint
uses the HTTP client URL parser. An invalid address yields null for that target
only. Other targets and probe status remain unchanged. The report accepts long
query strings within client limits and excludes them from the fingerprint.

The authenticated Router health endpoint additionally reports `decision` when
the CPU frontend supplies its remote model URL. An embedded classifier does not
advertise a remote dependency. Update both the frontend script and the Python
package together. Leave the existing deployment arguments and tokens unchanged.

The monitor matches these identifiers to its registered inventory by service
role. Loopback can only match on the reporting machine in host network mode.
This reports loaded configuration, not observed traffic or downstream health.
Old clients may ignore the field. Workload accounting is independent.
