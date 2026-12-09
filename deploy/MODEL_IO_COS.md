# Omni model I/O archive

Event, Router, Reply and Action enqueue their exact model request and terminal
model output into a bounded in-process queue. A daemon writer serializes them to
a local NVMe spool; no inference coroutine performs filesystem or COS I/O.

Run one uploader sidecar against the shared spool:

```bash
python -m sglang_omni.serve.model_io.uploader \
  --root /var/lib/sglang-omni/model-io \
  --credentials-file /run/secrets/omni-cos.json
```

The credential file is supplied by the deployment secret manager and has this
shape: `{"secret_id":"...","secret_key":"...","token":"optional"}`.
The uploader image must install `model-io-uploader-requirements.in`; the
model-worker image does not need the COS SDK.

The COS layout is intentionally shallow for console lookup:
`omni/{root_session_id}/YYYY-MM-DD/`.
All stages in a session share that directory. Each invocation is a flat set of
`{stage}__{turn_id}__{request_id}__{invocation_id}.input.json`,
`.output.json`, `.manifest.json`, and optional `.media.*` objects. The local spool keeps the more explicit
`dt=/root=/turn=/request=/invocation=` hierarchy for recovery and pruning.
The manifest owns the archive schema version, so the COS prefix does not repeat it.
The directory date defaults to `Asia/Shanghai`; exact manifest timestamps remain
timezone-aware UTC values.
Payload objects are uploaded first with AES256 server-side encryption and
`manifest.json` is uploaded last as the commit marker. Local `.cos-uploaded.json`
and `.cos-retry.json` files provide idempotency, retention and exponential retry.

COS outages, queue exhaustion and local byte-cap exhaustion fail open for the
model call. The writer reconciles the shared spool every five seconds, tracks
its own committed bytes between scans, and refreshes the measurement before
admitting a write near the byte cap. A capped writer rechecks within the same
five-second interval while it has pending records.

Set the same `SGLANG_OMNI_MODEL_IO_MAX_BYTES` on the writer and uploader
(default 8 GiB). At 85% of that limit, the uploader removes the oldest local
copies with verified COS upload receipts until usage falls to 70% or no eligible
copies remain. The normal age-based retention still applies. Capacity pruning
keeps pending uploads and unfinished bundles in the spool and does not delete COS
objects. A value of zero disables the byte cap and capacity pruning.

CLS retains metadata-only `artifact.archive.*` and `artifact.upload.*` receipts
and a correlated inference result. The local trace keeps the six model-call
stages. Reply's CLS prompt exception records the redacted system prompts and
recognized controls before audio slots on every realtime model request.
COS holds the complete model I/O, including deltas sent before a Reply stream
was cancelled.
