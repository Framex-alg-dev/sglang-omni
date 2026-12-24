"""Router v7 frontend with an explicitly configured decision backend."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from types import SimpleNamespace

import httpx
import uvicorn

from sglang_omni.serve.task_classification.client_model import (
    SglangClientTaskClassificationModel,
)
from sglang_omni.serve.task_classification.pipeline import (
    TaskClassificationPipeline,
)
from sglang_omni.serve.task_classification.service import (
    create_task_classification_app,
)
from sglang_omni.utils.framex_service_logs import (
    configure_service_logging,
    current_service_log_context,
)


class ExistingDecisionGPU:
    """Submit classifier requests to the configured decision model."""

    def __init__(self, url: str, token: str) -> None:
        self.url = url
        self.token = token
        self._client = httpx.AsyncClient(
            timeout=45,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=16, keepalive_expiry=3),
        )

    async def aclose(self):
        await self._client.aclose()

    async def completion(self, request, *, request_id, audio_format="wav"):
        del audio_format
        sampling = asdict(request.sampling)
        if sampling.get("regex"):
            raise ValueError("the shared decision backend supports Router v1.0 only")
        body = {
            "request_id": request_id,
            "model": request.model,
            "messages": [asdict(message) for message in request.messages],
            "max_tokens": request.max_tokens,
            "modalities": ["text"],
            "stream": False,
        }
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "stop",
            "seed",
        ):
            if sampling.get(key) is not None:
                body[key] = sampling[key]
        for key in ("audios", "images"):
            if request.metadata.get(key):
                body[key] = request.metadata[key]

        context = current_service_log_context()
        headers = {
            "Authorization": "Bearer " + self.token,
            "X-Request-Id": context.request_id or request_id,
        }
        if context.root_session_id:
            headers["X-Root-Session-Id"] = context.root_session_id
        if context.turn_id:
            headers["X-Turn-Id"] = context.turn_id
        # Build a fresh request so pooled connections never carry another
        # turn's cookies or trace headers. No automatic replay of a POST.
        result = await self._client.send(
            httpx.Request("POST", self.url, json=body, headers=headers)
        )
        result.raise_for_status()
        return SimpleNamespace(text=result.json()["choices"][0]["message"]["content"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--brain-url", required=True)
    args = parser.parse_args()
    decision_client = ExistingDecisionGPU(
        args.brain_url, os.environ["SGLANG_OMNI_TASK_BRAIN_TOKEN"]
    )
    configure_service_logging(
        "omni-reply-worker",
        version=os.environ.get("SGLANG_OMNI_VERSION", "42110-router-lineage"),
    )
    model = SglangClientTaskClassificationModel(
        decision_client,
        model_id="qwen3-omni-gpu3-task-decision",
        model_version="omni-turn-router-v1.0",
    )
    app = create_task_classification_app(
        TaskClassificationPipeline(model),
        decision_url=decision_client.url,
        token=os.environ["SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN"],
    )
    app.router.add_event_handler("shutdown", decision_client.aclose)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
