#!/usr/bin/env bash
set -euo pipefail

deploy_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$deploy_dir/../.." && pwd -P)
: "${FP8_MODEL_DIR:?Set FP8_MODEL_DIR to the local Qwen3-Omni FP8 model directory}"
: "${SGLANG_DEPS_DIR:?Set SGLANG_DEPS_DIR to the prepared SGLang Python dependency tree}"
: "${SGLANG_IMAGE:?Set SGLANG_IMAGE to the local, compatible SGLang container image}"

model_dir=$(cd -- "$FP8_MODEL_DIR" && pwd -P)
deps_dir=$(cd -- "$SGLANG_DEPS_DIR" && pwd -P)
model_name=qwen3-omni-reply-audio-fp8
container_name=${CONTAINER_NAME:-reply-omni-fp8-audio-context}
state_dir=${STATE_DIR:-"${XDG_STATE_HOME:-$HOME/.local/state}/$container_name"}
mkdir -p -- "$state_dir/cache" "$state_dir/logs"
state_dir=$(cd -- "$state_dir" && pwd -P)

exec docker run -d --pull never --name "$container_name" \
  --restart unless-stopped --network host --init --gpus "device=${GPU_DEVICE:-0}" \
  --shm-size=8g --log-opt max-size=50m --log-opt max-file=3 \
  -v "$model_dir:/model:ro" -v "$deploy_dir/audio-reply.yaml:/state/reply.yaml:ro" \
  -v "$repo_dir:/runtime:ro" -v "$deps_dir:/deps:ro" \
  -v "$state_dir/cache:/cache" -v "$state_dir/logs:/var/log/framex" \
  -e "OMNI_DEV_VOICE_RULES=${OMNI_DEV_VOICE_RULES:-0}" \
  -e HOME=/cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 -e XDG_CACHE_HOME=/cache \
  -e TRITON_CACHE_DIR=/cache/triton -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
  -e SGLANG_CACHE_DIR=/cache/sglang -e CUDA_CACHE_PATH=/cache/cuda \
  -e SGLANG_OMNI_QWEN3_CHAT_TEMPLATE_MODEL=/model -e SGLANG_OMNI_SCOPED_RADIX_CACHE=1 \
  -e SGLANG_OMNI_STRICT_PORT=1 -e SGLANG_OMNI_SERVICE_ROLE=reply \
  -e SGLANG_OMNI_ACTION_WARMUP=1 -e SGLANG_OMNI_ACTION_WARMUP_TIMEOUT_S=60 \
  -e SGLANG_OMNI_VISION_ATTENTION_BACKEND=sdpa -e SGLANG_OMNI_GPU_RUNTIME_RESERVE_GIB=1.0 \
  -e SGLANG_OMNI_REALTIME_LOG_DIR=/var/log/framex \
  -e SGLANG_OMNI_VERSION=30e8226ff9f69fe7b72ba22214d4cbc6efcff0f1 \
  -e "SGLANG_OMNI_MODEL_VERSION=$model_name" \
  --entrypoint /bin/bash "$SGLANG_IMAGE" -ec '
    # The Blackwell installer updates SGLang JSON files in this container.
    overlay=/tmp/reply-sglang-deps
    mkdir -p "$overlay/sglang"
    cp -a /deps/sglang/. "$overlay/sglang/"
    export PYTHONPATH="/runtime:$overlay:/deps:/deps/nvidia_cutlass_dsl/dsl_packages"
    exec /usr/bin/python -m sglang_omni.cli serve "$@"
  ' reply-omni --config /state/reply.yaml --model-name "$model_name" \
  --host "${BIND_HOST:-127.0.0.1}" --port "${PORT:-19208}" --log-level info
