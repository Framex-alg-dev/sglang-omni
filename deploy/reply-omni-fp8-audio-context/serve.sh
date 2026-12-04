#!/usr/bin/env bash
set -euo pipefail

deploy_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(cd -- "$deploy_dir/../.." && pwd -P)
: "${FP8_MODEL_DIR:?Set FP8_MODEL_DIR to the local Qwen3-Omni FP8 model directory}"
: "${SGLANG_DEPS_DIR:?Set SGLANG_DEPS_DIR to the prepared SGLang Python dependency tree}"
: "${SGLANG_IMAGE:?Set SGLANG_IMAGE to the local, compatible SGLang container image}"

model_dir=$(cd -- "$FP8_MODEL_DIR" && pwd -P)
deps_dir=$(cd -- "$SGLANG_DEPS_DIR" && pwd -P)
state_dir=${STATE_DIR:-"${XDG_STATE_HOME:-$HOME/.local/state}/reply-omni-fp8-audio-context"}
mkdir -p -- "$state_dir/cache" "$state_dir/logs"
state_dir=$(cd -- "$state_dir" && pwd -P)
model_name=qwen3-omni-reply-audio-fp8

exec docker run -d --pull never --name "${CONTAINER_NAME:-reply-omni-fp8-audio-context}" \
  --restart unless-stopped --network host --init --gpus "device=${GPU_DEVICE:-0}" \
  --shm-size=8g --log-opt max-size=50m --log-opt max-file=3 \
  -v "$model_dir:/model:ro" -v "$deploy_dir/audio-reply.yaml:/debug/reply.yaml:ro" \
  -v "$repo_dir:/runtime:ro" -v "$deps_dir:/deps:ro" \
  -v "$state_dir/cache:/cache" -v "$state_dir/logs:/var/log/framex" \
  -e PYTHONPATH=/runtime:/deps:/deps/nvidia_cutlass_dsl/dsl_packages \
  -e HOME=/cache -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e FLASHINFER_DISABLE_VERSION_CHECK=1 -e XDG_CACHE_HOME=/cache \
  -e TRITON_CACHE_DIR=/cache/triton -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor \
  -e SGLANG_CACHE_DIR=/cache/sglang -e CUDA_CACHE_PATH=/cache/cuda \
  -e SGLANG_OMNI_QWEN3_CHAT_TEMPLATE_MODEL=/model -e SGLANG_OMNI_SCOPED_RADIX_CACHE=1 \
  -e SGLANG_OMNI_STRICT_PORT=1 -e "SGLANG_OMNI_MODEL_VERSION=$model_name" \
  --entrypoint /usr/bin/python "$SGLANG_IMAGE" -m sglang_omni.cli serve \
  --config /debug/reply.yaml --model-name "$model_name" \
  --host "${BIND_HOST:-127.0.0.1}" --port "${PORT:-19208}" --log-level info
