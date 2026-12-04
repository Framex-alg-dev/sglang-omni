# Reply Omni FP8 音频上下文

部署基线为 `dev/genesis2.0@30e8226ff9f69fe7b72ba22214d4cbc6efcff0f1`，此分支已包含该版本的运行源码和 RTX PRO 5000 Blackwell 调优文件。Reply Worker 用单卡和 FP8 权重，历史接受文本或原音，并流式输出文本。运行角色为 `reply`，prefill chunk 为 8192，并发上限为 4，启用会话级 Radix Cache。实测的 decode CUDA Graph 开启，prefill CUDA Graph 关闭。

同一 `session_instance_id` 的请求若持续在 `audios` 末尾追加音频，音频编码阶段会复用缓存中的最长相同前缀，只编码新增片段；Thinker 为每段原音生成稳定的缓存占位身份，使旧音频的 KV 前缀继续匹配。

编码缓存保存在内存中，默认 60 秒过期；缓存缺失、音频列表变化或音频与处理器输出无法逐段对应时，自动回退完整编码。CPU 预处理另按会话缓存已解码波形和整批音频特征前缀，最多保留 15 分钟；追加请求只解码、提取新增音频，最长音频改变填充长度时重新提取特征。可用 `SGLANG_OMNI_CPU_AUDIO_CACHE=0` 关闭该缓存。调用方仍需传入完整 history。

## 启动

准备本地 Qwen3-Omni FP8 权重、NVIDIA 容器运行时和与容器匹配的 Python 依赖目录。实测镜像为 `sha256:fe9196e5960d4f851c02aa7371378dae44a91a123c91935887a72284711645ad`，依赖提供 SGLang 0.5.16、Torch 2.11.0 和 Transformers 5.12.1。启动器在容器内复制一份 SGLang Python 包供 Blackwell 调优文件安装，宿主机模型和依赖以只读方式挂载。

```bash
FP8_MODEL_DIR=/path/to/qwen3-omni-fp8 \
SGLANG_DEPS_DIR=/path/to/prepared-python-deps \
SGLANG_IMAGE=your-local-sglang-image:tag \
GPU_DEVICE=0 \
./deploy/reply-omni-fp8-audio-context/serve.sh
```

默认监听 `127.0.0.1:19208`。可以通过 `BIND_HOST`、`PORT`、`CONTAINER_NAME` 和 `STATE_DIR` 为候选实例指定独立参数。端口就绪后确认模型可用。

```bash
curl --fail http://127.0.0.1:19208/v1/models
```

## 压测

公开压测包自带合成 WAV、通用测试提示词、成对比较和缓存测试脚本。也可用仓库的 `fixture.py` 通过 Linux `espeak-ng` 或 macOS `say` 生成同长度的用例。通用提示词的输入 token 数和耗时可能有别于内部实测。 [公开压测包](../../benchmarks/reply_audio_context/reply-omni-fp8-public-benchmark-20261204.zip) · [首包对比表](../../benchmarks/reply_audio_context/reference-20261204.md)

```bash
python3 -m pip install -r benchmarks/reply_audio_context/requirements.txt
fixture_dir=$(mktemp -d)
python3 benchmarks/reply_audio_context/fixture.py "$fixture_dir"
python3 benchmarks/reply_audio_context/run.py \
  --fixture-dir "$fixture_dir" --suite all \
  --endpoint ws://127.0.0.1:19208/v1/chat/completions/realtime \
  --output reply-audio-context-results.json
```
