# Reply Omni FP8 音频上下文

这套配置按隔离的 Qwen3-Omni Reply FP8 Worker 整理。请求可以在用户和助手历史中传入音频，回复使用 `modalities: ["text"]` 流式返回文本。单卡配置沿用实测服务的并发数、16,384 token 上限和显存预算。源码基线为 `ab9f01d143d79d18a1aa8e65377df7a8019f93ed`，此分支包含部署时用到的 `encoder_prefetch_done` placement 补丁。

## 启动

准备本地 Qwen3-Omni FP8 权重、兼容 NVIDIA GPU 和容器运行时。依赖目录应为与容器 CUDA、Python 匹配的 Python 安装目录，按实测部署挂载到 `/deps`。实测使用本地镜像 `sha256:fe9196e5960d4f851c02aa7371378dae44a91a123c91935887a72284711645ad`，镜像的 SGLang 构建标记为 `85fd90072d1a9f2432842b03588f63b745e524e4`，依赖目录提供 SGLang 0.5.16、Torch 2.11.0 和 Transformers 5.12.1。

```bash
FP8_MODEL_DIR=/path/to/qwen3-omni-fp8 \
SGLANG_DEPS_DIR=/path/to/prepared-python-deps \
SGLANG_IMAGE=your-local-sglang-image:tag \
GPU_DEVICE=0 \
./deploy/reply-omni-fp8-audio-context/serve.sh
```

把示例中的 `your-local-sglang-image:tag` 换成本机已加载的镜像 ID 或标签。默认绑定 `127.0.0.1:19208`，可通过 `BIND_HOST`、`PORT`、`CONTAINER_NAME` 和 `STATE_DIR` 指定独立实例的参数。权重和依赖均只读挂载。

```bash
curl --fail http://127.0.0.1:19208/v1/models
```

## 50 轮压测

在仓库根目录执行。音频可用 Linux 的 `espeak-ng` 或 macOS 自带的 `say` 合成。macOS 需要安装 `Eddy (中文（中国大陆）)` 和 `Tingting` 两个语音。

```bash
python3 -m pip install -r benchmarks/reply_audio_context/requirements.txt
fixture_dir=$(mktemp -d)
python3 benchmarks/reply_audio_context/fixture.py "$fixture_dir"
python3 benchmarks/reply_audio_context/bench.py \
  --fixture-dir "$fixture_dir" \
  --endpoint ws://127.0.0.1:19208/v1/chat/completions/realtime \
  --output reply-audio-context-results.json
```

50 轮为 50 对用户与助手原音，再加本轮用户输入，共 101 段、299.235 秒。脚本测三个独立会话，再在同一会话命名空间依次提交 49 轮和 50 轮两个完整前缀，输出提交后首个带文本的包、提交后整段完成时间和 token 数。音频上传到 `request.ready` 的耗时单独记录。每次生成上限为 48 token。

实测沿用同样的音频长度与计时方式。仓库里的合成用例使用简短的测试提示词，token 数和输出长度会随提示词及语音引擎变化。 [12 月 4 日实测对比和逐次数据](../../benchmarks/reply_audio_context/reference-20261204.md)
