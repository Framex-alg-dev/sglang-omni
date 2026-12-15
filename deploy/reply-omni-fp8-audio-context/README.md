# Reply Omni FP8 音频上下文

部署基线为 `dev/genesis2.0@30e8226ff9f69fe7b72ba22214d4cbc6efcff0f1`，此分支已包含该版本的运行源码和 RTX PRO 5000 Blackwell 调优文件。Reply Worker 用单卡和 FP8 权重，历史接受文本或原音，并流式输出文本。运行角色为 `reply`，prefill chunk 为 8192，并发上限为 4，启用会话级 Radix Cache。实测的 decode CUDA Graph 开启，prefill CUDA Graph 关闭。

开启 CPU 音频缓存、无视频且使用内嵌 `data:audio/` 录音时，同一 `session_instance_id` 的请求若持续在 `audios` 末尾追加音频，音频编码阶段会复用缓存中的最长相同前缀，只编码新增片段；Thinker 为每段原音生成稳定的缓存占位身份，使旧音频的 KV 前缀继续匹配。

编码缓存保存在内存中，默认 60 秒过期；缓存缺失、音频列表变化或音频与处理器输出无法逐段对应时，自动回退完整编码。CPU 预处理另按会话缓存已解码波形和整批音频特征前缀，最多保留 120 秒；追加请求只解码、提取新增音频，最长音频改变填充长度时重新提取特征。可用 `SGLANG_OMNI_CPU_AUDIO_CACHE=0` 关闭该缓存。调用方仍需传入完整 history。

<a id="reply-dev-20261215"></a>

## 007 Dev 空回复优化与连续对话验收（2026-12-15）

### 今天的改动

- 旧版仅识别部分 KV 命中后的首 Token EOS。重试沿用原缓存，复现时 2,253 个输入 Token 中复用了 2,252 个。新版同时识别零命中和完整前缀命中的首 Token EOS。仅对有会话标识、纯文本输出、允许生成多个 Token 且无显式停止或约束的 `committed_reply` 请求重试一次。流式请求已经发出片段时不重放。
- 首次推理沿用原缓存。重试保留会话、完整历史和音频特征，构造请求后为解码器分配独立的 KV 缓存键，不清空其他会话。客户端请求 ID 保持不变。重试仍可能为空，没有强制生成或固定兜底文案。
- 007 Dev 沿用 12 月 14 日启用的中英文语音提示。今天补充了重试时对分段系统消息的语言识别，并提示模型遇到未知规则时咨询工作人员。提示仅加入本次用户音频消息。启动脚本默认关闭提示，复现 Dev 时设置 `OMNI_DEV_VOICE_RULES=1`，请求传入 `runtime_prompt_language`（`zh`、`zh-CN`、`en` 或 `en-US`）。关闭提示仍保留首 Token EOS 隔离重试。008 Beta 未变更。

### 回放结果

| 合成音频测试 | 结果 |
|---|---|
| 24 次定向回放 | 空回复从 4 次降到 0 次。新版 6 次重试均命中 0 个 KV Token，均返回文本 |
| 60 次常规回放 | 与前一天同脚本的 60 条文本逐条一致。20 次第 40 轮追加请求的首字 / 流结束 P50 从 137 / 231 ms 变为 126 / 224 ms |
| 触发重试的 4 次第 40 轮追加请求 | 首字 / 流结束 P50 为 344 / 440 ms，含完整重算 |
| 中英文各 4 组连续 40 轮 | 320 次 HTTP 200，未触发重试。312 次续轮全部命中 KV，全部输入 Token 加权命中率 91.9%。服务端 HTTP 总耗时 P50 / P95 / 最大值为 266.6 / 533.6 / 1,083.4 ms |

定向与常规回放先载入历史，再测试追加。连续联测逐轮追加实际合成的助手音频，各语言前 39 轮复用了同一套用户录音。上述耗时不含 TTS 播放。跨时段比较不能证明普遍提速，连续联测未覆盖重试分支。定向回放同时调整了缓存和提示语，无法单独归因。

### 已知限制

- 中文提示包含入场清单与工作人员等场景信息，可能干扰闲聊。非空回答也可能编造场馆规则。上线前需对不同话题做开关对照。
- 12 次从提交预处理到选中生成批次超过 300 ms 的请求，集中在中文第 40 轮和英文第 33、37 轮。每次都加入了更长的助手音频，符合 CPU 整批重提音频特征的条件。准入排队最大仅 0.515 ms。没有单独的 CPU 计时，本次未修改特征提取算法。

回归测试可运行 `python -m pytest -q tests/unit_test/client/test_reply_eos_retry.py`。核实缓存隔离时，按 `reply_empty_retry` 的 `attempt_id` 对照生成批次中的 `cached_tokens`，预期为 0。

## 007 Dev 完整音频回放（2026-12-14）

保留完整原音及当前语音，不做摘要或历史裁剪。下表比较已启用 CPU 缓存的旧版与增加音频增量编码和分段 KV 复用的版本，单位为毫秒。两组均按 HTTP 发起至首个、最后一个非空文本包计时，包含上传。每段脚本重复两次，首次载入历史单列。

| 追加场景 | 请求数 | 首包 P50 | 最后文本 P50 | 相邻文本包间隔 P50 |
|---|---:|---:|---:|---:|
| 中英文合成对话第 16～21 轮 | 24 | 115.55 → 79.49 | 140.93 → 101.88 | 6.30 → 6.41 |
| 中文故事第 45～51 轮 | 14 | 440.98 → 256.07 | 480.41 → 293.97 | 6.82 → 6.96 |

第 51 轮输入 7,530 Token，复用量从 2,772 提升到 7,279。第 44 轮首次载入历史的首包中位数从 896 增至 927 ms。第 15 轮英文预热在两版均两次无可见文字。两组的回放主机不同，组间不能直接比较。

中英文 12 道记忆题的 24 次输出与旧版一致。替换首段录音后，两个语言的答案都与新会话一致。故事的 14 次输出有 4 次不同，分别是第 48 轮名词变化以及第 51 轮措辞变化，各重复两次。没有权威转写支持对名词正误的判定。当前结果只验证这些样本的追加延迟，不能保证输出等价、并发收益或音频播放速度。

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
