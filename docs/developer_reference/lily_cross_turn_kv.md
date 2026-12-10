# Lily 跨轮 KV 复用与空回复

## 结论

Beta 的 Lily R35 回合在下一次推理复用上一轮的 5590 个 KV token 时，首 token 为 `151645`（`<|im_end|>`），可见回复为空。在隔离环境中，将音频请求的 KV 复用限制为完整输入一致后，同一个请求恢复正常回复。保留同一请求的完整重放仍可命中 5858 个 KV token。

这一保护方案在 R35 的同 GPU 对照中使首个结果的延迟增加约 **172 ms**。新一轮需要重新 prefill 全部 5859 个输入 token。

## 运行回放

需要隔离的 GPU、与原部署一致的 `qwen3-omni-reply-audio-fp8` 权重和运行依赖，以及单独提供的冻结输入 `R35.json.gz`。这个输入包含重建的会话上下文和音频，请从有权限的渠道获取。脚本会在发送前校验解压后 payload 的 SHA-256。

在本分支的一个临时 checkout 中应用 [首 token 日志探针](../../benchmarks/lily_cross_turn_kv/token_probe.patch)。准备好运行环境后，使用本仓库的 [Reply 配置](../../deploy/reply-omni-fp8-audio-context/audio-reply.yaml) 启动本地 worker。将下方模型路径和 GPU 编号替换为隔离环境的实际值。

```bash
git apply benchmarks/lily_cross_turn_kv/token_probe.patch

export LILY_MODEL_DIR=/path/to/qwen3-omni-reply-audio-fp8
export LILY_RUN_DIR="$(mktemp -d)"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
CUDA_VISIBLE_DEVICES=0 \
SGLANG_OMNI_SERVICE_ROLE=reply \
SGLANG_OMNI_QWEN3_CHAT_TEMPLATE_MODEL="$LILY_MODEL_DIR" \
SGLANG_OMNI_CPU_AUDIO_CACHE=1 \
SGLANG_OMNI_SCOPED_RADIX_CACHE=1 \
SGLANG_OMNI_REALTIME_LOG_DIR="$LILY_RUN_DIR/structured" \
SGLANG_OMNI_LOG_FULL_CHAT_INPUTS=0 \
SGLANG_OMNI_LOG_GPU_BATCH_MEMBERS=1 \
python -m sglang_omni.cli serve \
  --config deploy/reply-omni-fp8-audio-context/audio-reply.yaml \
  --model-path "$LILY_MODEL_DIR" --model-name qwen3-omni-reply-audio-fp8 \
  --host 127.0.0.1 --port 19365 --log-level info \
  > "$LILY_RUN_DIR/worker.log" 2>&1 &
LILY_WORKER_PID=$!
```

确认 `curl -fsS http://127.0.0.1:19365/health` 返回成功后，在同一个 shell 中运行 [回放脚本](../../benchmarks/lily_cross_turn_kv/replay.py)。

```bash
python benchmarks/lily_cross_turn_kv/replay.py \
  --fixture /path/to/R35.json.gz \
  --worker-log "$LILY_RUN_DIR/worker.log" \
  --log-dir "$LILY_RUN_DIR/structured" \
  --port 19365 --mode baseline --runs 3
```

脚本逐条输出 JSON，包含首次结果用时、首 token ID 和实际 KV 命中数。基线的跨轮、冷启动和完整重放预期分别为 `(5590, 151645)`、`(0, 104198)` 和 `(5858, 104198)`，元组依次表示命中数和首 token ID。日志缺失或结果偏离预期时，脚本会以非零状态退出。

验证保护方案时，停止上面启动的 worker（`kill "$LILY_WORKER_PID"`），应用 [完整输入缓存键改动](../../benchmarks/lily_cross_turn_kv/exact_prompt_cache.patch)，按同样命令用新的日志目录重启，再将回放命令改为 `--mode exact-prompt`。跨轮结果应变为 `(0, 104198)`，另两组的预期与基线相同。需要对比延迟时，两个版本依次使用同一张 GPU，并在预热后比较。

## 复现与代码定位

- 测试模型为 `qwen3-omni-reply-audio-fp8`，部署版本为 `aa942b57e5e25aaa1927fe110daa951a1a4493bd`，固定 seed 为 `260703`。使用冻结的 Lily R35 回放输入，音频按日志中的上下文和时长重建。目标 payload 的 SHA-256 为 `eae33f93127a85c0fea7cc79ab1cb033adb02ca31c85a0fbeb27d7761f59574b`。
- 在同一个缓存归属标识下先回放上一轮，限制生成 1 个 token，再发目标请求。冷启动对照使用新的缓存归属标识直接发目标请求。完整重放对照在冷启动对照的标识下，原样重发目标请求。
- [`build_sglang_thinker_request`](../../sglang_omni/models/qwen3_omni/request_builders.py#L712-L735) 用原始音频段标识生成占位 token，缓存比较依赖这些 token。音频历史由 46 段增至 48 段时，共同音频段的 Mel 特征相同，[Audio Tower](../../sglang_omni/models/qwen3_omni/components/audio_encoder.py#L79) 第一层的 Q/K/V 投影已出现差异。5590 个命中 token 覆盖的 45 段音频，其 embedding 全部变化，占位 token 却保持一致。共同前缀的 token ID 和 M-RoPE 位置也保持一致。
- 用各音频段的实际 embedding 区分缓存后，命中缩到首段音频前的 2428 个纯文本 token，首 token 仍为 EOS。逐层抓取在 `qwen3_moe.py:682` 调用的 FlashInfer paged prefill 路径中，观察到最后一个查询 token 在第 3 层的 attention 输出已有差异。原版跨轮命中时，采样前 EOS logit 为 `12.6875`，冷启动为 `12.375`。固定 seed 下，前者抽到 EOS。造成分歧的具体 CUDA 算子仍待确认。

## 隔离验证

在 [Thinker 请求构建处](../../sglang_omni/models/qwen3_omni/request_builders.py#L835-L876)，隔离验证用完整 token 序列、实际 embedding 和 M-RoPE 位置生成音频请求的缓存键，并保留会话归属。跨轮输入变化时重新 prefill，输入完全一致时复用 KV。

| R35 对照 | KV 命中 token 数 | 首 token ID | 可见字符数 |
| --- | ---: | --- | ---: |
| 原版跨轮复用 | 5590 | `151645`（EOS） | 0 |
| 按音频段 embedding 区分缓存 | 2428 | `151645`（EOS） | 0 |
| 完整输入缓存键，先写入上一轮 | 0 | `104198`（我是） | 23 |
| 完整输入缓存键，原样重发 | 5858 | `104198`（我是） | 23 |

R35 同一输入验证 3 次，保护方案下的跨轮回放、冷启动和完整重放均返回同一条回复。另外 4 个 Lily 回合及 1 个纯文本对照也复现了冷启动与完整重放结果一致。当前分支记录验证结论，运行版本尚未应用该保护方案。

## 首个结果延迟

使用同一隔离 worker、同一 GPU 和同一目标输入，交替测试两个策略。每种参数跑 12 对，扣除预热，请求串行执行。从 WebSocket `request.commit` 到第一段文字或结束信号计时。

| 测试参数 | 开启跨轮复用中位数 | 关闭跨轮复用中位数 | 逐对增量中位数 | 逐对增量范围 |
| --- | ---: | ---: | ---: | ---: |
| 原始参数（最多 1024 token） | 246.535 ms | 418.024 ms | +171.721 ms | +165.251 至 +181.073 ms |
| 双方最多 1 token | 244.660 ms | 419.178 ms | +174.057 ms | +171.762 至 +183.440 ms |

开启跨轮复用时计到的是空回复的结束信号，关闭后计到的是第一段可见文字。双方限制为 1 个 token 时，从提交到 worker 解码器记录首 token 的延迟也得到相近增量，中位数为 **174.490 ms**。这些数据仅覆盖该回放样本和测试负载。
