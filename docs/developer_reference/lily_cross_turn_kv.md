# Lily 空回复与跨轮 KV 复用

## 问题

**命中历史 KV 后，FlashInfer 从后缀开始对查询分块，分块边界与冷算不同。** 即使历史 K/V 相同，分块变化也会产生浮点差异。在 Lily 的隔离回放里，这改变了首 token 的采样结果，模型抽到结束符，直接返回空回复。

## 线上这条请求

Beta 的 Lily 请求在 2026-12-09 21:40:39（UTC+8）开始。模型输入 **5857** 个 token，命中历史 KV **2778** 个，新算 **3079** 个。对应的 GPU prefill 批次只有一个请求。线上记录为生成 1 个 token、`finish_reason=stop`、可见文字为空。

按线上长度用同版本 FlashInfer FA2 在隔离环境重算计划，得到每组 **16** 个查询、共 **193** 组。以 0 为起点，命中缓存后第一组是 `[2778, 2793]`。同样长度冷算时，位置 `2778` 属于 `[2768, 2783]`，排在组内第 11 个。**这条线上请求的分块偏移是 10 个位置。** 线上日志保存了批次和长度，分组来自 planner 重算，首 token 的原始 ID 和 attention 数值未归档。

### 定位步骤

1. 在 `reply_chat_completion` 用外层请求 ID 找到 `model.input.prepared`，读取 `model_input.request_id`。
2. 用内部请求 ID 匹配 `performance_api` 的 `gpu_physical_batch_selected.members[].request_id`。查看 `cached_tokens`、`range_start`、`range_end` 和 `request_count`，新查询数为 `range_end - range_start`。这些字段由 [GPU 批次日志](../../sglang_omni/scheduling/omni_scheduler.py#L2100-L2129) 写入。
3. 在 SGLang 的 `flashinfer_backend.py:2091`，查询长度由 `seq_lens - prefix_lens` 得到。FlashInfer FA2 planner 返回 `cta_tile_q=128`，模型有 32 个 Q 头和 4 个 KV 头，每组对应 `128 ÷ (32 ÷ 4) = 16` 个 token 查询。

## 怎么确认是分块

使用同一份 Lily R35 重建输入和固定 seed `260703`。按实际音频 embedding 区分缓存后，命中缩到首段音频前的 **2428** 个纯文本 token。前三层里，这段历史 K/V 与冷算逐位一致。第一层单独回放同一份 Q/K/V，仅改变查询分块起点，就复现了 attention 输出差异。

| 隔离对照 | KV 命中 | 首 token ID | EOS logit | 结果 |
| --- | ---: | --- | ---: | --- |
| 冷算 | 0 | `104198`（我是） | 12.375 | 23 个可见字符 |
| 纯文本前缀复用，原分块 | 2428 | `151645`（结束符） | 12.500 | 2 次均为空 |
| 同样复用，在 attention 内补 12 个占位查询，使分块对齐冷算 | 2428 | `104198`（我是） | 12.375 | 3 次均与冷算回复一致 |

占位查询在 attention 内部生效，输出随后丢弃。这里补 12 个是因为隔离请求命中 2428 个 KV，`2428 % 16 = 12`。

隔离回放还发现一处音频缓存键问题。原版回放命中 **5590** 个 token，其中 45 段旧音频重新编码后的 embedding 已经变化，[按原始音频段标识生成的缓存键](../../sglang_omni/models/qwen3_omni/request_builders.py#L712-L735) 仍然命中。这些数字来自回放。纯文本对照排除了这批音频 KV，单独验证了 attention 分块的影响。

## 运行回放

使用同版本的 `qwen3-omni-reply-audio-fp8` 权重和单独提供的 `R35.json.gz`。输入包含重建的会话上下文和音频，通过有权限的渠道获取。回放脚本会校验冻结输入的 SHA-256。

1. 在临时 checkout 应用 [首 token 日志探针](../../benchmarks/lily_cross_turn_kv/token_probe.patch)，使用 [Reply 配置](../../deploy/reply-omni-fp8-audio-context/audio-reply.yaml) 启动隔离 worker，仅监听本地。使用 `SGLANG_OMNI_SERVICE_ROLE=reply`、`SGLANG_OMNI_SCOPED_RADIX_CACHE=1`，并将 `SGLANG_OMNI_QWEN3_CHAT_TEMPLATE_MODEL` 指向同一权重目录。以 `--log-level info` 启动，将 stdout 和 stderr 重定向到 worker 日志。`SGLANG_OMNI_REALTIME_LOG_DIR` 指向单独的结构化日志目录，并设置 `SGLANG_OMNI_LOG_GPU_BATCH_MEMBERS=1`。
2. 健康检查通过后运行 [回放脚本](../../benchmarks/lily_cross_turn_kv/replay.py)。

   ```bash
   python benchmarks/lily_cross_turn_kv/replay.py \\
     --fixture /path/to/R35.json.gz \\
     --worker-log /path/to/worker.log \\
     --log-dir /path/to/structured-logs \\
     --port 19365 --mode baseline --runs 3
   ```

3. 如需验证保护方案，应用 [完整输入缓存键改动](../../benchmarks/lily_cross_turn_kv/exact_prompt_cache.patch)，重启隔离 worker 并使用 `--mode exact-prompt`。同一回放中，新一轮命中从 5590 降到 0，首 token 恢复为 `104198`，完整重放仍命中 5858。同 GPU 对照的首个结果延迟增量中位数为 **172 ms**。这项保护方案在隔离环境验证，尚未部署到 Beta。
