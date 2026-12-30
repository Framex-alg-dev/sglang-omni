# R14 动作候选表的请求级修改

仅支持 R14 六条音频规则和 fixed210 映射。向已认证的 `GET /health` 请求读取顶层
`managed_action_catalog`。每个后端都应返回 `ok=true`、`contract=r14-scoped-edits-v1`，
且 `source` 和 `usage` 与 Knowledge 基表的文件 SHA-256 一致，再为对应环境启用标准协议。
更换 Worker 或映射后重新核验。未返回该字段时不要发送补丁。

Agent 在 `prompt_snapshot.catalog_patch` 中发送 UTF-8 JSON 字符串，最大 65536 字节。
下面是解码后的示例，两个摘要应替换为已核对的值。

```json
{
  "source": "<source>",
  "usage": "<usage>",
  "stage": "first",
  "channel": "body",
  "edits": {"_g_a": {"2": "本次请求的适用和排除场景"}}
}
```

- `first` 对应用户请求，`speech` 对应角色讲话。通道为 `body` 或 `expression`。
- 列号 0 至 3 分别对应名称、定义、适用和排除场景、易混边界。只允许修改已有非控制动作的文本。
  最终渲染沿用本次请求的候选范围和顺序。显式动作插入不接受补丁。
- 标准协议按 `usage` 选择已打包的说明表。健康响应的 `usage` 为 Knowledge v1 基表
  （提交 `682a4cfd` 的原始文件），`default_usage` 为主线默认表。未知摘要直接拒绝。
- 旧协议省略 `usage`，使用 v1 基表，每个请求最多修改 69 行。
- 无修改时省略整个 `catalog_patch` 字段。此时继续采用主线默认行为。空差异版本
  `review-v1` 没有传递基表摘要，身体动作“单手捂嘴笑”和“拜托”沿用 PR #34 的说明。
  若需精确复现旧说明，必须发送对应的非空差异或扩展上游协议以明确选择基表。
