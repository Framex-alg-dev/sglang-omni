# Omni CLS deployment

依据：[全链路日志规范 v1.0，第 7、8 节](https://ecnoie7eb92s.feishu.cn/wiki/OfPRw9rcdieqlOkxuEvcRz3vnzf)。
三个服务分别写 `/var/log/framex/<service>/app.log`，各进同名主题：
`omni-event-worker`、`omni-reply-worker`、`omni-action-worker`。
现有 QueueHandler、JSON、100MB×10 轮转保持原实现。部署采集器，不在推理请求中调用 CLS SDK。

国内使用既有 `framex-cn` 日志集；海外独立使用 `ap-singapore` 的 `framex-global`，不得跨境汇集。
`env=shared`。GPU 自建服务器使用该 CLS 地域的 HTTPS 公网接入点。
所有主题保留期至多 15 天，配置当天日志量超过过去七天均值三倍的告警。

## 目标配置与云端操作

先确认地域、三个既有 TopicId、机器组和已有采集配置；不要创建重复规则或重复读取轮转文件。
`targets.json` 是部署目录中的非秘密配置，包含 `region`、`host_log_root` 和 `topics`。
`topics` 的键恰好是三个服务名，值为不同 TopicId。`host_log_root` 必须是宿主机实际挂载目录。
应用内路径仍是代码常量，不新增日志路径环境变量。

容器部署必须把 `/var/log/framex` 挂载到宿主机持久目录，并把该宿主机目录写入
`host_log_root`。一台机器只为实际部署的角色创建采集规则；生成与审计命令使用
`--service <role>` 限定角色，不要给不存在的角色建立规则。

```sh
python scripts/prepare_omni_cls.py --targets /private-deploy/targets.json > /private-deploy/collection-requests.json
```

输出为 [CreateConfig](https://cloud.tencent.com/document/api/614/58620) 请求体，**不会调用云 API**。
配置管理员应先检查现有配置，按需创建或修改，再把规则绑定到目标机器组。
使用 JSON 提取、UTF-8、`timestamp` 毫秒与时区解析、失败行保留在 `LogParseFailure`。
仅采 `app.log`，由 LogListener 跟踪轮转后的 inode；不要同时匹配 `app.log.*` 导致重复。
默认从部署后增量采集（Backtracking=0），需要历史回填时单独决定范围。

键值索引不分词并开启统计，包括 request_id、root_session_id、turn_id、trace_id、service、env、version、level、event、logger、host、user_id、space_id、character_id、voice_id、agent_session_id、gateway_session_id、dh_session_id、rtc_channel_id、provider_request_id、idempotency_key、peer、route、error_type、component、stage、operation、operation_id、phase、reason、reason_code、cancel_reason。
数值索引包含 status、duration_ms、close_code、dropped_count、suppressed_since_last_report。全文字段 message 和 error_message 启用分词。

升级时更新使用 `inference.completed` 统计事件窗口的查询。模型调用结果按
`operation=timeline_model_call` 和 `operation_id` 统计，成功发送的窗口看
`timeline.window.sent`。查询跨版本数据时，旧窗口使用
`event=inference.completed AND operation=timeline_window`。

Reply 主题里的 Gateway 调用带 `component=inference_gateway`。按 `stage`、`peer` 和
`operation_id` 对齐 Worker 终态，`upstream_logged_failure=true` 表示 Reply 已记录终态错误。
Gateway 的已知主动取消使用 INFO 和状态 499。Timeline 握手及媒体拒绝按 `phase` 和
`reason_code` 聚合，握手尚未产生轮次时用连接请求 ID 查询。
Gateway 发出 `stage.completed` 后依赖调用保留状态 200，客户端随后关闭会话时无需重复记一条取消。

`artifact.archive.dropped` 每条代表同一 stage 和 reason 的一批丢弃，新日志累加
`dropped_count`，历史日志每条计 1。记录里的链路 ID 对应这一批的一个样本。

如果 Action 确认运行 R14 RetBlend50，但 Knowledge Active 发布仍绑定 V10，先让 Knowledge 支持 R14 的精确模型绑定。使用现有正文和来源摘要发布独立版本，`model_id` 与 `model_version` 同为 `c666-r14-mia-retblend-50-native-fp8`，目录与映射仍用 `taxonomy4-global210-review-v1`。固定 ID 回读核对正文摘要和运行绑定后再激活，随后确认 Agent 下发新 release ID。保留 V10 发布供回滚。

## LogListener 与密钥

使用[腾讯云官方安装指南](https://cloud.tencent.com/document/product/614/122939)安装宿主机 LogListener，指定真实 CLS 地域及网络方式。
凭据只交给 LogListener 并使用其加密存储；部署私密文件须为 0600。不放入 Git、示例、镜像、服务业务环境或验收报告。
每个写入身份仅能上传到所属主题。配置与查询由独立管理/只读身份完成，不给 Worker 扩大权限。
不要采内部 replay/diagnostic、原始媒体、签名 URL 或任何凭据；上线前先关闭逐帧服务日志。
正常推理在 CLS 保留终态摘要。Reply 摘要包含输入准备、Worker 送出首个文本分片及模型流式发送结束的耗时。Timeline 仍独立计模型尝试和窗口回传。连接生命周期及归档凭据日志继续由各自事件承载。
六阶段明细保留在本地诊断日志。CLS 的诊断明细按 `root_session_id` 确定性抽样 1% 的会话，缺少会话 ID 时用 `request_id` 抽样。失败模型调用仍记录错误类型，完整模型输入和输出通过 COS 回捞。

Reply 实时接口的 `model.input.prepared` 是提示词例外。每次记录实际入模的 `system_prompts` 和本轮请求中按顺序出现的 `audio_slots`，包括历史轮次。槽位的 `prefix_texts` 只保留识别到的服务端控制块与音频标签，使用消息索引和内容索引关联。凭据和手机号继续脱敏。Reply 的 CLS 只写允许的字段，用户原文、角色回复、工具事实和媒体原声通过 COS 回捞。

## 验收

先审计宿主机文件，输出仅有计数和固定错误码：

```sh
python scripts/prepare_omni_cls.py --audit-root /actual/host/framex --root-session <root_session_id>
```

该结果只证明本地样本，**不表示已上传 CLS**。还需用只读账号在三个主题跨主题查询：
确认字段独立解析、时间与 timestamp 相差不超过一秒、中文正常、request_id 精确命中、禁写内容检索为零。
再跑真实会话，按 observation_id 连接 Event 窗口和 SensorTask，按 task 的 request_id/root_session_id/turn_id 核对 Reply、Action 和 ACK；保存 CLS 返回的查询证据。
