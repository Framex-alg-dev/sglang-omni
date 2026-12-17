# Staging Omni 服务接口与处理流程

本页描述 staging Agent 使用的 Omni 契约。端口、权重、启动环境和发布顺序见 [部署交接](staging_omni_handoff.md)。示例使用隔离环境地址和测试媒体。需要 `prompt_snapshot` 的接口应从 Agent 联调输入拿对应 Knowledge 快照，保留发布 ID、绑定和摘要。

## 业务用途

| 服务 | 什么时候调用 | 结果及接收方 | Staging 入口 |
| --- | --- | --- | --- |
| [Timeline Event](#timeline-event) | 持续观察用户，如检测打哈欠或挥手 | 返回检测窗口内的事件。Agent 按白名单决定是否触发 Sensor，并配对固定动作与回复音频 | 直连 `18218/v1/timeline`，WS v3 |
| [Action Recall](#action-recall) | 用户提出动作指令，或角色需要根据输入、画面或说话片段选动作 | 身体动作和表情各自返回候选，由 Agent 派发。Sensor 固定动作由 Agent 直接选定 | 直连 `18249/v1/action-recall`，Worker WS v2 |
| [Reply](#reply) | 普通对话，或根据工具结果生成最终回答 | 按 Agent 下发的人设、上下文和业务事实流式生成正文，后续语音链生成 PCM | Gateway `stage=reply` → `18205/v1/chat/completions/realtime` |
| [Router](#router) | 在一轮输入开始时判断是否需要工具或多模态理解 | 返回路由码和能力标志，由 Agent 选择后续链路。CPU 前端使用 Reply Worker 做分类推理 | Gateway `stage=classifier` → `18216/v1/task-classification/realtime` |
| [Gateway](#gateway) | Agent 在同一会话调 Router、Brain、Reply 或语音阶段 | 转发阶段结果、流式增量和 PCM，管理媒体引用、超时和取消 | `18213/v1/inference-session`，会话 WS v4 |
| [Task Brain](#task-brain) | 需要规划工具和参数，例如查天气 | 返回受 Agent JSON Schema 约束的计划。Agent 校验并执行工具，Reply 根据结果组织回答 | Gateway `stage=brain` → `127.0.0.1:18247/brain/v1/chat/completions/realtime` |

## 业务调用顺序

1. **先提交用户输入，再判断本轮走哪条链路。** Agent 将文本或原始用户音频和 Router 的提示词快照发给 Gateway 的 `classifier` 阶段。Gateway 转发到 CPU Router `18216`，后者调用 Reply Worker `18205` 生成分类码，并回传路由标志。摄像头画面由 Agent 保留，供后续实际理解画面的阶段使用。
2. **再按路由结果处理。** `0` 交给 Reply 直接回答；`2` 先由 Agent 绑定本轮可用的画面证据，再交给 Reply。`1` 进入 Task Brain 规划工具和参数；`3` 先由 Agent 绑定所需的多模态证据，再进入 Task Brain。走工具链时，Agent 校验并执行工具，拿到结果后把已确认事实交给 Reply 生成最终回答。Agent 同时结合活动任务和输出控制决定这一轮的实际去向。
3. **最后交付用户可感知的回复。** Reply 流式产出正文，Agent 把可播内容交给 TTS，再通过 RTC 交付音频。若启用了预生成，候选回复可以与路由并行，但由 Agent 确认路由和本轮上下文后才提交给用户。

动作和事件各走自己的连接。常规动作先由 Agent 发起身体或表情 Recall，再按候选和通道占用派发。事件先由 Timeline 生成检测窗口和事件结果，再由 Agent 根据白名单及策略决定是否建立 Sensor 任务；事件的固定动作与回复音频由 Agent 在同一任务中配对。

## 探针准备

下列探针使用隔离环境的地址、凭据和测试输入。Python 示例用 Python 3.11 或以上版本；WS 探针需要支持 `proxy` 参数的 `websockets`（15 或以上），Router HTTP 探针需要 `httpx` 和 `msgpack`，Shell 探针需要 `curl` 和 `jq`。准备对应的快照 JSON 和测试媒体后，再按每节的通过条件读取回执。

## Worker 请求传输 v2

Action、Reply、Router 和 Task Brain 的 Worker WebSocket 共用这层传输。Router 自己的业务版本 7 放在 `payload.contract_version`，Gateway 外层则使用会话协议 4。

1. 发 `{"type":"request.start","contract_version":2,"request_id":"demo-01","payload":{...}}`，等同 ID 的 `request.ready`。
2. 有媒体时，对每份媒体先发 `input.media` JSON 头，紧接一个原始二进制帧。等对应 `input.media.ack` 后发下一份。
3. 发 `{"type":"request.commit","request_id":"demo-01"}`。按 `request_id` 收增量、完成或错误。

| 媒体头字段 | 类型与取值 |
| --- | --- |
| `type` | 固定为 `"input.media"` |
| `request_id`、`media_id` | 字符串。前者匹配请求，后者在单请求内唯一 |
| `kind` | 媒体类别，`"audio"`、`"image"` 或 `"video"` |
| `evidence_role` | 媒体在请求中的用途。原始用户音频用 `"user_audio"`，用户摄像头图像用 `"user_camera"`。各业务按需限制角色 |
| `start_ms`、`end_ms` | 同一输入时钟上的整数毫秒，`0 ≤ start_ms < end_ms` |
| `encoding` | 字符串，按媒体类型填实际编码，例如 `wav`、`image/jpeg` |
| `payload_bytes`、`checksum` | 原始帧字节数及 `sha256:<64 位小写十六进制>` |

Router、Reply 和 Task Brain 的直连 Worker WS 以一次请求为单位。Action Recall 支持在同一 WS 用不同 ID 提交多个请求，并按 ID 取消。给需要 Bearer 的 Worker 在 WebSocket 握手时传 `Authorization`。通用传输的凭据错配会拒绝握手。 [传输实现](../../sglang_omni/serve/streaming_request.py)

## Timeline Event

### 入口和输入

主接口为 `WS /v1/timeline`。使用 `SGLANG_OMNI_TIMELINE_DETECTION_TOKEN`，Agent 对应配置是 `CHARACTER_TIMELINE_DETECTION_TOKEN`。带相同 Bearer 请求 `GET /health` 应返回 `{"ok":true,"contract_version":3}`。

| 客户端消息的 `type` | 发送时机 |
| --- | --- |
| `"session.start"` | 连接后的首个 JSON 帧。等 `type="session.ready"` 后发媒体 |
| `"media"` | 一包媒体。先发 JSON 头，紧接一个二进制帧 |
| `"discontinuity"` | 媒体流重置时发送。等待 `type="discontinuity.ack"` 后以新 `stream_epoch`、`sequence=1` 继续 |
| `"session.close"` | 停止发送媒体后发 `{"type":"session.close"}` |

#### `type="session.start"`

以下字段必须显式发送。可加字符串 `root_session_id`、`agent_session_id` 用于日志关联。省略时，服务根据 `session_id` 生成关联 ID。三个 epoch 分别标识身份、观察连接实例和媒体流实例，均用非负整数。`next_sequence` 是首个媒体包序号，必须为正整数，新流通常填 `1`。`prompt_snapshot` 是 Agent 下发的对象，包含 `system_prompt`、`event_registry_json`、`event_codebook_csv`、`item_sha256` 和发布元数据。将下面的空对象替换为完整快照。

```json
{
  "type": "session.start",
  "contract_version": 3,
  "session_id": "event-demo-01",
  "identity_epoch": 1,
  "observer_epoch": 1,
  "stream_epoch": 1,
  "next_sequence": 1,
  "audio_format": "pcm16/16000/mono",
  "video_format": "jpeg",
  "model_id": "event-1115-v1-fp8",
  "prompt_snapshot": {}
}
```

#### `type="media"` 的 JSON 头

| 必填字段 | 类型与含义 |
| --- | --- |
| `type` | 字符串，固定为 `"media"` |
| `session_id` | 字符串，匹配建连消息中的 `session_id` |
| `identity_epoch`、`observer_epoch`、`stream_epoch` | 整数，匹配当前会话和流 |
| `sequence` | 正整数，从 `next_sequence` 开始。音频和视频共用同一个序列，每包加 1 |
| `kind` | 字符串，媒体类别为 `"video"` 或 `"audio"` |
| `encoding` | 字符串。`kind="video"` 配 `"jpeg"`，`kind="audio"` 配 `"pcm16"` |
| `start_ms`、`end_ms` | 同一媒体时钟上的整数毫秒，`0 ≤ start_ms < end_ms` |
| `payload_bytes` | 下一个二进制帧的实际字节数，必须大于 0 |

**视频包**。下面的 JSON 头之后紧跟一帧完整 JPEG。示例图片长度为 4512 字节。

```json
{
  "type": "media",
  "session_id": "event-demo-01",
  "identity_epoch": 1,
  "observer_epoch": 1,
  "stream_epoch": 1,
  "sequence": 1,
  "kind": "video",
  "encoding": "jpeg",
  "start_ms": 0,
  "end_ms": 100,
  "payload_bytes": 4512
}
```

**音频包**。下面的 JSON 头之后紧跟 16 kHz、单声道、16 位小端的原始 PCM，无 WAV 文件头。示例的 500 ms 对应 16000 字节。

```json
{
  "type": "media",
  "session_id": "event-demo-01",
  "identity_epoch": 1,
  "observer_epoch": 1,
  "stream_epoch": 1,
  "sequence": 2,
  "kind": "audio",
  "encoding": "pcm16",
  "start_ms": 0,
  "end_ms": 500,
  "payload_bytes": 16000
}
```

`type="discontinuity"` 的必填字段为 `session_id`、`identity_epoch`、`observer_epoch`、`old_stream_epoch`、`new_stream_epoch` 和非空字符串 `reason`。`new_stream_epoch` 必须大于 `old_stream_epoch`。

Timeline 入口的服务默认上限是单包 `8 MiB`、每条连接待处理 `64` 包、待处理媒体合计 `128 MiB`。这些上限与发包 JSON 的 `payload_bytes` 对应。Staging 的推理间隔为 `500 ms`，回看窗口为 `10000 ms`。 [启动参数与部署值](staging_omni_handoff.md#常用服务启动参数)

### 内部处理

1. 建连时解析快照和码本，创建带身份、观察和媒体流边界的检测会话。接收协程检查字节数并把媒体交给有界入口队列。
2. 按媒体时间组窗。Staging 的 `direct-1115-v1` 每 500 ms 检查一次，使用最近 10 秒证据，当前事件归因窗口为末尾 1 秒。视频 JPEG 会转成模型所需的视频，音频可用时对齐拼接。只有视频仍可推理，缺视频时跳过窗口。
3. 每个检测会话逐窗推理，最多保留一个等待推理的窗口。等待槽满时，用更新的窗口替换较早的待处理窗口。流 epoch 变化会清空媒体和待处理窗口，并丢弃旧流的迟到结果。
4. 服务解析模型事件码、用该发布码本映射事件并回传。Agent 再用 staging 的 50 项白名单和策略决定是否创建 Sensor 任务。固定动作和回复音频由 Agent 在同一任务中配对。

### 输出和排障

| 服务端消息的 `type` | 使用方式 |
| --- | --- |
| `session.ready` | 核对 `contract_version=3`、会话及 epoch、`next_sequence`、`prompt_release_id` 和 `prompt_bundle_sha256` |
| `media.ack` | 返回 `sequence`、`observer_epoch`。表示入口已接受该包，结果通过独立消息返回 |
| `window.result` | 带版本、`status=complete`、会话和 epoch、窗口序号、证据范围、模型信息和事件列表 |
| `discontinuity.ack` | 返回 `observer_epoch` 和生效的 `stream_epoch` |
| `session.closed` | 发 `session.close` 后服务处理已接收的入口队列并关闭会话。推理结果以关闭前实际收到的 `window.result` 为准 |
| `error` | 参数或协议错误通常返回 `invalid_request`，WS 以 `4400` 关闭。错误 Bearer 会拒绝握手 |

```json
{
  "type": "window.result",
  "contract_version": 3,
  "status": "complete",
  "session_id": "event-demo-01",
  "identity_epoch": 1,
  "observer_epoch": 1,
  "stream_epoch": 1,
  "window_sequence": 20,
  "evidence_start_ms": 0,
  "evidence_end_ms": 10000,
  "model_id": "event-1115-v1-fp8",
  "model_version": "1115_v1-checkpoint-6138-fp8",
  "evidence_mode": "video_only",
  "audio_status": "missing",
  "events": []
}
```

`events` 中每项由 `event_type` 和 `summary` 组成。空列表表示已完成检测且该窗未命中。服务可能另外附带 `log_context` 用于日志关联。`audio_video` 对应音频 `complete`，`video_only` 对应 `missing`、`gapped` 或 `behind`。

| 排障现象 | 检查点 |
| --- | --- |
| 握手失败或快照回执不一致 | 核对 Bearer、模型 ID、v3、发布 ID 和摘要 |
| `media.ack` 缺失 | 检查二进制长度、序号及三个 epoch，确认入口队列能接收 |
| 收到 ACK，但无 `window.result` | 检查视频帧是否送达及媒体时间是否推进；日志 `no_video` 表示缺视频，当前配置的纯音频输入不会生成检测窗口 |
| `events` 为空或命中未触发 Sensor | 先用包含目标事件的连续证据验命中；命中后检查 Agent 白名单、频控和 Sensor 投递 |

[会话入口](../../sglang_omni/serve/timeline_detection/service.py) · [组窗](../../sglang_omni/serve/timeline_detection/window.py) · [推理](../../sglang_omni/serve/timeline_detection/client_model.py) · [结果契约](../../framex_event_policy/windows.py)

### 最小请求与预期回执（仅视频直连）

设置 `TIMELINE_WS_URL`、`TIMELINE_TOKEN`、`TIMELINE_SNAPSHOT` 和 `JPEG_FRAME`。最后两项是快照 JSON 和测试 JPEG 的本地路径。预期 v3 握手回显发布 ID 和摘要，24 个包全部确认，返回 `video_only`、`audio_status=missing` 的完成窗口，最后收到 `session.closed`。静态帧样例允许 `events=[]`。

```python
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

from websockets.asyncio.client import connect


async def main():
    snapshot = json.loads(Path(os.environ["TIMELINE_SNAPSHOT"]).read_text())
    frame = Path(os.environ["JPEG_FRAME"]).read_bytes()
    fence = dict(session_id=uuid4().hex, identity_epoch=1, observer_epoch=1, stream_epoch=1)
    headers = {"Authorization": f"Bearer {os.environ['TIMELINE_TOKEN']}"}
    async with connect(os.environ["TIMELINE_WS_URL"], additional_headers=headers, proxy=None) as ws:
        await ws.send(json.dumps({
            "type": "session.start", "contract_version": 3, **fence,
            "next_sequence": 1, "audio_format": "pcm16/16000/mono", "video_format": "jpeg",
            "model_id": "event-1115-v1-fp8", "prompt_snapshot": snapshot,
        }))
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        assert ready["type"] == "session.ready" and ready["contract_version"] == 3, ready
        assert ready["prompt_release_id"] == snapshot["release_id"]
        assert ready["prompt_bundle_sha256"] == snapshot["bundle_sha256"]
        for sequence, start_ms in enumerate(range(0, 12_000, 500), start=1):
            await ws.send(json.dumps({
                "type": "media", **fence, "sequence": sequence, "kind": "video",
                "encoding": "jpeg", "start_ms": start_ms, "end_ms": start_ms + 100,
                "payload_bytes": len(frame),
            }))
            await ws.send(frame)
        acked, result = set(), None
        async with asyncio.timeout(60):
            while len(acked) < 24 or result is None:
                event = json.loads(await ws.recv())
                if event["type"] == "media.ack":
                    acked.add(event["sequence"])
                elif event["type"] == "window.result":
                    assert event["status"] == "complete" and event["contract_version"] == 3, event
                    assert event["evidence_mode"] == "video_only" and event["audio_status"] == "missing", event
                    assert isinstance(event["events"], list), event
                    result = event
                elif event["type"] == "error":
                    raise RuntimeError(event)
            assert acked == set(range(1, 25)), acked
            await ws.send(json.dumps({"type": "session.close"}))
            while json.loads(await ws.recv())["type"] != "session.closed":
                pass
        print(result["window_sequence"], result["events"])


asyncio.run(main())
```

## Action Recall

### 入口和输入

Agent 直连 `WS /v1/action-recall`，同一路径的 JSON `POST` 可验证命名输入。两种入口及 `GET /health` 使用 `SGLANG_OMNI_ACTION_DECISION_TOKEN`。健康结果中的 `ok` 和 `runtime.startup_warmup.ready` 都为 `true` 后再发真实请求。

| 业务请求的 `mode` | 输入字段与传输 |
| --- | --- |
| `user_reaction` | `user_input` 使用 `{"text":"..."}` 或 `{"audio":{"data":"<base64>","format":"wav"}}`。走 WS 二进制上传时，省略 `user_input`，并用 `kind="audio"`、`evidence_role="user_audio"` |
| `action_request` | `user_input.text` 是明确动作指令，例如“点一下头” |
| `avatar_speech` | `avatar_current` 为当前角色文本或音频，可加 `avatar_history`、`user_input` 提供历史及本轮用户上下文 |
| `decision` | 同一 Recall WS 的带图格式。提供 `session_id`、`turn_id`、`decision_point_id`、`turn_origin=user`、`runtime_context`，带原始用户文本或音频，并附最多 5 帧 `user_camera` |

业务请求还包含以下字段。HTTP 直接发送 JSON。WS 把同一个业务对象放在 `type="request.start"` 的 `payload` 字段。

| 字段 | 类型与含义 |
| --- | --- |
| `channel` | 必填字符串，`"body"` 或 `"expression"` |
| `character_prompt` | 角色提示词，使用非空字符串 |
| `prompt_snapshot` | 必填对象，使用当前 Action Knowledge 发布快照 |
| `request_id` | 字符串。WS 使用传输层请求 ID，业务对象内也填写时与外层保持一致。命名格式的 HTTP 调用省略该字段时由服务生成 |
| `allowed_candidate_ids` | 可选字符串数组。省略时按当前通道的服务目录取候选。传入时至少一个、无重复，均属于该通道。Agent 按角色发送已审核的子集 |

命名格式的音频对象含 `data` 和可选 `format`。默认 `"wav"`，也可用 `"pcm_s16le"` 发送 base64 编码的 16 kHz、单声道、16 位小端 PCM。使用二进制帧时，音频字节在下一帧，头中填写实际 `encoding`。

`mode="decision"` 额外支持 `language`、`turn_origin`、`channel_enabled` 和 `prohibited`，省略时分别为 `"zh-CN"`、`"user"`、`true` 和 `false`。调用模型时，服务要求生成两个 token，使用 `temperature=0`、`top_p=1`、`seed=0`。

### 最小请求与预期回执（HTTP 文本）

设置 `ACTION_HTTP_URL`、`ACTION_TOKEN`、`ACTION_SNAPSHOT`。地址填完整的 `http://<候选主机>:<端口>/v1/action-recall`，`ACTION_SNAPSHOT` 是快照 JSON 文件。预期返回 Body 通道结果、候选 ID、动作结果和与请求一致的发布回执。样例允许 `execute` 或 `no_action`，实际动作取决于候选目录和模型输出。

```bash
set -o pipefail
jq -n --slurpfile snapshot "$ACTION_SNAPSHOT" '{
  mode: "user_reaction",
  channel: "body",
  character_prompt: "自然地回应用户",
  user_input: {text: "你好"},
  prompt_snapshot: $snapshot[0]
}' | curl -fsS "$ACTION_HTTP_URL" \
  -H "Authorization: Bearer $ACTION_TOKEN" \
  -H 'Content-Type: application/json' --data-binary @- |
  jq -e --slurpfile snapshot "$ACTION_SNAPSHOT" '
    select(.channel == "body" and (.outcome == "execute" or .outcome == "no_action"))
    | select((.candidate_id | type) == "string" and (.candidate_id | length) > 0)
    | select(.prompt_release_id == $snapshot[0].release_id and .prompt_bundle_sha256 == $snapshot[0].bundle_sha256)'
```

### 带图 Worker v2 请求

带图请求的 `payload` 如下。`decision` 格式的候选约束用服务目录的规范 ID。Body 未知上一动作时使用 `last_dispatched_action: null`。将示例里的 `prompt_snapshot` 空对象替换成完整快照。发完 `request.start` 和收到 `request.ready` 后，按通用 v2 头上传 JPEG，`kind="image"`、`evidence_role="user_camera"`。携带音频时用 `kind="audio"`、`evidence_role="user_audio"`。

```json
{
  "mode": "decision",
  "request_id": "action-camera-01",
  "session_id": "session-01",
  "turn_id": "turn-01",
  "decision_point_id": "point-01",
  "channel": "body",
  "turn_origin": "user",
  "text": "你好",
  "character_prompt": "自然地回应用户",
  "runtime_context": {
    "prompt_profile": "persona-audio-window-v2",
    "persona_revision": "persona-recall-v3",
    "decision_mode": "user_request",
    "last_dispatched_action": null
  },
  "prompt_snapshot": {}
}
```

### 内部处理

1. 解析请求并校验提示词快照、角色、证据和动作目录。命名格式兼容目录候选 ID 或动作码，随后归一为模型使用的候选 ID。带图格式由 Agent 提供规范 ID。
2. 按通道和角色可用候选构造模型输入，加入角色、当前证据、允许动作、动作上下文和 Knowledge 规则。通道禁用等明确分支可直接返回控制候选。
3. Thinker 在该通道候选的两 token 动作码范围内解码。服务将动作码映射为候选、标签和通道占用。Body 与 Expression 是两个独立逻辑请求，staging 共用同一 GPU Worker，调度上限为 2。每条 WS 可同时保留 4 个正在上传或在途的逻辑请求。
4. Agent 依据动作占用处理双路结果并负责派发。Timeline 的固定事件动作由 Agent 按策略直接选定。

### 输出、错误和取消

| 返回 | 字段与语义 |
| --- | --- |
| 命名格式结果 | `request_id`、`channel`、`candidate_id`、`code`、`label`、`outcome`、`occupies_channels`、`prompt_release_id`、`prompt_bundle_sha256` |
| `decision` 结果 | 同样提供上述字段，另外回显会话及决策 ID，并返回 `action_id`、`token_ids`、`deterministic`、`model_invoked`、`reason_code`、模型及目录版本、`elapsed_ms` 等 |
| `outcome` | Body 为 `execute` 或 `no_action`，Expression 为 `apply` 或 `keep`。两个通道都可以返回 `unsupported`。结合 `occupies_channels` 使用 |
| HTTP 错误 | Bearer 错误返回 `404`，请求体过大返回 `413`，输入或快照无效返回 `422` |
| WS 错误 | 用 `request_id` 匹配 `error`。校验失败为 `invalid_request`，取消清理失败为 `cancel_failed` |

鉴权失败先核对两端 Bearer。启动健康检查先看预热是否就绪，`422` 或 `invalid_request` 再核对候选 ID、通道、媒体标签和快照绑定。Body 的角色说话窗口若收到全静音音频，可能返回中性注视，`reason_code=silent_avatar_audio_safe_body`；低音量语音仍按正常推理处理。

WS 成功结果封装在 `{"type":"response.completed","request_id":"...","response":{...}}`。以下是紧凑输出的示意，实际候选由已发布目录与模型结果决定。

```json
{
  "request_id": "action-demo-01",
  "channel": "body",
  "candidate_id": "<服务目录中的候选 ID>",
  "code": "<动作码>",
  "label": "<动作标签>",
  "outcome": "execute",
  "occupies_channels": [],
  "prompt_release_id": "<快照发布 ID>",
  "prompt_bundle_sha256": "<快照摘要>"
}
```

带图超时后发 `{"type":"request.cancel","request_id":"action-camera-01"}`。收到该 ID 的 `request.cancelled` 后可用新 ID 重发该通道的纯音频请求。收到 `cancel_failed` 时停止该通道的重发，继续处理另一通道的结果。 [服务入口及引擎](../../sglang_omni/serve/action_decision/service.py) · [命名格式解析](../../sglang_omni/serve/action_decision/simple_audio.py) · [候选目录](../../sglang_omni/serve/action_decision/catalog.py)

### 带图直连探针

将上面的 `decision` 业务请求保存到 `ACTION_CAMERA_PAYLOAD` 所指的本地 JSON，填入真实快照。还需设置 `ACTION_WS_URL`、`ACTION_TOKEN`、`JPEG_FRAME`，并安装 `websockets`。

```python
import asyncio
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from websockets.asyncio.client import connect


async def main():
    payload = json.loads(Path(os.environ["ACTION_CAMERA_PAYLOAD"]).read_text())
    frame = Path(os.environ["JPEG_FRAME"]).read_bytes()
    request_id = uuid4().hex
    payload["request_id"] = request_id
    headers = {"Authorization": f"Bearer {os.environ['ACTION_TOKEN']}"}
    async with connect(os.environ["ACTION_WS_URL"], additional_headers=headers, proxy=None) as ws:
        async with asyncio.timeout(30):
            await ws.send(json.dumps({
                "type": "request.start", "contract_version": 2,
                "request_id": request_id, "payload": payload,
            }))
            ready = json.loads(await ws.recv())
            assert ready["type"] == "request.ready" and ready["request_id"] == request_id, ready
            await ws.send(json.dumps({
                "type": "input.media", "request_id": request_id, "media_id": "camera-1",
                "kind": "image", "evidence_role": "user_camera", "encoding": "image/jpeg",
                "start_ms": 0, "end_ms": 1, "payload_bytes": len(frame),
                "checksum": "sha256:" + hashlib.sha256(frame).hexdigest(),
            }))
            await ws.send(frame)
            ack = json.loads(await ws.recv())
            assert ack["type"] == "input.media.ack" and ack["request_id"] == request_id, ack
            await ws.send(json.dumps({"type": "request.commit", "request_id": request_id}))
            completed = json.loads(await ws.recv())
            assert completed["type"] == "response.completed" and completed["request_id"] == request_id, completed
            result = completed["response"]
            assert result["prompt_release_id"] == payload["prompt_snapshot"]["release_id"]
            assert result["prompt_bundle_sha256"] == payload["prompt_snapshot"]["bundle_sha256"]
            assert result["channel"] == payload["channel"] and result["candidate_id"], result
            print(result["outcome"], result["candidate_id"], result["code"])


asyncio.run(main())
```

## Reply

### 入口和输入

Agent 从 Gateway 发 `stage=reply`，Gateway 使用 Worker WS `/v1/chat/completions/realtime`。Worker 支持 HTTP `POST /v1/chat/completions`，用于运维侧直连验证，也供 Router CPU 前端调用。Staging 的 Reply Worker 由私网保护。健康入口为 `GET /health`。

| Reply 业务请求字段 | 省略时 | 用途 |
| --- | --- | --- |
| `messages` | 必填 | 消息数组。Agent 在这里传人设、全局规则、上下文、用户输入和工具结果 |
| `model` | Worker 启动时的模型名 | staging 为 `qwen3-omni-reply-unified-5a8827aa` |
| `request_id` | HTTP 自动生成，Worker WS 使用外层请求 ID | 可在业务对象内提供推理请求标识。WS 的回执按外层 `request_id` 关联 |
| `stream` | `false` | Agent 流式场景显式传 `true` |
| `modalities` | `["text"]` | 输出类型。语音交付另见 Gateway 语音阶段 |
| `temperature`、`top_p`、`top_k`、`min_p` | `1.0`、`1.0`、`-1`、`0.0` | Worker API 的采样参数。`top_k=-1` 表示不限制 top-k |
| `repetition_penalty`、`stop` | `1.0`、`[]` | 复读惩罚及额外停止字符串 |
| `max_completion_tokens`、`max_tokens` | 两者均省略时使用模型默认 | 优先读取 `max_completion_tokens`。标准 Qwen3 Thinker 的生成上限回退值为 `2048` |
| `audios`、`images`、`videos` | 无 | HTTP 直连时的媒体来源数组。Agent 经 Gateway 使用阶段消息的 `media_refs`，Gateway 转成 Worker v2 的二进制上传 |

上面是 Worker 在请求省略参数时使用的值。Agent 可按业务显式发送采样参数。下方示例的 `max_tokens=64` 用于限制探针生成长度。

### 最小请求与预期回执（HTTP 流式）

设置 `REPLY_HTTP_URL`，例如 `http://<候选主机>:<端口>/v1/chat/completions`。预期 HTTP 200、至少一个非空 `choices[0].delta.content`，最后收到 SSE 的 `data: [DONE]`。经 Gateway 调用时使用 [Gateway 探针](#gateway)。

```bash
curl -fsSN "$REPLY_HTTP_URL" -H 'Content-Type: application/json' --data-binary @- <<'JSON'
{
  "model": "qwen3-omni-reply-unified-5a8827aa",
  "messages": [
    {"role":"system","content":"请简短回复。"},
    {"role":"user","content":"用一句话打个招呼。"}
  ],
  "modalities": ["text"],
  "max_tokens": 64,
  "stream": true
}
JSON
```

### 内部处理

1. HTTP 解析 OpenAI 请求。Worker WS 则等媒体上传完成和 commit，再把媒体补进对应模型输入、校验请求。
2. 将消息、采样参数和媒体转为 `GenerateRequest`。Qwen3-Omni 流水线预处理文本，按需编码音视频，再交给 Thinker 调度和生成。当前 Reply Worker 也处理 Router 转来的单 token 分类请求。
3. 回复服务交付文本，语音链根据 Agent 的输出路径接 TTS。Gateway 合成时由语音阶段单独发 PCM 回执。

### 输出和错误

| 模式 | 读取方式 |
| --- | --- |
| HTTP 非流式 | JSON `chat.completion`，正文在 `choices[0].message.content`，可读取 `finish_reason` 和 `usage` |
| HTTP 流式 | SSE `data:` 事件，正文在 `choices[0].delta.content`，最后为 `data: [DONE]` |
| Worker WS 流式 | `type="response.delta"` 的 `response` 字段包含 OpenAI chunk。`type="response.completed"` 的 `response` 是空对象。客户端使用已收到的增量拼接文本 |
| Gateway WS | `type="stage.delta"` 的 `response` 字段包含同样的 OpenAI chunk。用 `request_id` 匹配阶段请求，成功结束看 `type="stage.completed"` |

示例为 Gateway 收到的一条正文增量。

```json
{
  "type": "stage.delta",
  "request_id": "reply-demo-01",
  "response": {
    "id": "chatcmpl-reply-demo-01",
    "object": "chat.completion.chunk",
    "created": 1796170000,
    "model": "qwen3-omni-reply-unified-5a8827aa",
    "choices": [{"index":0,"delta":{"content":"你好！"},"finish_reason":null}]
  }
}
```

HTTP `422` 或 WS 校验错误先查模型名、消息和媒体格式。建连正常但没有正文时，先确认 Worker 直连是否有非空增量，再按 `request_id` 对照 Gateway 收发。已有文本但浏览器迟迟未起声时，分别记录请求 commit、第一条非空增量、模型完成、首个 PCM、RTC 发送和浏览器播放。 [HTTP 与 WS 实现](../../sglang_omni/serve/openai_api.py) · [OpenAI 请求与结果结构](../../sglang_omni/serve/protocol.py)

## Router

### 入口和输入

Agent 发 Gateway `stage=classifier`。上游 `WS /v1/task-classification/realtime` 用 `SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN`。直连 HTTP `POST /v1/task-classification` 使用相同 Bearer，输入为 `application/msgpack`，输出为 JSON。带 Bearer 的 `GET /health` 应显示 `turn-router.v7` 和 profile `v1.0`。

| 字段 | 取值与含义 |
| --- | --- |
| `contract_version`、`router_profile` | 必填整数 `7`。可选字符串 `"v1.0"`，省略时默认为该值 |
| `request_id`、`session_id`、`turn_id` | 字符串关联请求，`identity_epoch`、`input_revision` 为非负整数 |
| `text`、`media` | 文本场景提供非空 `text` 和空数组。原始音频场景提供 `text=null` 与一段原始用户音频。WS 通过 v2 上传，HTTP 在媒体对象的 `payload` 放 MessagePack 二进制 |
| `router_history` | 必填对象数组，首轮传 `[]` |
| `brain1_capabilities`、`brain2_capabilities` | 必填非空字符串，保留在 v7 请求结构中。用于组装模型提示的能力范围取自快照的 `mcp_scope` 和 `multimodal_scope` |
| `has_active_agent`、`pending_confirmation`、`follow_up_required` | 三个布尔字段均需显式发送，无对应状态时传 `false` |
| `prompt_snapshot` | 必填对象，Agent 下发 Router 规则。包含系统提示、MCP 与多模态范围及各项摘要 |

音频媒体对象包含字符串 `media_id`、`kind="audio"`、`encoding`、`checksum` 和整数毫秒 `start_ms`、`end_ms`。HTTP 在 `payload` 放原始字节。WS 按 v2 上传时填写 `evidence_role="user_audio"`。推荐使用 WAV，或用 `"pcm16"` 表示 16 kHz、单声道裸 PCM，由 Router 封装成 WAV。视频输入走需要多模态的后续阶段，路由请求本身只使用文本或原始用户音频。

### 最小请求与预期回执（Router v7）

设置 `ROUTER_HTTP_URL`、`ROUTER_TOKEN`、`ROUTER_SNAPSHOT`。地址填完整的 `http://<候选主机>:<端口>/v1/task-classification`，快照是本地 JSON。探针用同一提示词发布验证四类文本，逐条检查路由码、双标志及目标。用例中提到的画面是后续阶段要使用的证据；此处发送的是实际的文本型 Router 请求，`media=[]`。工具用例只验证分类结果。

```python
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import msgpack

snapshot = json.loads(Path(os.environ["ROUTER_SNAPSHOT"]).read_text())
headers = {
    "Authorization": f"Bearer {os.environ['ROUTER_TOKEN']}",
    "Content-Type": "application/msgpack",
}
cases = (
    ("普通问候", "你好，请用一句话回复。", 0, False, False, "direct", "BRAIN1"),
    ("工具请求", "查一下明天北京天气，需要带伞吗？", 1, True, False, "delegate", "BRAIN2"),
    ("只需要画面", "这个手势是什么意思？", 2, False, True, "direct", "BRAIN1"),
    ("需要画面和工具", "查一下这个地方的天气。", 3, True, True, "delegate", "BRAIN2"),
)
with httpx.Client(timeout=30, trust_env=False) as client:
    for label, text, code, needs_mcp, needs_multimodal, route_token, route in cases:
        request_id = uuid4().hex
        payload = {
            "contract_version": 7, "router_profile": "v1.0",
            "request_id": request_id, "session_id": f"router-smoke-{request_id}",
            "turn_id": "turn-1", "identity_epoch": 1, "input_revision": 1,
            "text": text, "media": [], "router_history": [],
            "brain1_capabilities": "普通聊天和简单问答",
            "brain2_capabilities": "查天气、搜索及其他外部工具",
            "has_active_agent": False, "pending_confirmation": False,
            "follow_up_required": False, "prompt_snapshot": snapshot,
        }
        response = client.post(os.environ["ROUTER_HTTP_URL"], headers=headers,
                               content=msgpack.packb(payload, use_bin_type=True))
        response.raise_for_status()
        result = response.json()
        assert result["contract_version"] == 7 and result["request_id"] == request_id, result
        assert result["route_code"] == code, (label, result)
        assert result["needs_mcp"] is needs_mcp and result["needs_multimodal"] is needs_multimodal, (label, result)
        assert result["route_token"] == route_token and result["route"] == route, (label, result)
        print(label, request_id, code, needs_mcp, needs_multimodal, route_token, route)
```

### 内部处理

1. CPU 前端校验 v7、profile、请求版本和快照。将本轮输入、历史、状态、MCP 范围和多模态范围组装为模型提示。原始音频模式附带一段音频。
2. staging 的 CPU 前端 `18216` 通过 HTTP 调用 Reply Worker `18205/v1/chat/completions`，按温度 0 和最多 1 个新 token 生成分类码。前端启动参数 `--brain-url` 指向该 Reply 接口；Task Brain `18247` 由 Gateway 的 `stage=brain` 单独调用。
3. 路由层严格校验分类码，再派生能力标志和下一步路由。Agent 使用结果决定是否进入 Task Brain 或直接回复。

### 输出和错误

| `route_code` | `needs_mcp` | `needs_multimodal` | `route_token` / `route` | Agent 下一步 |
| --- | --- | --- | --- | --- |
| 0 | false | false | `direct` / `BRAIN1` | 直接请求 Reply |
| 1 | true | false | `delegate` / `BRAIN2` | Task Brain 规划，Agent 执行工具，Reply 使用结果 |
| 2 | false | true | `direct` / `BRAIN1` | 绑定本轮画面证据，再请求 Reply |
| 3 | true | true | `delegate` / `BRAIN2` | 绑定多模态证据，再规划和执行工具，最后生成回复 |

HTTP 直接返回 JSON。WS 返回 `type="response.completed"`，其中 `response` 字段含相同的结果对象。除上表字段，还回显请求、会话、轮次、`identity_epoch`、`input_revision` 和 `contract_version`，并给出 `model_id`、`model_version`、`response_locale`、`output_directive`、`task_directive`、`media_directive`、`request_cue`。本 profile 的标准路由分别返回 `keep`、`keep`、`none` 和 `null` 作为四个指令或提示字段。

```json
{
  "contract_version": 7,
  "request_id": "router-demo-01",
  "session_id": "router-smoke",
  "turn_id": "turn-1",
  "identity_epoch": 1,
  "input_revision": 1,
  "route_token": "delegate",
  "route": "BRAIN2",
  "route_code": 1,
  "needs_mcp": true,
  "needs_multimodal": false,
  "output_directive": "keep",
  "task_directive": "keep",
  "media_directive": "none",
  "response_locale": "zh-CN",
  "request_cue": null,
  "model_id": "qwen3-omni-gpu3-task-decision",
  "model_version": "omni-turn-router-v1.0"
}
```

HTTP `400` 查 MessagePack 编码，`413` 查报文上限，`422` 查 v7 请求和提示词绑定。若返回 `502` 或分类超时，对照 `18216` 和 `18205` 的请求日志，确认是非法分类码、共享 Worker 排队还是上游调用失败。若直连正常、经 Gateway 失败，查 `classifier` 上游地址及 Bearer。WS 失败时按 `request_id` 读取 `error`。 [接口和解析](../../sglang_omni/serve/task_classification/service.py) · [模型输入](../../sglang_omni/serve/task_classification/client_model.py) · [路由转换](../../sglang_omni/serve/task_classification/pipeline.py) · [staging 启动入口](../../deploy/staging_router_frontend.py)

### 隔离模型实测（路由 2 和 3）

2026-12-03 在 15 号机用 `30e8226f`、Qwen3-Omni FP8 Reply Worker 和 Router v7 / `v1.0` 各跑一次。通过回环 Gateway 发送 `stage=classifier`。两条都是新会话的文本请求，`payload.contract_version=7`、`media=[]`、`media_refs=[]`、`router_history=[]`，三个任务状态字段均为 `false`。快照来自 42110 的 Knowledge 验收归档，发布 ID 为 `sglang_omni_router_v1_0_d856cf01d3da4dd9a196d0424a77f4f3`，摘要为 `d7391d5fcb97c74dc638045f0b30ac703a72f79adccc6b2a6ed6446c434024c4`。

| 请求 `payload.text` | 预期 `route_code` / `needs_mcp` / `needs_multimodal` | 实际回执 | 发出阶段请求到完成 |
| --- | --- | --- | --- |
| 这个手势是什么意思？ | `2 / false / true` | `2 / false / true`，`direct / BRAIN1`，`stage.completed` | 230.2 ms |
| 查一下这个地方的天气。 | `3 / true / true` | `3 / true / true`，`delegate / BRAIN2`，`stage.completed` | 85.4 ms |

请求 ID 分别为 `78b480068b204edebddc97e171312d67` 和 `dcb9a5440bfd447f93ca19ff13ac71f6`，v7 回执均正确回显。耗时是单次样例的 Gateway 往返时间。带画面和真实工具的验证见下节。

### 隔离实拍链路（路由 2 和 3）

2026-12-03 在 15 号机用 Agent `f456259` 及配套 Brain core，经回环 Gateway 调用真实 FP8 Worker。Omni 运行代码以 `30e8226f` 为基线，隔离 Task Brain 带现有 grammar 修复。两条输入各含一帧天安门实拍 JPEG 和合成中文测试语音，经 Agent 的媒体入口及语音提交链路进入会话。图片缩到 `672×896` 并移除 EXIF，JPEG SHA-256 为 `6fd14c0f13531b6baf718d24a5503ad8d5292baca4cd45931aa8bb652ec5d9be`。 [实拍来源（Wu Huanqi）](https://commons.wikimedia.org/wiki/File:The_Gate_of_Heavenly_Peace.jpg) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

| 语音输入 | 画面实际送达与处理顺序 | Agent 最终文本 |
| --- | --- | --- |
| 请看画面，这是什么地方？ | Router `2 / false / true`。Agent 上传 `user_camera` JPEG，收到 `media.ack`，正式 Reply 请求引用该帧并完成 | 这里是天安门广场。 |
| 帮我查一下画面里这个地方明天的天气。 | Router `3 / true / true`。Task Brain 的规划和工具后续请求均引用该帧。Brain 先给出 `weather.lookup`（`city=天安门`，`date=明天`），Agent 实际调用地图地理编码和天气预报，再将已确认天气事实交给最终 Reply。最终 Reply 的 `media_refs` 为空 | 天安门明天天气晴朗，气温在-1℃到9℃之间，降水概率为0%，适合出行。 |

两条均收到 `stage.completed` 及 Agent 文本完成回执，任务状态为 `completed`。路由 `2` 的正式 Reply 请求 ID 为 `response-ecc21021888a466a8b128496d0e30209:reply`；路由 `3` 的首次 Brain 请求 ID 为 `brain-inference-27625279721c4395b63208f522137e3b`，最终 Reply 请求 ID 为 `response-f598d86f30284a7aacedbb8a69666b4f:reply`。路由 `3` 的实际天气回执对应 `2026-12-04`，最低 `-1.09℃`、最高 `9.14℃`、降水概率 `0%`，最终文本采用整数温度。验收收口为 Agent 文本完成，语音合成、RTC 和浏览器播放单独验收。

## Gateway

### 输入、输出与转发

Agent 连接 `WS /v1/inference-session`。首包 `session.open` 带 `contract_version=4`、`session_id`，可带 `root_session_id`、`agent_session_id`。服务返回 `session.ready` 和初始阶段状态。用于 GPU 推理的 Bearer 由 Gateway 在连接对应上游时注入。

| 消息的 `type` | 字段与含义 |
| --- | --- |
| `media.put` | JSON 头包含 `media_id`、`kind`、`evidence_role`、`start_ms`、`end_ms`、`encoding`、`payload_bytes` 和 `checksum`。紧接着发二进制帧，等 `media.ack` 再引用。可选正整数 `upload_seq` 在连接内逐次递增，重传也使用新序号。Gateway 在每次回执中原样返回该序号，缓存和 Worker 仍使用原媒体标识。旧版 Gateway 无序号时，按该连接的上传顺序逐条匹配回执，包括已取消的上传。 |
| `stage.request` | 必填 `stage`、会话内唯一 `request_id`、业务对象 `payload`。可选 `media_refs`（字符串数组，默认空）和 `log_context` |
| `stage.accepted` | 确认接受此阶段及请求 ID，后续多个阶段可以交错返回 |
| `stage.delta` / `stage.completed` | 使用 `request_id` 关联，业务返回在 `response`。流式文本从增量拼接 |
| `stage.error` | 带 `request_id`、`code`、`detail` 和 `retryable`，常见为 `unknown_media_ref`、`timeout`、`provider_unavailable` |
| `stage.cancel` | 带目标 `request_id`。运行中的阶段取消后返回 `stage.cancelled`。目标已无活动任务时返回 `request.cancelled` |
| `stage.availability` | 阶段连通状态变化，带状态版本。通过实际请求检查推理可用性 |
| `session.close` | 结束 Gateway 会话并清理阶段和媒体引用 |

Gateway 按会话缓存媒体并校验长度、SHA-256、时间区间及角色。随后根据 `stage` 选择上游，把引用转换为 Worker v2 的媒体上传，待每个 ACK 后提交请求。Gateway 逐条转发上游阶段结果，阶段超时和取消按请求处理。Router 与 Reply 分享一个 Reply Worker 调度池。动作和事件的 staging 主入口见上文。

Gateway 默认每会话缓存最多 `64` 个媒体项、`128 MiB`，单项上限 `32 MiB`。从 CLI 启动时，阶段超时默认 `60 秒`，staging 显式使用 `90 秒`。连接收包空闲超时为 `300 秒`。`/ready` 报告已配置的上游，实际工作状态以对应阶段的请求回执为准。 [启动参数与部署值](staging_omni_handoff.md#常用服务启动参数)

### 最小请求与预期回执（文本阶段）

`GATEWAY_WS_URL` 填候选的完整 WS 地址，例如 `ws://127.0.0.1:19213/v1/inference-session`。预期收到 `session.ready`（v4）、同请求的正文增量和 `stage.completed`。完成时累积正文必须非空。

```python
import asyncio
import json
import os
from uuid import uuid4

from websockets.asyncio.client import connect


async def main():
    request_id = uuid4().hex
    async with connect(os.environ["GATEWAY_WS_URL"], proxy=None) as ws:
        await ws.send(json.dumps({
            "type": "session.open", "contract_version": 4, "session_id": uuid4().hex,
        }))
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        assert ready["type"] == "session.ready" and ready["contract_version"] == 4, ready
        await ws.send(json.dumps({
            "type": "stage.request", "stage": "reply", "request_id": request_id,
            "media_refs": [],
            "payload": {
                "model": "qwen3-omni-reply-unified-5a8827aa",
                "messages": [{"role": "user", "content": "请用一句话打个招呼。"}],
                "stream": True, "modalities": ["text"], "max_tokens": 64,
            },
        }))
        chunks = []
        async with asyncio.timeout(30):
            while True:
                event = json.loads(await ws.recv())
                if event.get("request_id") != request_id:
                    continue
                if event["type"] in {"stage.error", "stage.cancelled"}:
                    raise RuntimeError(event)
                if event["type"] == "stage.delta":
                    for choice in event["response"].get("choices", []):
                        delta = choice.get("delta", {}).get("content")
                        if delta:
                            chunks.append(delta)
                if event["type"] == "stage.completed":
                    break
        text = "".join(chunks).strip()
        assert text, f"{request_id}: stage.completed without non-empty reply text"
        print(request_id, text)
        await ws.send(json.dumps({"type": "session.close"}))


asyncio.run(main())
```

### 最小请求与预期回执（语音阶段）

Gateway 的语音阶段连接外部 TTS。单次合成使用 `speech.request`，带独立 `request_id`、`text`、`voice`、`instruction`。Agent 可以逐请求设置说话风格，Gateway 将后三项分别写入 TTS 的 `text`、`speaker_id`、`instruct`。Agent 直连自建 CosyVoice 时使用固定的 `instruct2` 模式和「自然地说」指令。

设置同一个 `GATEWAY_WS_URL` 和 `TTS_VOICE`，后者填候选 TTS 中已注册的音色 ID。先等 `speech.accepted`，然后收到同请求的 `speech.audio.delta`，`seq` 从 0 递增；完成回执 `speech.audio.done` 的字节数和分块数应与实际 PCM 一致。

```python
import asyncio
import base64
import json
import os
from uuid import uuid4

from websockets.asyncio.client import connect


async def main():
    request_id = uuid4().hex
    expected_audio = {"format": "pcm16le", "sample_rate_hz": 24000, "channels": 1}
    async with connect(os.environ["GATEWAY_WS_URL"], proxy=None) as ws:
        await ws.send(json.dumps({"type": "session.open", "contract_version": 4, "session_id": uuid4().hex}))
        ready = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        assert ready["type"] == "session.ready" and ready["contract_version"] == 4, ready
        await ws.send(json.dumps({
            "type": "speech.request", "request_id": request_id, "text": "你好，这是语音验收。",
            "voice": os.environ["TTS_VOICE"], "instruction": "请放慢语速，清晰地说。",
        }, ensure_ascii=False))
        accepted = False
        audio_bytes = chunk_count = 0
        async with asyncio.timeout(65):
            while True:
                event = json.loads(await ws.recv())
                if event.get("request_id") != request_id:
                    continue
                kind = event["type"]
                if kind in {"speech.error", "speech.cancelled", "stage.error", "error"}:
                    raise RuntimeError(event)
                if kind == "speech.accepted":
                    accepted = True
                elif kind == "speech.audio.delta":
                    assert accepted and event["seq"] == chunk_count and event["audio"] == expected_audio, event
                    chunk = base64.b64decode(event["delta"], validate=True)
                    assert chunk and len(chunk) % 2 == 0, event
                    audio_bytes += len(chunk)
                    chunk_count += 1
                elif kind == "speech.audio.done":
                    assert accepted and chunk_count > 0 and event["audio"] == expected_audio, event
                    assert event["seq"] == chunk_count - 1 and event["chunk_count"] == chunk_count, event
                    assert event["audio_bytes"] == audio_bytes, (
                        f"{request_id}: PCM byte count mismatch, received {audio_bytes}, "
                        f"completion reported {event['audio_bytes']}"
                    )
                    break
        print(request_id, chunk_count, audio_bytes)
        await ws.send(json.dumps({"type": "session.close"}))


asyncio.run(main())
```

建连失败先查私网监听和 v4 握手。`stage.error` 按 `request_id`、`stage` 和错误码查对应上游；`unknown_media_ref` 核对上传 ACK、会话范围及缓存是否已淘汰。`speech.error` 先核对 TTS 地址、凭据、音色和超时，再对照 TTS HTTP 日志。PCM 已回传时，浏览器未起声应继续检查 RTC 和播放端。 [Gateway 实现](../../sglang_omni/serve/inference_gateway/app.py) · [TTS 客户端](../../sglang_omni/serve/inference_gateway/speech_synthesis.py)

## Task Brain

### 输入、处理和输出

Agent 在需规划任务步骤时经 Gateway 发 `stage=brain`。Worker 使用 `WS /brain/v1/chat/completions/realtime` 或 JSON `POST /brain/v1/chat/completions`，Bearer 为 `SGLANG_OMNI_TASK_BRAIN_TOKEN`。带凭据的 `GET /brain/health` 返回模型、契约和当前 admission 状态。

| 请求字段 | 省略时 | 类型与含义 |
| --- | --- | --- |
| `messages` | 必填 | 数组，元素使用 `role` 和 `content`。Agent 组装任务上下文、已发布的决策提示词、可用工具和参数约束 |
| `model` | Worker 启动时的模型名 | staging 为 `qwen3-omni-gpu3-task-decision` |
| `stream`、`modalities` | `false`、文本 | 显式传时使用 `false` 和 `["text"]`，阶段返回单条完成消息 |
| `temperature`、`top_p`、`top_k`、`min_p` | `0.0`、`1.0`、`-1`、`0.0` | 任务规划的采样参数 |
| `response_format` | 不启用 JSON Schema 约束 | 可用 OpenAI `json_schema`，服务将 schema 转给解码器。Agent 生产请求使用当前任务的具体 schema |
| `reasoning_effort` | `null` | 可省略或显式传 `"none"` |

HTTP 直接返回 `object="chat.completion"` 的结果对象。直连 WS 返回 `type="response.completed"`，同一结果对象在 `response` 字段。生成内容在该对象的 `choices[0].message.content`，类型是字符串。Agent 按 schema 解析，校验工具和参数后执行。

Worker 默认允许 `2` 个运行请求、`32` 个等待请求，HTTP 请求体上限为 `64 MiB`。排队满时 HTTP 返回 `429`，WS 返回 `type="error"`、`code="overloaded"`。HTTP 的 `Server-Timing` 返回 `queue` 和 `task_brain` 的毫秒时长。

Worker 校验格式并获取执行槽，将消息和 JSON Schema 交给 Thinker，模型依据约束生成结果，再由 Agent 做任务状态、权限、工具参数和结果校验。Task Brain 运行在独立 GPU，staging 发布的 Thinker 补丁让带 grammar 的批次走同步采样，完整挂载见 [部署交接](staging_omni_handoff.md)。 [实现](../../sglang_omni/serve/task_brain/service.py) · [结构化输出解析](../../sglang_omni/serve/structured_output.py)

### 最小请求与预期回执（结构化输出）

设置 `BRAIN_HTTP_URL` 和 `BRAIN_TOKEN`。同机候选的 URL 形如 `http://127.0.0.1:19247/brain/v1/chat/completions`。预期 HTTP 200，`choices[0].message.content` 可解析为 JSON，且城市为北京。真实工具执行和最终回复需再跑一条 Agent 任务。

```bash
set -o pipefail
curl -fsS "$BRAIN_HTTP_URL" \
  -H "Authorization: Bearer $BRAIN_TOKEN" \
  -H 'Content-Type: application/json' --data-binary @- <<'JSON' | jq -e '.choices[0].message.content | fromjson | select(.city == "北京" or .city == "北京市")'
{
  "model": "qwen3-omni-gpu3-task-decision",
  "messages": [
    {"role":"system","content":"提取用户要查询天气的城市，按 schema 输出。"},
    {"role":"user","content":"明天北京天气怎么样？"}
  ],
  "modalities": ["text"],
  "stream": false,
  "max_tokens": 48,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "weather_probe",
      "strict": true,
      "schema": {
        "type":"object",
        "properties":{"city":{"type":"string"}},
        "required":["city"],
        "additionalProperties":false
      }
    }
  }
}
JSON
```

认证失败先核对 Brain 和 Gateway 使用的 Bearer。HTTP `429` 或 `overloaded` 查 `/brain/health` 的执行和排队状态；JSON Schema 或生成失败时核对 runner、模型和 Agent 传入的 schema。结构化计划正确但没有最终回答时，接着查 Agent 的工具权限、真实执行结果和 Reply 的文本交付回执。
