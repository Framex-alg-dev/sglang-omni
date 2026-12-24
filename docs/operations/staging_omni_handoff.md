# Staging Omni 部署交接

本页记录 2026-12-03 核对的 8 号机 Omni（`10.199.0.9`）运行状态，Agent 接入以 staging `42000` 为基线。部署时分别固定运行时代码、镜像、权重、配置、动作目录和 Knowledge 发布。按清单记录每项版本及摘要。Agent、Knowledge、Omni 各服务和外部 TTS 的私网地址见 [运行环境与部署位置](environment.md#staging-服务所在机器)。

## 调用关系和运行版本

| 服务 | 业务用途 | Staging 调用路径 | 运行版本及资源 |
| --- | --- | --- | --- |
| 事件 Timeline | 观察用户动作和环境变化，供 Agent 判断是否触发 Sensor | Agent → `18218/v1/timeline`，直连 WS v3 | `30e8226f`，Event1115 FP8，GPU4 |
| 动作 Action Recall | 召回角色的身体动作和表情候选，供 Agent 派发 | Agent → `18249/v1/action-recall`，直连 WS v2 | `30e8226f`，R14 RetBlend50 FP8，GPU2 |
| 回复 Reply | 生成对话正文或工具结果的面向用户回复 | Agent → Gateway `stage=reply` → `18205/v1/chat/completions/realtime` | `30e8226f`，`reply` 角色，Qwen3-Omni FP8，GPU1 |
| 路由 Router | 判断本轮是否需要工具或多模态理解 | Agent → Gateway `stage=classifier` → `18216/v1/task-classification/realtime` | `30e8226f`，CPU 前端，v7 / `v1.0`，推理走 Reply 的 `18205/v1/chat/completions` |
| Gateway | 在同一会话内转发推理和语音请求，管理媒体引用、超时与取消 | Agent → `18213/v1/inference-session`，WS v4 | `30e8226f`，CPU，只监听 `10.199.0.9:18213` |
| Task Brain | 为复杂任务生成工具和参数，交给 Agent 校验并执行 | Gateway `stage=brain` → `127.0.0.1:18247/brain/v1/chat/completions/realtime` | GPU7，`ab9f01d1` 基线叠加 staging 专用 Thinker runner，和 Gateway 同宿主机 |

Staging 同一会话的 Router、Task Brain 和 Reply 复用一条 Gateway WebSocket。Action Recall 和 Timeline 用各自的连接。Gateway 也配置了动作上游，Agent 的日常动作召回走上表直连路径。Router 和 Reply 共享 `18205` 的推理资源。Gateway 的语音上游是外部 TTS `http://10.199.0.5:60001/v1/tts/stream`，切换 Omni 时保留相应的声音及授权配置。

Action、Timeline、Reply、Router 和 Gateway 使用同一份 `dev/genesis2.0` 运行时 `30e8226f`。Task Brain 按上表独立恢复。 [Omni PR #22](https://github.com/Framex-alg-dev/sglang-omni/pull/22)

### Router CPU 前端和 Task Brain

`18216` 是 staging 当前的 Router v7 服务入口。CPU 前端接收分类请求和提示词快照，将模型请求发给 `18205`，再把 `0–3` 转成路由和能力标志。启动脚本已在 Git，运行文件与 `deploy/staging_router_frontend.py` 相同。脚本参数 `--brain-url` 在 staging 实际指向 Reply HTTP `18205/v1/chat/completions`。若以后把该服务的职责迁入 Agent，验收 v7 请求、分类映射、超时降级和 Gateway 切流后再下线 `18216`。 [Router 启动入口](../../deploy/staging_router_frontend.py)

Task Brain 为 Agent 规划工具任务的下一步。例如 Router 判定天气查询需要 MCP 后，Task Brain 生成工具名和参数，Agent 校验并执行，Reply 根据结果生成用户看到的回答。

Task Brain 的 API、鉴权和并发控制已有 Git 实现，由 `decision-services` 角色挂载到 `/brain`。Staging 的 `18247` 另外从 `/home/ubuntu/task-brain-gpu7/` 挂载 `decision.yaml` 和 `thinker_model_runner.py`。该 runner 对带 grammar 的请求关闭解码 lookahead，保留 GPU 批处理。交接时把这两份文件和权重作为有版本的发布资产交付，按下文核对 runner 摘要，在候选环境验收 Agent 实际使用的任务 schema、工具执行和结果回传。 [Task Brain API](../../sglang_omni/serve/task_brain/service.py) · [服务启动入口](../../sglang_omni/serve/launcher.py)

### 模型权重路径

下表为 staging Omni 宿主机 `10.199.0.9` 的实际权重挂载。四个 GPU Worker 在容器内都从 `/model` 加载。新机器准备相同发布的权重目录后，将新路径只读挂载到 `/model`。

| 服务 | 服务模型名 | 宿主机权重目录 |
| --- | --- | --- |
| Action Recall `18249` | `c666-r14-mia-retblend-50-native-fp8` | `/data/nvme1/omni-42110-20261126/models/action-r14-retblend50-20261130` |
| Timeline Event `18218` | `event-1115-v1-fp8` | `/data/nvme1/omni-42110-20261126/models/event` |
| Reply `18205` | `qwen3-omni-reply-unified-5a8827aa` | `/data/nvme1/omni-42110-20261126/models/reply` |
| Task Brain `18247` | `qwen3-omni-gpu3-task-decision` | `/data/nvme1/xingmt_event_w1/codex_OMNI6621_20261110_v1/models/original_Omni_FP8/model_fp8` |

Router `18216` 通过 HTTP 调用 Reply `18205` 的权重。Gateway `18213` 转发请求。两个进程均在 CPU 上运行。

## Agent 接入配置

以下是 staging 连接形态。现有 Agent `42000` 在 `10.0.50.14` 上由 `stable-test-D.service` 启动。新环境按实际主机和端口替换，在 Agent 当前部署目录的私有配置中维护。 [staging Agent 启动入口](environment.md#staging-agent-的启动入口)

```dotenv
CHARACTER_INFERENCE_GATEWAY_WS_URL=ws://10.199.0.9:18213/v1/inference-session
CHARACTER_INFERENCE_GATEWAY_CHANNEL_ISOLATION_ENABLED=false
CHARACTER_TASK_CLASSIFICATION_ROUTER_PROFILE=v1.0
CHARACTER_ACTION_RECALL_URL=ws://10.199.0.9:18249/v1/action-recall
CHARACTER_ACTION_RECALL_CATALOG_PATH=backend/data/taxonomy4/action_recall_service_candidates_v10.json
CHARACTER_TIMELINE_DETECTION_URL=ws://10.199.0.9:18218/v1/timeline
CHARACTER_TIMELINE_DETECTION_MODE=active
CHARACTER_TIMELINE_DETECTION_MODEL_ID=event-1115-v1-fp8
```

| 调用 | 凭据对应关系 |
| --- | --- |
| Agent → Action | 双端使用部署已有的 `SGLANG_OMNI_ACTION_DECISION_TOKEN` |
| Agent → Timeline | Agent 的 `CHARACTER_TIMELINE_DETECTION_TOKEN` 对应服务的 `SGLANG_OMNI_TIMELINE_DETECTION_TOKEN` |
| Gateway → Router | `SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN` |
| Gateway → Task Brain | `SGLANG_OMNI_TASK_BRAIN_TOKEN` |
| Router → Reply Worker | Router 启动入口读取 `SGLANG_OMNI_TASK_BRAIN_TOKEN` 并随 HTTP 转发。当前 Reply Worker 在内网接受该路径 |
| Agent → Knowledge | Agent 以现有 `CHARACTER_REPLY_PROMPT_RUNTIME_TOKEN` 读取 Router、Action、Timeline 的 active 发布 |

私有配置由部署注入。保留 staging 已生效的 `CHARACTER_TIMELINE_PROACTIVE_TRIGGERS` 50 项。它是 Agent 侧主动触发白名单，Timeline 提示词快照另有完整的事件注册表和码本。将检测结果映射到固定动作、决定是否触发 Sensor，以及将固定动作和回复音频放入同一个 Sensor 任务，都在 Agent 侧完成。

### Knowledge 快照交接

Agent 加载 active 发布并发送 `prompt_snapshot`，Omni 校验对应的 schema 和摘要。以下接口里的 `prompt_snapshot` 示例值用占位符表示，联调时用 Agent 下发的完整对象替换。通用字段为 `consumer`、`release_id`、`bundle_sha256`、`binding`，其中 `binding` 包含 `assembly_contract`、`output_protocol`、`model_id`、`model_version`。

| 服务 | consumer | assembly_contract / output_protocol | 快照内容 |
| --- | --- | --- | --- |
| Timeline | `d_video_call.timeline.detection` | `d-timeline-detection-v1` / `event1115-code-v1` | `system_prompt`、`event_registry_json`、`event_codebook_csv`、`item_sha256` |
| Action | `d_video_call.action.decision` | `d-action-decision-v1` / `d-action-decision-response-v1` | `system_prompt`、`system_prompt_sha256` |
| Router | `sglang_omni.router.v1_0` | `turn-router-v1.0` / `turn-router-code-v1.0` | `system_prompt`、`mcp_scope`、`multimodal_scope`、`item_sha256` |

Reply 由 Agent 组装人设、规则和对话上下文，随 `messages` 下发。升级时用相同角色和输入核对实际消息及回复。

## 服务接口

[Staging Omni 服务接口与处理流程](staging_omni_interfaces.md) 包含请求字段、媒体帧、返回样例、服务内部处理和验证探针。

## 部署和恢复

Action、Timeline、Reply、Router 和 Gateway 文本通路曾在 15 号机的隔离端口用真实权重验收。新节点需要先取得下表的权重、匹配的 `/deps` 依赖快照、发布配置和私有凭据。完整 staging 接入还需要 Task Brain 的覆盖文件、语音上游以及 Agent 的端到端验收。

### 代码和配置版本

恢复当前 staging 时，使用上表的运行时和保存的私有配置。按本文复现该发布时，`REVISION` 固定为 `30e8226f`，Task Brain 继续使用其独立的运行时和发布资产。

| 服务 | 当前 staging 部署配置 |
| --- | --- |
| Reply | `SGLANG_OMNI_SERVICE_ROLE=reply`。保留预热和 HTTP、WebSocket completions |
| Gateway | 保留 Reply、Router、Brain、Recall 和 TTS 上游，已移除 `SGLANG_OMNI_GATEWAY_PERFORMANCE_URL` |
| Timeline | 显式配置 `direct-1115-v1` 和 `500` ms。`30e8226f` 的默认值与此一致 |

### 8 号机原样恢复

以下是 staging 运维入口。用 `status` 和 `check` 核对容器、镜像、运行时和挂载。按批准的维护窗口使用 `start <服务>` 恢复停止或缺失的容器。

```bash
cd /data/nvme1/omni-42110-20261126/staging-startup
sudo ./start.py status
sudo ./start.py check
# 角色：action、event、reply、router、gateway、uploader
```

### 运行代码与环境文件

在 Omni 宿主机 `10.199.0.9` 上，以下路径均相对于 `/data/nvme1/omni-42110-20261126/staging-startup`，表中标明绝对路径的项目除外。

| 用途 | 服务器路径 |
| --- | --- |
| 容器恢复入口 | `start.py` |
| Action、Timeline、Reply、Router、Gateway 的运行代码 | `release-30e8226-action-event/runtime/`，五个容器均将此 Git 发布快照只读挂载到 `/runtime`，目录内 `REVISION` 为 `30e8226f` |
| Router 的独立入口文件 | `release-30e8226-action-event/runtime/deploy/staging_router_frontend.py`，容器内挂载为 `/deploy/router_frontend.py` |
| 上述服务及 COS 上传器的私有环境 | `private/action.env`、`private/event.env`、`private/reply.env`、`private/router.env`、`private/gateway.env`、`private/uploader.env` |
| 容器启动规格 | `private/<角色>.json`，保存镜像、启动参数、挂载和 GPU 等容器配置 |
| Task Brain 独立发布 | 基础代码为 `release-ab9f01d1/runtime/`；独立启动脚本、环境和模型 YAML 分别为 `/home/ubuntu/task-brain-gpu7/start-patched.sh`、`/home/ubuntu/task-brain-gpu7/decision.env`、`/home/ubuntu/task-brain-gpu7/decision.yaml`，同目录提供 runner 覆盖文件 |
| COS 上传器的运行代码 | `/data/nvme1/omni-42110-20261126/runtime/action-batch-ab9f01d1-uploader/` |

`private/<角色>.env` 和 `private/<角色>.json` 的权限为 `0600`。凭据由部署节点注入。Task Brain 的原始容器规格在 `task-brain-gpu7-cutover/state.json`，`decision.env` 由其独立脚本加载。Agent `42000` 的环境配置位于另一台机器，见 [Agent 的启动与环境](environment.md#staging-agent-的启动入口)。

从 Git 升级时导出新的只读运行时，并用新容器规格重建。原容器的 `restart` 会沿用其原挂载和环境。保留旧规格和运行时便于回滚。当前 Event 与 Reply 的并发 YAML 分别是 `release-30e8226-event-limit1/timeline-1115.yaml` 和 `release-ab9f01d1-reply-limit4/reply.yaml`。

### 新机器部署

首次验收先用独立端口跑通 Action、Timeline、Reply、Router 和 Gateway。复现 staging 的工具链时，另按 Task Brain 的独立运行时、配置和权重准备 `18247`，并验收 Agent 到最终回复的完整链路。开始启动前记录以下发布输入。

| 交付项 | 核对内容 |
| --- | --- |
| 运行环境 | `REVISION=30e8226f`、下方镜像 ID、`/deps` 快照来源、GPU 型号与 UUID |
| 模型与配置 | 按下表记录各服务的权重目录、模型名、实际 YAML 路径与摘要，核对 Action 2、Timeline 1、Reply 4 |
| Agent 与测试输入 | Router、Action、Timeline 的 Knowledge 发布 ID 和摘要，Action 候选目录，测试 JPEG、PCM 和文本用例 |
| 验收输出 | 每次运行保留请求或会话 ID、服务版本、实际回执、耗时和失败日志路径，方便重跑与对照 |

1. 准备 Linux Docker、NVIDIA 容器运行时、下方离线镜像包以及匹配的依赖目录。staging 依赖来源为 8 号机 `/data/nvme1/omni-42110-20261126/deps`。按目录快照分发至目标机，容器内只读挂载为 `/deps`。已验收拓扑为 Action、Timeline、Reply 各独占一张 RTX PRO 5000 Blackwell 72 GB，Task Brain 在 staging 另外占一张卡。用 `nvidia-smi -L` 获取目标机的 GPU UUID。
2. 从仓库导出程序发布快照。`REVISION` 指向包含 `reply` 角色的交接提交。目标 `RUNTIME` 使用新目录。候选使用独立容器名、端口、缓存和日志目录。页面末尾的历史隔离验收使用 `3a3ca25e` 和当时的 `openai` 角色。
3. 准备与权重对应的运行 YAML、Timeline 的发布清单和提示词文件、Action 的候选目录和映射。运行配置及这些资产的来源见下表。Agent 请求用的 Knowledge 快照按前文准备。新的私有 env 由部署注入，权限设为 `0600`。

在持有验收镜像的发布节点生成交付包，随后通过内部制品分发渠道交付归档和校验文件。

```bash
set -euo pipefail
IMAGE=sha256:fe9196e5960d4f851c02aa7371378dae44a91a123c91935887a72284711645ad
cd "${IMAGE_BUNDLE_DIR:?镜像包输出目录}"
test "$(docker image inspect --format '{{.Id}}' "$IMAGE")" = "$IMAGE"
docker image save "$IMAGE" | gzip -1 > omni-staging-image.tar.gz
sha256sum omni-staging-image.tar.gz > omni-staging-image.tar.gz.sha256
```

在目标机先核对归档摘要，导入后核对本地镜像 ID。其余启动命令沿用同一个 `IMAGE`。

```bash
# 从仓库根目录执行，先设置 RUNTIME 为新的绝对目录。
set -euo pipefail
IMAGE=sha256:fe9196e5960d4f851c02aa7371378dae44a91a123c91935887a72284711645ad
: "${REVISION:?包含交接配置的 Git 提交}" "${RUNTIME:?目标运行时目录}"
(
  cd "${IMAGE_BUNDLE_DIR:?收到的镜像包目录}"
  sha256sum -c omni-staging-image.tar.gz.sha256
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker image load -i omni-staging-image.tar.gz
  fi
)
test "$(docker image inspect --format '{{.Id}}' "$IMAGE")" = "$IMAGE"
mkdir -p "$(dirname "$RUNTIME")"
mkdir "$RUNTIME"
git archive "$REVISION" sglang_omni sglang_omni_router framex_event_policy deploy pyproject.toml |
  tar -x -C "$RUNTIME"
git rev-parse "$REVISION" > "$RUNTIME/REVISION"
```

下表宿主机路径相对于 staging 的 `/data/nvme1/omni-42110-20261126`。迁到新机器时按相同容器内路径挂载发布资产。每个服务都用对应的私有 env，避免复制无关角色配置。

| 角色 | 关键挂载及模型参数 |
| --- | --- |
| Reply | `models/reply → /model`，`staging-startup/release-ab9f01d1-reply-limit4/reply.yaml → /state/reply.yaml`。并发 4，模型 `qwen3-omni-reply-unified-5a8827aa`，角色 `reply` |
| Event | `models/event → /model`，`staging-startup/release-30e8226-event-limit1/timeline-1115.yaml → /state/timeline-1115.yaml`，`state/model-release-1115.json → /state/model-release-v1.json`，`prompt/event → /prompt`，`artifacts/event → /event-artifacts`。并发 1，模型 `event-1115-v1-fp8`，角色 `timeline-detection` |
| Action | `models/action-r14-retblend50-20261130 → /model`，`staging-startup/release-r14-retblend50-20261130/action-state/action.yaml → /state/action.yaml`，`artifacts/action-v10-fixed210-no481-20261127 → /action-assets`。模型 `c666-r14-mia-retblend-50-native-fp8`，role `action-decision`。保留 `action_catalog.json`、`action_pair_token_map_current.json`、`action_pair_token_map_full.json` 和 `usage_scenarios/` |
| Task Brain | 前文的 FP8 权重挂到 `/model`。8 号机的 `/home/ubuntu/task-brain-gpu7/decision.yaml → /decision.yaml`，同目录的 `thinker_model_runner.py → /runtime/sglang_omni/model_runner/thinker_model_runner.py`。role `decision-services`，模型 `qwen3-omni-gpu3-task-decision`。同机时监听回环 `18247`，拆到另一台机器时显式更改 Gateway 上游 |
| Router | 以只读方式提供 `deploy/staging_router_frontend.py`。CPU 容器设置 Router 入站 token，并指向 Reply 的 HTTP completions |
| Gateway | CPU 容器按下面的配置设置监听、上游地址和对端凭据 |

复制上表的 YAML 到候选发布目录，`model_path` 保持为容器路径 `/model`。Reply YAML 目录名 `release-ab9f01d1-reply-limit4` 记录首次应用该并发配置的发布，Reply 的运行时代码仍取 `30e8226f`。Timeline 的 `model-release-1115.json` 与权重目录成套交付。保留文件字节内容，启动器会校验清单 SHA-256 和模型资产。Task Brain 当前挂载的 `decision.yaml` 摘要为 `c3396ed3c9c25ad65fd4b9bb0aa6aec6cf3ed008dec7e5ac90d7325d64e0aea7`，`thinker_model_runner.py` 摘要为 `3c8e258084c5b1332cd1794609a396ec979c9224f75d4fe4a252fd3ec1c1ef64`，两者均为 SHA-256。

#### 模型并发上限

在新部署的三份发布 YAML 中设置 `runtime_overrides.thinker.server_args_overrides.max_running_requests`。此值限制每个 Worker 的 Thinker 同时运行的请求数。Router 经 Reply Worker 做推理，也占用 Reply 的调度额度。

| Worker | Infra 隔离验收基线 | staging 当前运行配置 |
| --- | ---: | ---: |
| Action Recall | 2 | 2 |
| Timeline Event | 1 | 1 |
| Reply | 1 | 4 |

启动后可用以下命令读取容器内挂载的配置。`CONTAINER` 和 `MODEL_CONFIG` 沿用启动命令，`EXPECTED_THINKER_LIMIT` 对 Action、Timeline、Reply 分别填 `2`、`1`、`4`，或填本次隔离验收使用的值。

```bash
docker exec -i "$CONTAINER" python - "$MODEL_CONFIG" "$EXPECTED_THINKER_LIMIT" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
actual = config["runtime_overrides"]["thinker"]["server_args_overrides"]["max_running_requests"]
expected = int(sys.argv[2])
assert actual == expected, f"max_running_requests={actual}, expected {expected}"
print(f"max_running_requests={actual}")
PY
```

Reply 的 `32` 随 2026-09-20 拆分 Reply Worker 引入，原注释说明当时为两条会话和内部验证请求留余量。 [原 Reply 配置](../../deploy/config_reply_gpu.yaml)

#### 常用服务启动参数

| 环境变量 | 启动器默认值 | staging 部署值 |
| --- | --- | --- |
| `SGLANG_OMNI_ACTION_WARMUP` | `1`，开启 | `1` |
| `SGLANG_OMNI_ACTION_WARMUP_TIMEOUT_S` | `30` 秒 | `60` 秒 |
| `SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL` | `direct-1115-v1` | `direct-1115-v1` |
| `SGLANG_OMNI_TIMELINE_INFERENCE_INTERVAL_MS` | `direct-1115-v1` 为 `500` ms | `500` ms |
| `SGLANG_OMNI_TIMELINE_WINDOW_MS` | `10000` ms | 沿用默认值 |
| `SGLANG_OMNI_GATEWAY_REQUEST_TIMEOUT_SECONDS` | `60` 秒，阶段执行超时 | `90` 秒 |
| `SGLANG_OMNI_GATEWAY_IDLE_TIMEOUT_SECONDS` | `300` 秒，连接收包空闲超时 | `300` 秒 |
| `SGLANG_OMNI_GATEWAY_SPEECH_TIMEOUT_SECONDS` | `60` 秒，TTS HTTP 超时 | `60` 秒 |
| `SGLANG_OMNI_GATEWAY_ADAPTIVE_PLAIN_SPEECH` | `true` | `1`，开启 |
| `SGLANG_OMNI_TASK_BRAIN_MAX_CONCURRENCY` | `2`，同时执行上限 | 沿用默认值 |
| `SGLANG_OMNI_TASK_BRAIN_MAX_WAITING` | `32`，等待队列上限 | 沿用默认值 |

以上默认值取自各服务启动入口。Timeline v3 在分配 GPU 前检查 `direct-1115-v1`、500 ms 推理间隔和 10000 ms 历史窗口，并核对模型发布清单和权重。用 GPU4 系统服务部署时，从新版示例成套复制 env 和 YAML，使用实际 1115 权重及与其路径一致的清单。 [GPU Worker 启动器](../../sglang_omni/serve/launcher.py) · [GPU4 env 示例](../../deploy/gpu4-timeline.env.example) · [GPU4 YAML 示例](../../deploy/config_gpu4_timeline.example.yaml)

GPU Worker 用下面的 Docker 启动模板。`MODEL_YAML` 填候选机器上的 YAML 文件，`MODEL_CONFIG` 填上表的容器内路径。`ROLE_MOUNTS` 包含 YAML 及该角色的专用资产挂载。启用归档的 Worker 追加可写的 `/model-io` 挂载，并设置 `SGLANG_OMNI_MODEL_IO_ROOT=/model-io`。先创建需要写入的宿主机目录，再执行命令。

`ROLE` 填 `reply`、`action`、`event` 或 `brain`，源变量填候选机的绝对路径。按角色设置挂载后，在同一个 Bash 中执行后面的启动命令。

```bash
set -euo pipefail
ROLE_MOUNTS=(--mount "type=bind,src=$MODEL_YAML,dst=$MODEL_CONFIG,readonly")
case "${ROLE:?reply / action / event / brain}" in
  reply)
    ;;
  action)
    test -f "$ACTION_ASSETS/action_catalog.json"
    test -f "$ACTION_ASSETS/action_pair_token_map_current.json"
    test -f "$ACTION_ASSETS/action_pair_token_map_full.json"
    test -d "$ACTION_ASSETS/usage_scenarios"
    ROLE_MOUNTS+=(--mount "type=bind,src=$ACTION_ASSETS,dst=/action-assets,readonly")
    ;;
  event)
    test -f "$EVENT_PROMPTS/system_prompt.txt"
    test -f "$EVENT_MANIFEST"
    test -d "$EVENT_ARTIFACTS"
    ROLE_MOUNTS+=(
      --mount "type=bind,src=$EVENT_PROMPTS,dst=/prompt,readonly"
      --mount "type=bind,src=$EVENT_MANIFEST,dst=/state/model-release-v1.json,readonly"
      --mount "type=bind,src=$EVENT_ARTIFACTS,dst=/event-artifacts"
    )
    ;;
  brain)
    test -f "$BRAIN_RUNNER"
    ROLE_MOUNTS+=(
      --mount "type=bind,src=$BRAIN_RUNNER,dst=/runtime/sglang_omni/model_runner/thinker_model_runner.py,readonly"
    )
    ;;
  *)
    printf 'Unknown ROLE: %s\n' "$ROLE" >&2
    exit 2
    ;;
esac
```

```bash
set -euo pipefail
test -f "$MODEL_YAML"
test -f "$ROLE_ENV"
test -f "$RUNTIME/REVISION"
test -f "$MODEL_DIR/config.json"
test -d "$DEPS"
docker run -d --name "$CONTAINER" --network host --env-file "$ROLE_ENV" \
  --gpus "device=$GPU_UUID" --shm-size 8g \
  --mount "type=bind,src=$RUNTIME,dst=/runtime,readonly" \
  --mount "type=bind,src=$DEPS,dst=/deps,readonly" \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --mount "type=bind,src=$CACHE_DIR,dst=/cache" \
  --mount "type=bind,src=$LOG_DIR,dst=/var/log/framex" \
  --env PYTHONPATH=/runtime:/deps:/deps/nvidia_cutlass_dsl/dsl_packages \
  --env XDG_CACHE_HOME=/cache --env SGLANG_OMNI_REALTIME_LOG_DIR=/var/log/framex \
  --env SGLANG_OMNI_STRICT_PORT=1 --env FLASHINFER_DISABLE_VERSION_CHECK=1 \
  --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env "SGLANG_OMNI_VERSION=$(cat "$RUNTIME/REVISION")" \
  "${ROLE_MOUNTS[@]}" --entrypoint python "$IMAGE" \
  -m sglang_omni.cli serve --config "$MODEL_CONFIG" \
  --model-name "$MODEL_NAME" --host "$BIND_HOST" --port "$PORT" --log-level info
```

按角色在 `ROLE_ENV` 里填写下列值和前文对应的 Bearer。Action、Event、Reply 在该镜像和依赖快照上沿用 `SGLANG_OMNI_QWEN3_CHAT_TEMPLATE_MODEL=/model`、`SGLANG_OMNI_VISION_ATTENTION_BACKEND=sdpa`、`SGLANG_OMNI_GPU_RUNTIME_RESERVE_GIB=1.0`。更换镜像或依赖组合后需重新验收。

| 角色 | 环境变量 |
| --- | --- |
| Action | `SGLANG_OMNI_SERVICE_ROLE=action-decision`，`SGLANG_OMNI_MODEL_VERSION=c666-r14-mia-retblend-50-native-fp8`，`SGLANG_OMNI_ACTION_ARTIFACT_ROOT=/action-assets`，`SGLANG_OMNI_ACTION_USAGE_SCENARIO_ROOT=/action-assets/usage_scenarios`，`SGLANG_OMNI_ACTION_WARMUP=1`，`SGLANG_OMNI_ACTION_WARMUP_TIMEOUT_S=60`，`SGLANG_OMNI_SCOPED_RADIX_CACHE=1`。凭据 `SGLANG_OMNI_ACTION_DECISION_TOKEN` |
| Event | `SGLANG_OMNI_SERVICE_ROLE=timeline-detection`，`SGLANG_OMNI_MODEL_MANIFEST=/state/model-release-v1.json`，`SGLANG_OMNI_MODEL_VERSION=sha256:616bf7be76a0590761dc82839976cef18e848b5140d6a167f3148e8b7a87e643`，`SGLANG_OMNI_TIMELINE_MODEL_VERSION=1115_v1-checkpoint-6138-fp8`，`SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL=direct-1115-v1`，`SGLANG_OMNI_TIMELINE_INFERENCE_INTERVAL_MS=500`，`SGLANG_OMNI_TIMELINE_SYSTEM_PROMPT_PATH=/prompt/system_prompt.txt`，`SGLANG_OMNI_TIMELINE_ARTIFACT_MODE=events`，`SGLANG_OMNI_TIMELINE_ARTIFACT_ROOT=/event-artifacts`。凭据 `SGLANG_OMNI_TIMELINE_DETECTION_TOKEN` |
| Reply | `SGLANG_OMNI_SERVICE_ROLE=reply`，`SGLANG_OMNI_MODEL_VERSION=qwen3-omni-30b-a3b-fp8`，`SGLANG_OMNI_SCOPED_RADIX_CACHE=1`，`SGLANG_OMNI_ACTION_WARMUP=1` |
| Task Brain | `SGLANG_OMNI_SERVICE_ROLE=decision-services`，`SGLANG_OMNI_MODEL_VERSION=qwen3-omni-30b-a3b-fp8-prompted-v1`，`SGLANG_OMNI_TASK_BRAIN_MODEL_VERSION=task-brain-system-v2`。启动器要求同时提供 `SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN` 和 `SGLANG_OMNI_TASK_BRAIN_TOKEN` |

表中 Event 的 `SGLANG_OMNI_MODEL_VERSION` 是清单文件的 SHA-256，`SGLANG_OMNI_TIMELINE_MODEL_VERSION` 是协议返回的模型版本。更换发布时这两个值分别按对应来源更新。

Reply 的 HTTP 和 WebSocket completions 沿用现有接口，启动时照常执行评分和动作目录预热。`reply` 角色关闭 `/v1/action-scores` 和旧 `/v1/performance-control` 的 HTTP、WebSocket 入口。需要复用动作评分或 Performance Control 时，单独启动通用 `openai` 实例并直连对应接口。Performance Control 使用该实例的 `SGLANG_OMNI_PERFORMANCE_CONTROL_TOKEN`。

Reply 就绪后启动 Router。`ROUTER_ENTRY` 使用交接分支的 `deploy/staging_router_frontend.py`，也可使用 8 号机发布目录的同版文件 `staging-startup/release-ab9f01d1/router_frontend.py`。`REPLY_HTTP_URL` 填 Reply 的完整 `/v1/chat/completions` 地址，Router 私有 env 填分类入站和 Reply 转发使用的两项凭据。

```bash
ROUTER_ENTRY=${ROUTER_ENTRY:-"$RUNTIME/deploy/staging_router_frontend.py"}
docker run -d --name "$ROUTER_CONTAINER" --network host --env-file "$ROUTER_ENV" \
  --mount "type=bind,src=$RUNTIME,dst=/runtime,readonly" \
  --mount "type=bind,src=$DEPS,dst=/deps,readonly" \
  --mount "type=bind,src=$ROUTER_ENTRY,dst=/deploy/router_frontend.py,readonly" \
  --mount "type=bind,src=$ROUTER_LOG_DIR,dst=/var/log/framex" \
  --env PYTHONPATH=/runtime:/deps --env SGLANG_OMNI_REALTIME_LOG_DIR=/var/log/framex \
  --entrypoint python "$IMAGE" /deploy/router_frontend.py \
  --host "$BIND_HOST" --port "$ROUTER_PORT" --brain-url "$REPLY_HTTP_URL"
```

下列配置写入 `GATEWAY_ENV`。把监听地址换成 Gateway 所在节点的实际私网地址，同机 Agent 可用 `127.0.0.1`。Gateway 会话入口依赖网络隔离，部署时通过安全组或防火墙仅放行 Agent 节点。文件还需注入 `SGLANG_OMNI_TASK_CLASSIFICATION_TOKEN`、`SGLANG_OMNI_TASK_BRAIN_TOKEN` 和 `SGLANG_OMNI_ACTION_DECISION_TOKEN`。Task Brain 使用回环时 Gateway 需与它共用宿主机网络。复用旧部署的私有 env 时，移除 `SGLANG_OMNI_GATEWAY_PERFORMANCE_URL`，并让 Action Worker、Gateway 都省略 `SGLANG_OMNI_PERFORMANCE_CONTROL_TOKEN`。Action 的双路 Recall 继续使用动作服务凭据。

```dotenv
SGLANG_OMNI_GATEWAY_HOST=10.199.0.9
SGLANG_OMNI_GATEWAY_PORT=18213
SGLANG_OMNI_GATEWAY_CLASSIFIER_URL=ws://10.199.0.9:18216/v1/task-classification/realtime
SGLANG_OMNI_GATEWAY_REPLY_URL=ws://10.199.0.9:18205/v1/chat/completions/realtime
SGLANG_OMNI_GATEWAY_BRAIN_URL=ws://127.0.0.1:18247/brain/v1/chat/completions/realtime
SGLANG_OMNI_GATEWAY_BODY_URL=ws://10.199.0.9:18249/v1/action-recall
SGLANG_OMNI_GATEWAY_EXPRESSION_URL=ws://10.199.0.9:18249/v1/action-recall
SGLANG_OMNI_GATEWAY_SPEECH_URL=http://10.199.0.5:60001/v1/tts/stream
SGLANG_OMNI_GATEWAY_REQUEST_TIMEOUT_SECONDS=90
SGLANG_OMNI_GATEWAY_IDLE_TIMEOUT_SECONDS=300
SGLANG_OMNI_GATEWAY_SPEECH_TIMEOUT_SECONDS=60
SGLANG_OMNI_GATEWAY_ADAPTIVE_PLAIN_SPEECH=1
```

```bash
docker run -d --name "$GATEWAY_CONTAINER" --network host --env-file "$GATEWAY_ENV" \
  --mount "type=bind,src=$RUNTIME,dst=/runtime,readonly" \
  --mount "type=bind,src=$DEPS,dst=/deps,readonly" \
  --mount "type=bind,src=$GATEWAY_LOG_DIR,dst=/var/log/framex" \
  --env PYTHONPATH=/runtime:/deps --env SGLANG_OMNI_REALTIME_LOG_DIR=/var/log/framex \
  --entrypoint python "$IMAGE" -m sglang_omni.serve.inference_gateway
```

Gateway 的 `/ready` 和 v4 `session.ready` 公布 `classifier`、`brain`、`reply`、`body`、`expression`。旧 `performance` stage 请求会收到该请求的 `stage.error`。同一会话可以继续提交其他阶段。

支持 Reply 历史音频引用的 Gateway 在 `session.ready.reply_history_audio_bytes` 返回正整数的窗口上限。Agent 可在 `stage.request` 附带 `reply_history_audio`。其中 `refs` 按模型音频槽位排列，`uploads` 按二进制 WAV 追加顺序列出每个 SHA-256 和字节数。有新 WAV 时，通过单个 WebSocket 二进制帧发送四字节大端 JSON 长度、UTF-8 请求 JSON 和 WAV；全部命中时用 JSON 文本帧。

Reply 按历史音频连接保留最近一次引用窗口，每个窗口的 WAV 合计最多 10 MiB。Gateway 首次收到引用时连接 Reply 的 `/v1/chat/completions/realtime/history`，转发引用和新增 WAV。Reply 校验并返回一次性引用，Gateway 通过推理 WebSocket 的 `X-Omni-Reply-History` 请求头传入。Reply 按原顺序还原 `payload.audios`。窗口缺失时 Gateway 在接受推理前返回 `reply.history_audio.miss`，Agent 可在原截止时间内用相同请求 ID 全量补传一次。会话断开后释放窗口，正在推理的音频保留到请求结束。未领取的一次性引用在 30 秒后释放。

Python Agent 可用 [ReplyAudioWindow](../../sglang_omni/client/reply_history.py) 管理上传。每次收到新连接的 `session.ready` 时创建一个窗口，同一连接内复用。每轮按槽位传入完整 WAV 列表，保留原始数据以便补传。上游已能输出 16 kHz 单声道时优先直接发送。其他采样率可交给 Reply 解码。

```python
from sglang_omni.client.reply_history import ReplyAudioWindow

window = ReplyAudioWindow(ready.get("reply_history_audio_bytes", 0))
# 每次提交 Reply 时，request 为未设置 payload.audios 的 stage.request。
ack = await window.submit(request, wavs, exchange, deadline=deadline)
```

`exchange(frame)` 负责发送一帧并按请求 ID 路由响应，返回本请求的首个 `stage.accepted`、`stage.error` 或 `reply.history_audio.miss`。`deadline` 使用事件循环的绝对时间。窗口仅在接受前明确未命中时自动全量补传一次。接受后的流式消息仍由 Agent 消费，若此时收到 `reply.history_audio.miss`，应结束本次请求并报告错误，避免自动重放或等待 `stage.completed`。窗口上限为零时自动改用内联音频。Gateway 到 Reply 的历史音频连接关闭 WebSocket 压缩，跨机部署时需评估带宽。

先更新 Reply，再更新 Gateway。两个 WebSocket 必须指向同一个 Reply 进程。旧版内联音频仍可使用。Reply 的 `SGLANG_OMNI_REPLY_HISTORY_CACHE_BYTES` 控制进程总预算，默认 64 MiB。沿用 007 Dev 的 128 MiB 时在 Reply 设置为 `134217728`。Gateway 旧变量 `SGLANG_OMNI_GATEWAY_REPLY_HISTORY_CACHE_BYTES=0` 仍可关闭引用能力。预算按 Base64 字符串占用计费，包含窗口和在途请求。空间不足时淘汰最久未用的可回收窗口，仍不足则返回可重试的 `overloaded`。在 Reply 的 `/health/reply-history-audio` 查看上限、占用和淘汰次数。

现有 `uploader` 独立处理 `artifacts/model-io` 的归档，无监听端口。按原角色保留 COS 私有凭据挂载及归档目录。 [COS 部署](../../deploy/MODEL_IO_COS.md) · [CLS 日志接入](../../deploy/cls/README.md)

### 发布顺序和切流

1. 确认目标 Knowledge 三个 active 可由 Agent 读取，核对发布 ID 和摘要，并对齐 Timeline 码本与 Agent 白名单、Action 候选目录与 pair token map。
2. 复现当前 staging 时，配置 Action 2、Timeline 1、Reply 4。按 Infra 隔离验收基线测试时 Reply 用 1，并检查 Router 和 Reply 共享单槽的排队时间。启动 Reply、Action、Timeline 和 Task Brain，等模型加载和 Action 预热完成。Action 保留 `chunked_prefill_size=8192`、Radix 缓存和 `SGLANG_OMNI_SCOPED_RADIX_CACHE=1`。
3. Reply HTTP 推理可用后启动 Router，确认真实请求返回合法 v7 路由结果。各上游就绪后启动 Gateway，使用候选 Agent 验证。
4. 新会话切候选。存量会话保留原 Gateway、Timeline 连接和对应上游。确认旧实例无存量会话和在途任务后回收。同端口重建须先排空受影响会话。失败时将新会话入口恢复到旧 profile，并保留旧模型、配置及 Knowledge 发布绑定。

### 验收记录与耗时

健康探针可从部署节点用注入的凭据执行，备用 profile 按实际端口替换。应用层验收用隔离 Agent、真实权重和同版本 Knowledge 发布。

```bash
set -e
: "${OMNI_HOST:?}" "${ACTION_TOKEN:?}" "${TIMELINE_TOKEN:?}" "${ROUTER_TOKEN:?}"
curl -fsS -H "Authorization: Bearer $ACTION_TOKEN" "http://$OMNI_HOST:18249/health"
curl -fsS -H "Authorization: Bearer $TIMELINE_TOKEN" "http://$OMNI_HOST:18218/health"
curl -fsS -H "Authorization: Bearer $ROUTER_TOKEN" "http://$OMNI_HOST:18216/health"
curl -fsS "http://$OMNI_HOST:18205/health"
curl -fsS "http://$OMNI_HOST:18213/ready"
```

Task Brain 同机回环部署时，在 Gateway 宿主机执行下面的探针。分机部署时使用实际监听地址。

```bash
: "${BRAIN_TOKEN:?}"
curl -fsS -H "Authorization: Bearer $BRAIN_TOKEN" http://127.0.0.1:18247/brain/health
```

健康探针通过后，按 [接口参考](staging_omni_interfaces.md) 逐项发最小请求。Gateway `/ready` 回显已配置的阶段，实际可用性以阶段请求的回执为准。先验证 Action、Timeline 直连，再验证 Router、Reply 直连和 Gateway 转发，最后验证语音及完整 Agent 链路。完整 staging 切流前再核对 Brain 工具执行到最终回复、外部 TTS 到浏览器起声，以及 Sensor 固定动作和音频配对。

| 项目 | 通过条件 | 记录耗时 |
| --- | --- | --- |
| 动作 | 请求各带真实候选，Body、Expression 均回；视觉超时能逐路取消，回执后该路音频降级，另一条路继续 | 单路排队、prefill、decode、双路齐备，区分冷启动和 KV 命中，记录 GPU 显存 |
| Timeline | v3 发布摘要一致；有音视频和仅有视频能产出窗口；白名单事件触发预期 Sensor，固定动作和音频同任务交付 | 首帧 ACK、首个窗口、命中返回、Agent 投递 |
| Reply | 直连 SSE 及 Gateway 均收到非空正文和对应完成回执；语音样例浏览器实际起声 | 文本首包、TTS 首个 PCM、RTC 发出、浏览器起声 |
| Router | 普通问候返回 `route_code=0` 且 `needs_mcp=false`，查实时天气返回 `route_code=1` 且 `needs_mcp=true` | 两类样本的请求到完成耗时，观察与 Reply 共享资源时的排队 |
| Gateway | v4 握手、阶段回执和非空文本正常；语音 PCM 非空、序号连续、字节数和完成回执一致；上游慢或断开时按 Agent 策略降级 | Gateway 接收和转发、文本首包、首个 PCM、失败和降级计数 |
| Task Brain | 经 Gateway 返回符合 Agent 任务 schema 的计划。Agent 通过权限校验后执行工具，并将结果交给 Reply | Brain 排队、结构化生成、工具执行、结果返回 |

用 `root_session_id`、`turn_id`、`request_id` 关联服务日志，动作双路用 `action_batch_id` 聚合。验收记录固定镜像、权重、输入、并发和预热状态，并分别记录冷启动、暖请求和故障场景。首包从请求提交算到第一个非空文本增量或 PCM，完整耗时算到对应完成回执；浏览器起声单列。报告注明样本量、成功数和原始结果路径，有批量样本时再给 P50/P95。

### 当前 staging 验收记录

- 2026-12-02 切换 Action、Timeline 到 `30e8226f`。动作 R14 预热、带图取消、纯音频降级和 12 个清理确认通过。Timeline 在并发 1 下通过 v3 握手，音视频和纯视频均产出检测窗口。
- 2026-12-02 将 Reply 调到并发 4，保留 `ab9f01d1` 和原权重。Router v7 分类码 `0`、`1` 通过，Gateway 流式文本正常完成，单次样例首增量约 73 ms。
- 2026-12-03 在 staging 经 Gateway 验证工具路由返回 `route_code=1`，Task Brain 按样例 JSON Schema 返回 `{"city":"北京"}`，该次阶段约 116 ms。实际 Agent 工具执行和工具结果进入最终回复仍按切流验收项确认。
- 2026-12-03 等相关端口连接清空后，按 Reply、Router、Gateway 的顺序切到 `30e8226f`。Reply 保持并发 4，预热完成；Router 普通对话和工具分类分别返回 `0`、`1`；Gateway 在私网 `18213` 完成 v4 握手和流式回复，并经原 Task Brain 返回符合样例 JSON Schema 的结果。三个旧容器保留供回滚。

### 2026-12-03 隔离多模态验收

15 号机使用 Agent `f456259` 和实拍 JPEG 验证两条下游链路。路由 `2` 的正式 Reply 请求带图并完成文本回复；路由 `3` 的 Task Brain 请求带图，真实地图及天气工具成功，最终 Reply 使用工具事实生成文本。此轮覆盖到 Agent 文本完成回执，TTS、RTC 和浏览器播放仍按切流验收项执行。 [请求、回执与结果](staging_omni_interfaces.md#隔离实拍链路路由-2-和-3)

### 2026-12-02 隔离部署记录

在 15 号机用 GPU 0、2、3 和回环备用端口启动 `3a3ca25e`。本轮按切换前的 staging 旧并发值 Action 2、Timeline 4、Reply 32 复现，Router 启动脚本与 staging 运行文件字节一致。验收使用预置的真实模型资产、测试提示词和临时凭据。

| 项目 | 结果 |
| --- | --- |
| Router `19216` | CPU 前端实际调用候选 Reply Worker。普通问候和天气工具样例分别返回 v7 路由码 `0`、`1` |
| Gateway `19213` + Reply `19205` | v4 会话经 Router 返回 `0`，Reply 返回 3 个文本增量并正常完成。该样例首个文本增量约 73 ms |
| Timeline `19218` | v3 回执中的发布 ID 和摘要一致。音视频样例确认 48 个媒体包，仅视频样例确认 24 帧，两次均产出对应类型的检测窗口并正常关闭。样例窗口内事件列表为空 |
| Action `19249` | R14 预热就绪。取消带图 Body 时 Expression 正常完成，Body 音频降级完成，两路各可独立提交音频请求。6 组双路取消均收到两条清理回执 |

本轮覆盖 Omni 四项服务及 Gateway 文本通路。接入新环境后仍需验收 Task Brain、外部 TTS、浏览器起声和 Agent 的 Sensor 固定动作配对。

#### 交付并发上限复测

仍在 15 号机的回环备用端口，用独立 YAML 将 Timeline 和 Reply 的 `max_running_requests` 都设为 `1`。两者成功启动并通过真实权重冒烟。Timeline 音视频和仅视频各产出检测窗口。Router 的普通请求和工具请求分别返回 `0`、`1`。Reply 经 Gateway 输出 3 个文本增量并完成。Action 的 `2` 已由上轮动作测试覆盖。

另在同一 Gateway 会话中，于长 Reply 发出首个增量后提交 Router 请求。两者均完成。该次从提交 Router 起，Reply 约在 1.01 秒时结束，Router 在 1.06 秒时返回。该样例记录了共享单槽时的等待。

#### 旧链路清理复测

在 15 号机的备用端口启动本交接分支的 Reply、Action、Router 和 Gateway。Reply 英文和中文评分预热完成，R14 Action 启动预热就绪。三个旧 HTTP 入口返回 404。Gateway 收到旧 `performance` 请求后，仍能在同一连接完成 Router v7 和 Reply 文本流。取消带图 Body 后，Expression 正常完成，Body 和 Expression 的音频请求均能完成。六组双路取消分别收到两条清理回执。

TTS 回归使用模拟上游，确认默认和非默认说话指令均作为 `instruct` 发送。实际合成效果仍按前面的外部 TTS 和浏览器验收项核对。

#### Timeline 默认配置与 Action 旧 HTTP 入口复测

在 15 号机备用端口省略 `SGLANG_OMNI_TIMELINE_MODEL_PROTOCOL` 和 `SGLANG_OMNI_TIMELINE_INFERENCE_INTERVAL_MS`。真实 1115 权重通过 v3 握手，回执中的提示词发布 ID 和摘要一致。音视频样例收到 48 个媒体确认，仅视频样例收到 24 个媒体确认，两次都返回对应类型的 `window.result`。OpenAPI 中未挂载 Partial30 调试入口。

Action 的旧 HTTP `/v1/action-decision` 返回 404。R14 Action 和 Reply 预热就绪。带图 Body 取消后 Expression 完成，两路音频 Recall 均完成，六组双路取消分别收到两条清理回执。

#### 离线镜像与启动校验复测

在 15 号机用验收镜像生成离线归档。归档通过 SHA-256 校验，在空 OCI 镜像库导入成功。按本页执行 Docker 导入，镜像 ID 与预期一致。候选代码从新目录导出，用本页启动命令拉起 Reply、Action、Timeline、Router 和 Gateway。

Gateway 只监听隔离私网地址 `10.255.77.1:19213`，回环地址的同端口无法连接。Timeline 按新版示例的 1115 配置通过 v3 握手，音视频和仅视频均产出检测窗口。单独用旧的 3000 ms 配置启动时，进程在 GPU 流水线启动前退出。

Reply 中英文预热和 R14 Action 预热均就绪。Router v7 和 Gateway 流式回复通过，带图 Body 取消后 Expression 正常完成，双路音频 Recall 及取消回执通过。Gateway 收到非默认 TTS 指令后将其发往隔离模拟上游的 `instruct`，并返回 PCM。Task Brain 的专用权重、真实 TTS 合成和浏览器播放仍按切流验收项核对。
