# 运行环境与兼容性

本页记录 staging 服务的部署位置，以及安装、验证和运行 SGLang-Omni 的环境要求。各模型的 GPU 放置、显存及启动参数见对应的模型指南和示例。发布顺序、权重及恢复命令见 [部署交接](staging_omni_handoff.md)。

## staging 服务所在机器

2026-12-03 核对。下表使用私网地址。Omni 部署在交接清单所称的 8 号机，主机名为 `VM-0-9-ubuntu`。staging Agent 和 Knowledge 部署在 `VM-50-14-ubuntu`。交接文档提到的 15 号机用于独立端口的隔离验收。

| 服务 | 宿主机私网 IP | 实际调用地址与说明 |
| --- | --- | --- |
| Agent | `10.0.50.14` | `10.0.50.14:42000`，负责会话、工具执行以及回复和动作交付 |
| Knowledge | `10.0.50.14` | `http://10.0.50.14:42090`，Agent 从这里读取提示词发布 |
| Gateway | `10.199.0.9` | `ws://10.199.0.9:18213/v1/inference-session`，Agent 的 Omni 会话入口 |
| Router | `10.199.0.9` | `ws://10.199.0.9:18216/v1/task-classification/realtime`，Gateway 调用；模型推理走同机 Reply HTTP |
| Reply | `10.199.0.9` | `ws://10.199.0.9:18205/v1/chat/completions/realtime`，Gateway 调用；Router 使用同端口的 `POST /v1/chat/completions` |
| Action Recall | `10.199.0.9` | `ws://10.199.0.9:18249/v1/action-recall`，Agent 直连 |
| Timeline Event | `10.199.0.9` | `ws://10.199.0.9:18218/v1/timeline`，Agent 直连 |
| Task Brain | `10.199.0.9` | `ws://127.0.0.1:18247/brain/v1/chat/completions/realtime`，仅在这台 Omni 主机的回环地址监听，由同机 Gateway 调用 |
| 外部 TTS | `10.199.0.5` | `http://10.199.0.5:60001/v1/tts/stream`，Gateway 的语音上游 |
| Omni 模型 I/O COS 上传器 | `10.199.0.9` | 后台归档进程，无服务监听端口 |

这里的地址以运行进程和监听端口为准。Agent `42000` 的 Gateway、Action、Timeline 地址都由启动环境注入。Omni 容器的运行代码、按角色保存的 `.env` 和 Task Brain 独立配置见 [运行代码与环境文件](staging_omni_handoff.md#运行代码与环境文件)。

### staging Agent 的启动入口

在 `10.0.50.14` 上使用系统级 systemd unit。Agent 对应 `stable-test-D.service`，进程目录为 `/home/fsd/stable-test/D_video_call`。Knowledge 对应 `stable-test-knowledge.service`，进程目录为 `/home/fsd/stable-test/knowledge-platform`。两份 unit 均在 `/etc/systemd/system/`，共用 `/home/fsd/stable-test/operations/launch.py`，systemd 工作目录为 `/home/fsd/stable-test`。

核对 Agent 的 Omni 和 Knowledge 实际地址时，读 `/home/fsd/stable-test/config/local-overrides.json` 的 `D` 段。Gateway、Action、Timeline、Knowledge 四项已与运行进程核对一致。`/home/fsd/stable-test/D_video_call/.env` 和 `/home/fsd/stable-test/config/D.json` 仍包含历史上游地址，恢复时应沿用 systemd 入口及同一份覆盖配置。

```bash
systemctl status stable-test-knowledge.service stable-test-D.service --no-pager
```

恢复停止的服务时，先启动 Knowledge，再启动 Agent。Omni 容器另外从 `10.199.0.9` 上的运维入口恢复。 [Omni 容器恢复](staging_omni_handoff.md#8-号机原样恢复)

```bash
sudo systemctl start stable-test-knowledge.service
sudo systemctl start stable-test-D.service
```

## 支持级别

- **推荐**是新部署的首选环境。
- **CI 已验证**表示仓库的自动化 GPU 或文档工作流已覆盖该环境。
- **有文档**表示项目元数据或仓库启动配置支持该环境，完整 GPU CI 覆盖情况需另行确认。
- **待验证**表示需要先用目标模型完成启动和推理冒烟，再用于发布。

## 系统兼容性

| 项目 | 兼容范围 | 状态 | 说明 |
| --- | --- | --- | --- |
| 操作系统 | Linux | 推荐 | GPU 推理依赖 Linux 版 NVIDIA 驱动和 CUDA 专用软件包。 |
| CPU 架构 | x86_64 | CI 已验证 | GPU CI 当前覆盖 x86_64。 |
| 容器运行时 | Docker 与 NVIDIA Container Toolkit | 推荐 | 通用安装示例使用 `--gpus all`、宿主机 IPC 和充足共享内存。staging 按部署表指定 GPU UUID。 [安装指南](../get_started/installation.md) |
| 裸机安装 | Linux、CUDA 工具链和 UCX 1.20.x | 有文档 | UCX 构建需启用 CUDA 和 verbs，可复用 `docker/Dockerfile` 中的选项。 |
| 纯 CPU 或非 NVIDIA 推理 | 当前默认依赖仅覆盖 NVIDIA CUDA | 不支持 | 默认依赖包含 CUDA 13 专用的 NIXL 和 Mooncake wheel。 |

仓库目前未固定 Linux 发行版、Docker 或 NVIDIA Container Toolkit 的具体版本。使用推荐容器可以沿用已匹配的用户态依赖。

## CUDA 与通信组件

| 项目 | 要求或已验证值 | 状态 | 维护要求 |
| --- | --- | --- | --- |
| CUDA 用户态环境 | CUDA 13 / cu130 | 推荐 | 与 `nixl-cu13`、`mooncake-transfer-engine-cuda13` 依赖保持一致。 |
| NVIDIA 驱动 | 兼容已安装 CUDA 13 运行时的 Linux 驱动 | 必需 | H100 曾以 `580.126.20` 驱动完成验证。其他机型和版本按实际组合核验。 |
| PyTorch | `2.11.0` | 已锁定 | `torch`、`torchvision`、`torchaudio`、`torchcodec` 版本需配套。 |
| SGLang | `0.5.16` | 已锁定 | `transformers`、`flash-attn-4` 和 `kernels` 与此依赖组合配套。 |
| UCX | `1.20.x`，启用 CUDA 和 verbs 编译 | UCX/RDMA 路径必需 | Docker 构建当前跟踪 `v1.20.x`。制作发布镜像时固定到具体提交。 |
| NCCL | 由 PyTorch 或容器 CUDA 环境提供 | CI 已验证 | 使用同一 CUDA 主版本所配套的 NCCL 库。 |

排查运行时故障前，先核对实际环境。使用 UCX 数据通路或验证裸机安装时，再执行 `ucx_info -v`。

```bash
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
ucx_info -v
```

## GPU 兼容性

显存要求取决于模型、并发和部署拓扑。按目标模型的指南及 `examples/configs/` 或 `deploy/` 中的 YAML 核对卡数、显存和并行配置。

| GPU 系列 | 状态 | 验证记录与使用建议 |
| --- | --- | --- |
| NVIDIA H100 80 GB | CI 已验证 | 用于自托管 GPU CI 和多个模型基准。Qwen3-Omni 有单卡 FP8 配置；更大的模型可能需要张量并行。 |
| NVIDIA H200 141 GB | 有文档并通过基准验证 | 仓库包含 H200 专用的 Qwen3-Omni 和 MPS 配置。更换模型、并发或序列长度后核对显存比例。 |
| NVIDIA H20 / H20-3e | 有文档 | 仓库记录了 Qwen3-Omni FP8、INT4 启动配置。上线前用实际模型验证启动和推理。 |
| 其他 NVIDIA CUDA GPU | 按模型验证 | 比对 CUDA 版本和模型显存要求。staging 的 RTX PRO 5000 Blackwell 72 GB 部署记录见交接页。 [staging 部署交接](staging_omni_handoff.md#新机器部署) |
| AMD、Apple GPU 或纯 CPU | 不支持当前推理环境 | 默认推理及中继依赖使用 NVIDIA CUDA。 |

## Python 兼容性

| Python 版本 | 状态 | 用途 |
| --- | --- | --- |
| 3.12 | 推荐 | 安装指南和文档 CI 使用。 |
| 3.11 | CI 已验证 | 用于构建可复用的 Omni GPU CI 环境。 |
| 3.10 | 项目元数据允许的最低版本 | 完整 GPU 推理 CI 主要使用上面的版本。 |
| 3.13 及以上 | 待验证 | 发布前使用对应 CUDA wheel 跑目标模型冒烟。 |

包元数据当前保持 `requires-python = ">=3.10"`。依赖的兼容范围变化时，同步调整该声明。

## 可复现的依赖安装

`pyproject.toml` 声明直接依赖，`uv.lock` 记录解析结果和制品摘要。当前锁文件由 `uv 0.12.5` 生成。

新检出仓库时按锁文件安装。

```bash
uv venv .venv -p 3.12
source .venv/bin/activate
uv sync --locked
```

使用 Audar TTS 时安装对应的可选依赖。

```bash
uv sync --locked --extra audar-tts
```

调整依赖时先修改 `pyproject.toml`，再执行 `uv lock`，一起审查声明和锁文件。执行 `uv lock --check`，并跑相关导入检查、单测和 GPU 冒烟。确认 CUDA 兼容性后一起提交这两个文件。

## 维护者验收记录

为新环境声明支持时，在 PR 或发布记录中写明以下内容。

- Linux 发行版和架构
- Python 与 `uv` 版本
- NVIDIA 驱动和 CUDA 运行时版本
- GPU 型号与显存
- 容器镜像标签与摘要
- 模型仓库 ID 与固定版本
- 启动配置和调用拓扑
- 启动、健康检查与代表性推理的结果
