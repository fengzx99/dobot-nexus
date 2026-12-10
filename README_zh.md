# Dobot Nexus

<p align="center">
  <strong>开放式模块化原生 PyTorch 具身智能训推平台 —— 统一 VLA、世界/世界-动作模型（WM/WAM）与机器人使用智能体（RUA），贯通大规模训练、强化学习与真机部署</strong>
</p>

<p align="center">
  <strong>简体中文</strong> &nbsp;｜&nbsp; <a href="README.md">English</a>
</p>

<p align="center">
  <a href="pyproject.toml"><img alt="Version" src="https://img.shields.io/badge/version-1.0.0-0A66C2.svg"></a>
  <a href="pyproject.toml"><img alt="Python" src="https://img.shields.io/badge/python-%3E%3D3.10%20(CI%203.11)-5be.svg"></a>
  <a href="pyproject.toml"><img alt="PyTorch" src="https://img.shields.io/badge/pytorch-%3E%3D2.10-EE4C2C.svg"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-green.svg"></a>
  <a href=".github/workflows/ci.yml"><img alt="CI Workflow" src="https://img.shields.io/badge/CI-CPU%20Contracts%20%26%20Wheel-4c1.svg"></a>
  <a href="CONTRIBUTING.md"><img alt="PRs Welcome" src="https://img.shields.io/badge/PR-welcome-55EB99.svg"></a>
</p>

<p align="center">
  <a href="#-新闻">新闻动态</a> &nbsp;｜&nbsp;
  <a href="#-能力矩阵">能力矩阵</a> &nbsp;｜&nbsp;
  <a href="#%EF%B8%8F-安装">安装</a> &nbsp;｜&nbsp;
  <a href="#-快速开始">快速开始</a> &nbsp;｜&nbsp;
  <a href="#-文档中心">文档中心</a> &nbsp;｜&nbsp;
  <a href="#%EF%B8%8F-路线图">路线图</a> &nbsp;｜&nbsp;
  <a href="SECURITY.md">安全边界</a>
</p>

<p align="center">
  <img src="docs/assets/architecture.png" alt="Dobot Nexus 平台架构" width="96%">
</p>

---

## 📝 简介

**Dobot Nexus** 是一个开放式、模块化、契约驱动的原生 PyTorch 具身智能训推平台 —— 致力于在统一底座上贯通 **VLA**、**世界 / 世界-动作模型（WM/WAM）** 与 **机器人使用智能体（Robot Use Agents, RUA）**。平台将稳定的公共契约（`core/`、`training/`、`inference/`、`runtime/`、`data/`）与完全隔离的模型家族及算法管线解耦，统一导出自包含的 **Schema v2 Artifact**，保障离线评测、在线服务与真机闭环 100% 离线可复现。

- 🍎 **多模型 VLA 生态**：原生 PyTorch 支持 **Pi0.5**、**Pi0**、**GR00T-N1.7** 与 **ACT**，基于零注册表 YAML `model.target`（`BaseVLAModule` + `BaseDataAdapter`）平滑接入任意新模型。
- 🍊 **全谱系后训练与 RL 算法栈**：统一支持行为克隆（**BC**）、长时序历史记忆（**Memory**）、离线 RL（**RECAP / ACP**）与残差/在线 RL（**RLToken**，支持本地与 Ray/RLinf 三角色后端）。
- ⚡ **实时动作分块（RTC）与低时延服务**：模型无关的 **TTAC**、ΠGDM 引导去噪、通用软融合、Temporal Ensembling、后台异步 `AsyncPolicySession` 与 CUDA Graph 加速，覆盖 CLI / HTTP / WebSocket。
- 🥥 **可扩展分布式训练与便携产物**：多卡默认 **PyTorch FSDP2**（`BF16` 计算 + `FP32` 主权重）、EMA 与确定性 DCP 续训，以及 `deployment/` 与 `resume/` 分离的 Schema v2 Artifact。
- 🤖 **生产级真机运行时**：内置 **Dobot 双臂 14D** 与 **ATOM 18D** 闭环部署链路，默认回环鉴权与 `HMAC-SHA256` 机器人通信协议（[`SECURITY.md`](SECURITY.md)）。

---

## 🎉 新闻

- 🔥 **2026.12.09**：**原生 PyTorch ACT 行为克隆（`ActModel`）**合入 `main` —— 自包含 DETR-CVAE + ResNet18/34/50、LeRobot (v0.3/v0.4) 与 ALOHA 权重互通、可选 Temporal Ensembling、B300 SDPA 自动回退，并完成 `AlohaTransferCube-v0` 仿真闭环验证（`54.0%` 成功率 / `96.0%` 抓取率）。（[指南](docs/act.md)）
- 🔥 **2026.12.01**：**原生 GR00T-N1.7（`BC` / `Memory` / `RECAP`）**合入 —— 支持 `1–132D` 多本体投影器、Qwen3-VL 层截断、历史 KV 缓存与 CPU `meta` 张量按需加载。（[指南](docs/groot.md)）
- 🔥 **2026.12.01**：**VLA 通用实时动作分块（`RTC`）**合入 —— 覆盖训练期 `TTAC` 与推理期 ΠGDM、通用软融合、`AsyncPolicySession` 及 `Pi0.5`/`Pi0` 动态延迟 CUDA Graph。（[指南](docs/rtc.md)）
- 🔥 **2026.11.30**：**Pi0.5 `RLToken` 残差/在线强化学习**合入 —— 提供解耦 `runtime/local` 与 `runtime/ray`（RLinf）三角色执行、`O(1)` 环形回放池与密封硬链接权重轮转。（[实现说明](docs/rltoken_implementation.md) · [TD3 配方](docs/rltoken_td3_recipe.md)）

<details><summary>更多历史动态</summary>

- 🎁 **2026.11.24**：抽离模型无关 `modules/memory` 与 `modules/serving`，补齐 `Pi0-Memory` / `Pi0-RECAP`（`1–32D`），并发布 [`docs/wm/`](docs/wm/README.md) 世界模型架构草案。
- 🎁 **2026.11.19**：合入 **ATOM D 18D**、**ATOM W 0759 18D** 与 **Dobot 双臂 14D** 真机闭环运行时。（[ATOM D 推理指南](docs/robots/atom_d_inference.md)）
- 🎁 **2026.11.16**：新增显式数值精度矩阵（`runtime.autocast`、推理参数精度与 CUDA Graph AMP 隔离）。（[精度矩阵](docs/precision.md)）
- 🎉 **2026.11.15**：**`Dobot Nexus v1.0.0`** 基线发布（`Pi0.5`、`Pi0`、FSDP2 `BCTrainer`、Schema v2 Artifact、`RECAP`、LeRobot `v2.1`/`v3` 与 CPU 契约 CI）。
</details>

---

## ✨ 能力矩阵

图例：✅ 已支持 · 🧩 扩展接口就绪 · 🚧 设计中（[`docs/wm/`](docs/wm/README.md)） · 📅 路线图 · ➖ 不适用

### 1. 模型 × 训推范式与服务支持

| 模型 | 维度 | BC | Memory | RECAP | RLToken | RTC / 加速 | 部署 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **[Pi0.5](docs/pi05_training.md)** | 可配（默认 `32D`） | [✅](examples/configs/train/pi05.yaml) | [✅](examples/configs/train/pi05_memory.yaml) | [✅](examples/configs/train/pi05_recap.yaml) | [✅](examples/configs/rltoken/td3_online.yaml) | [TTAC / ΠGDM](examples/configs/infer/pi05_rtc.yaml) · CUDA Graph · 异步 | CLI/HTTP/WS |
| **[Pi0](docs/pi0_training.md)** | `1–32D` | [✅](examples/configs/train/pi0.yaml) | [✅](examples/configs/train/pi0_memory.yaml) | [✅](examples/configs/train/pi0_recap.yaml) | ➖ | [TTAC / ΠGDM](examples/configs/infer/pi0_rtc.yaml) · CUDA Graph · 异步 | CLI/HTTP/WS |
| **[GR00T-N1.7](docs/groot.md)** | `1–132D` | [✅](examples/configs/train/groot.yaml) | [✅](examples/configs/train/groot_memory.yaml) | [✅](examples/configs/train/groot_recap.yaml) | 🧩 | `blend` · 异步 · 历史 KV 缓存 | CLI/HTTP/WS |
| **[ACT](docs/act.md)** | 任意维度 | [✅](examples/configs/train/act.yaml) | ➖ | ➖ | ➖ | Temporal Ensembling · `blend` · 异步 | CLI/HTTP/WS |
| **[Fusion Value](docs/recap/README.md)** | 图像 + 语言 + 状态 | ➖ | ➖ | [✅](docs/recap/README.md) | ➖ | 价值打分与数据集标注 | 离线 |
| **[Wan2.2](docs/wm/README.md)** | 视频 `RGB[B,T,H,W,3]` | 🚧 | ➖ | ➖ | ➖ | 流匹配视频世界模型草案 | [设计文档](docs/wm/README.md) |
| **Embodied WAM** | 视频 + 状态 + 动作 | 📅 | 📅 | 📅 | 📅 | 动作条件具身推演 | 路线图 |

### 2. 数据集与真机本体支持

| 层级 / 本体 | 协议与范围 | 已适配策略 | 参考文档 |
| :--- | :--- | :--- | :--- |
| **LeRobot 数据集与转换器** | `v2.1`（Parquet/MP4）、`v3` 委托视频；Dobot 14D PKL → `v2.1` | 全部 VLA（`BC`、`Memory`、`RECAP`、`RLToken`） | [`02_data.md`](docs/getting_started/02_data.md) · [`data_processing/`](data_processing/README.md) |
| **Dobot 双臂 14D** | 14D 双臂 WS（`OpenPI` / `Memory`）+ Robot TCP v2 | `Pi0.5`（`BC`/`Memory`/`RECAP`/`RLToken`） | [`dobot_dual_arm_14d`](examples/real_robot/dobot_dual_arm_14d/README.md) |
| **ATOM D / W 0759（18D）** | 18D 人形与双臂叠衣闭环运行时 | `Pi0.5`（`BC` + 异步预取） | [`atom_d_inference.md`](docs/robots/atom_d_inference.md) · [`atom_w_0759`](examples/real_robot/atom_w_0759/README.md) |
| **ATOM DH（24D）** | 24D 上肢/灵巧手字段规范 | 协议规范已定义 | [`atom_dh_24d.md`](docs/robots/atom_dh_24d.md) |

> **验证范围说明**：已支持的 VLA 能力均由 CI 快速 CPU 契约测试与 Wheel 打包测试覆盖；多卡 FSDP2 扩展、CUDA Graph 加速、Ray/RLinf 实机调度与真机表现需在目标 GPU/硬件上验证。**WM（`Wan2.2`）** 当前为 [`docs/wm/`](docs/wm/README.md) 设计草案，尚无可运行 CLI。

---

## 🛠️ 安装

推荐按模型家族（`pi05`、`pi0`、`groot` 或 `act`）创建隔离虚拟环境：

```bash
git clone https://github.com/embodied-dobot/dobot-nexus.git
cd dobot-nexus

# 创建独立的 Pi0.5 虚拟环境（含 HTTP serve 与 WebSocket 依赖）
python3.11 scripts/env/create_model_env.py --model pi05 --extra serve --extra websocket
source .venvs/pi05/bin/activate
python scripts/env/check_model_env.py --model pi05 --extra serve --extra websocket
```

也可在已有环境中通过 `pip` extras 按需安装（`pi05`、`pi0`、`groot`、`act`、`accelerate`、`serve`、`websocket`、`tensorboard`、`tracking`、`legacy-data`、`dev`）：

```bash
pip install -e ".[pi05,accelerate,serve,websocket]"
```

**环境要求**：`Python >=3.10`（CI `3.11`）、`PyTorch 2.10`（兼容 CUDA `12.8` / B300）、`LeRobot 0.3–0.4`、`Accelerate >=1.14`，在线 `RLToken` 可选安装 `Ray`/`RLinf`。各模型精确版本锁定见 [`docs/environments.md`](docs/environments.md)。

---

<a id="从哪里开始"></a>
## 🚀 快速开始

### 1. 启动 VLA 策略训练与 TensorBoard 监控

`examples/train.sh` 会自动选择单卡 `local`、多卡 `accelerate`（FSDP2）或 `RLToken` 第二阶段（`rlinf` / `local`）：

```bash
# 多卡（或 --gpus 0 单卡）Pi0.5 BC 训练
bash examples/train.sh \
  --config examples/configs/train/pi05.yaml \
  --gpus 0,1 \
  --run-name pi05_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# 开启训练期 RTC（TTAC），或切换为 act.yaml / groot.yaml / rltoken/stage1_pi05.yaml
bash examples/train.sh \
  --config examples/configs/train/pi05_rtc.yaml \
  --gpus 0,1 \
  --run-name pi05_rtc_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# 在 127.0.0.1:6006 启动 TensorBoard 看板
dobot-nexus tensorboard --logdir runs --port 6006
```

### 2. 离线推理、RTC 与 HTTP/WS 策略服务

传入实验目录、`latest_deployment.txt` 指针文件或 `step_XXXXXXXX` Schema v2 Artifact 目录即可启动：

```bash
# 离线动作块推理（支持 .json / .npz 观测输入，输出 actions.npz）
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions.npz

# 启动回环 HTTP 策略服务（默认 127.0.0.1:12021；绑定非回环地址须设置 NEXUS_POLICY_TOKEN）
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --serve

# 使用 RTC 推理配置启动服务（支持 mode=auto/prefix/guided/blend 与 AsyncPolicySession）
dobot-nexus serve --config examples/configs/infer/pi05_rtc.yaml \
  model.artifact=runs/pi05_rtc_demo/checkpoints/latest_deployment.txt runtime.device=cuda
```

### 3. 真机闭环部署

- **Pi0.5 新手五步路线（含 [§3.8 18 维双臂叠衣训练](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务)）**：[`01_environment.md`](docs/getting_started/01_environment.md) → [`02_data.md`](docs/getting_started/02_data.md) → [`03_training.md`](docs/getting_started/03_training.md) → [`04_inference.md`](docs/getting_started/04_inference.md) → [`05_deployment.md`](docs/getting_started/05_deployment.md)。
- **ATOM D 18D 双臂叠衣闭环**：[`docs/robots/atom_d_inference.md`](docs/robots/atom_d_inference.md)（[部署配方](examples/recipes/infer/pi05_atom18.yaml)）。
- **Dobot 双臂 14D（`BC` / `Memory` / `RECAP` / `RLToken`）**：[`examples/real_robot/dobot_dual_arm_14d/README.md`](examples/real_robot/dobot_dual_arm_14d/README.md) 与 [`start_policy_server.sh`](examples/real_robot/start_policy_server.sh)。

---

<a id="进阶参考"></a>
## 📚 文档中心

| 分类 | 文档入口 | 覆盖范围 |
| :--- | :--- | :--- |
| **新手五步路线** | [01 环境安装](docs/getting_started/01_environment.md) · [02 数据准备](docs/getting_started/02_data.md) · [03 模型训练](docs/getting_started/03_training.md) · [04 离线推理](docs/getting_started/04_inference.md) · [05 真机部署](docs/getting_started/05_deployment.md) | 端到端 Pi0.5 BC 上手流程、LeRobot v2.1 检查与 [18 维叠衣训练（§3.8）](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务) |
| **模型与精度** | [Pi0.5](docs/pi05_training.md) · [Pi0](docs/pi0_training.md) · [GR00T](docs/groot.md) · [ACT](docs/act.md) · [精度矩阵](docs/precision.md) · [环境指南](docs/environments.md) | 模型配置、归一化、FSDP2、续训、精度边界与隔离虚拟环境 |
| **RLToken、RTC 与记忆** | [RLToken 实现](docs/rltoken_implementation.md) · [TD3 配方](docs/rltoken_td3_recipe.md) · [资源与轮转](docs/rltoken_resource_management.md) · [VLA RTC](docs/rtc.md) · [Pi0.5 Memory](docs/pi05_memory.md) · [RECAP / ACP](docs/recap/README.md) · [ManiSkill 评测](docs/maniskill_evaluation_plan.md) | 残差/在线 RL、`runtime/ray`、TTAC / ΠGDM / 异步 RTC、历史特征与 RECAP 标注 |
| **世界模型（WM/WAM）** | [WM 总览](docs/wm/README.md) · [架构与计划](docs/wm/PLAN.md) · [伪代码](docs/wm/PSEUDOCODE.md) · [来源核对](docs/wm/SOURCES.md) | 拟议 `Wan2.2` 视频世界模型草案与具身动力学规划 |
| **真机与任务配方** | [真机总览](examples/real_robot/README.md) · [ATOM D 18D](docs/robots/atom_d_inference.md) · [ATOM W 0759](examples/real_robot/atom_w_0759/README.md) · [ATOM DH 24D](docs/robots/atom_dh_24d.md) · [双臂 14D](examples/real_robot/dobot_dual_arm_14d/README.md) · [数据转换](data_processing/README.md) · [任务配方](examples/recipes/README.md) · [全部样例](examples/README.md) | 真机启动器、硬件字段契约、PKL 转换器与任务训推配方 |
| **工程规范与治理** | [架构与模型接入](docs/nexus_architecture_and_integration_guide.md) · [RLToken 架构](docs/rltoken_nexus_architecture.md) · [代码接入规则](docs/code_integration_and_change_rules.md) · [贡献约束 (AGENTS)](AGENTS.md) · [开发指南](CONTRIBUTING.md) · [安全边界](SECURITY.md) · [测试指南](tests/README.md) | 模块职责边界、代码贡献规范、安全模型与 CPU 契约测试体系 |

---

## 🗺️ 路线图

<p align="center">
  <img src="docs/assets/capability-map.png" alt="Dobot Nexus 能力与演进路线图" width="96%">
</p>

- **已交付能力（`v1.0+`）**：`Pi0.5`、`Pi0`、`GR00T-N1.7`（`BC` / `Memory` / `RECAP`）、`ACT`（`BC` + Temporal Ensembling + LeRobot/ALOHA 权重互通）、`Pi0.5 RLToken`（`Stage 1` + `TD3` + `runtime/ray`）、VLA 通用 `RTC`（`TTAC` / ΠGDM / `AsyncPolicySession` / CUDA Graph）、B300 SDPA 自动回退，以及双臂 14D / ATOM 18D 真机运行时。
- **近期 VLA 与 RL 完善**：为 Pi0 补齐可配置 `zscore`/`quantile` 归一化，推进 `RLToken` Learner 预取与有界异步队列（[`TODO.md`](TODO.md)），以及 18 维原始逐帧采集数据的正式转换入口。
- **下一里程碑 —— WM 与 WAM**：落地 WM 公共契约与 `Wan2.2`（`TI2V-5B` / `I2V-A14B`）视频生成管线（[`docs/wm/`](docs/wm/README.md)），并拓展动作条件具身动力学，迈向统一**世界-动作模型（WAM）**。

---

## 🏛️ 许可证

Dobot Nexus 采用 **[Apache-2.0](LICENSE)** 许可证发布。第三方及各模型自有算子来源声明维护于 [`NOTICE`](NOTICE) 与对应模块的 `NOTICE.md`。下载的预训练权重、数据集、硬件 SDK 与外部依赖遵循其各自条款。
