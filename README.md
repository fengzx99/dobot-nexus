# Dobot Nexus

<p align="center">
  <strong>An Open, Modular PyTorch-Native Embodied AI Training &amp; Inference Platform — Unifying VLA, World/World-Action Models (WM/WAM), and Robot Use Agents (RUA) from Large-Scale Training and RL to Real-Robot Deployment</strong>
</p>

<p align="center">
  <a href="README_zh.md">简体中文</a> &nbsp;｜&nbsp; <strong>English</strong>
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
  <a href="#-news">News</a> &nbsp;｜&nbsp;
  <a href="#-capability-matrix">Capabilities</a> &nbsp;｜&nbsp;
  <a href="#%EF%B8%8F-installation">Installation</a> &nbsp;｜&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;｜&nbsp;
  <a href="#-documentation-hub">Documentation</a> &nbsp;｜&nbsp;
  <a href="#%EF%B8%8F-roadmap">Roadmap</a> &nbsp;｜&nbsp;
  <a href="SECURITY.md">Security</a>
</p>

<p align="center">
  <img src="docs/assets/architecture.png" alt="Dobot Nexus Platform Architecture" width="96%">
</p>

---

## 📝 Introduction

**Dobot Nexus** is an open, modular, contract-driven, PyTorch-native embodied AI platform — unifying **VLA**, **World / World-Action Models (WM/WAM)**, and **Robot Use Agents (RUA)** from large-scale training and RL to real-robot deployment. It decouples stable platform contracts (`core/`, `training/`, `inference/`, `runtime/`, `data/`) from self-contained model families and algorithm workflows, exporting portable **Schema v2 Artifacts** for 100% offline evaluation, serving, and closed-loop real-robot control.

- 🍎 **Multi-Model VLA Ecosystem**: First-class PyTorch support for **Pi0.5**, **Pi0**, **GR00T-N1.7**, and **ACT**, extensible via zero-registry YAML `model.target` (`BaseVLAModule` + `BaseDataAdapter`).
- 🍊 **Full-Spectrum Post-Training & RL**: Unified Behavior Cloning (**BC**), Long-Horizon **Memory**, Offline RL (**RECAP / ACP**), and Residual/Online RL (**RLToken** on local or Ray/RLinf 3-role backends).
- ⚡ **Real-Time Chunking (RTC) & Low-Latency Serving**: Model-agnostic **TTAC**, ΠGDM guided denoising, soft chunk blending, Temporal Ensembling, background `AsyncPolicySession`, and CUDA Graph replay across CLI, HTTP, and WebSocket servers.
- 🥥 **Scalable Training & Portable Artifacts**: Default PyTorch **FSDP2** (`BF16` compute + `FP32` master weights), EMA & deterministic DCP resume, and self-contained `deployment/` vs. `resume/` Schema v2 Artifacts.
- 🤖 **Production Real-Robot Runtimes**: Ready-to-run closed-loop launchers for **Dobot Dual-Arm 14D** and **ATOM 18D** humanoids with loopback-first auth and `HMAC-SHA256` transport ([`SECURITY.md`](SECURITY.md)).

---

## 🎉 News

- 🔥 **2026.12.09**: Landed **Native PyTorch ACT BC (`ActModel`)** on `main` — self-contained DETR-CVAE + ResNet18/34/50, LeRobot (v0.3/v0.4) & ALOHA checkpoint interop, opt-in Temporal Ensembling, B300 SDPA auto-fallback, and closed-loop `AlohaTransferCube-v0` verification (`54.0%` success / `96.0%` grasp). ([Guide](docs/act.md))
- 🔥 **2026.12.01**: Landed **Native GR00T-N1.7 (`BC` / `Memory` / `RECAP`)** with `1–132D` multi-embodiment projectors, Qwen3-VL layer truncation, history KV caching, and CPU meta-tensor loading. ([Guide](docs/groot.md))
- 🔥 **2026.12.01**: Landed **VLA-Wide Real-Time Chunking (`RTC`)** across training (`TTAC`) and inference (ΠGDM, soft blending, `AsyncPolicySession`, and `Pi0.5`/`Pi0` dynamic-delay CUDA Graph). ([Guide](docs/rtc.md))
- 🔥 **2026.11.30**: Landed **Pi0.5 `RLToken` Residual/Online RL** with decoupled `runtime/local` & `runtime/ray` (RLinf) 3-role execution, `O(1)` ring replay, and sealed hardlink weight retention. ([Implementation](docs/rltoken_implementation.md) · [TD3 Recipe](docs/rltoken_td3_recipe.md))

<details><summary>More</summary>

- 🎁 **2026.11.24**: Extracted shared `modules/memory` & `modules/serving`, landed `Pi0-Memory` & `Pi0-RECAP` (`1–32D`), and published the [`docs/wm/`](docs/wm/README.md) World Model design draft.
- 🎁 **2026.11.19**: Shipped **ATOM D 18D**, **ATOM W 0759 18D**, and **Dobot Dual-Arm 14D** closed-loop real-robot runtimes. ([ATOM D Guide](docs/robots/atom_d_inference.md))
- 🎁 **2026.11.16**: Added explicit Precision Matrix (`runtime.autocast`, inference precision, CUDA Graph AMP isolation). ([Precision Matrix](docs/precision.md))
- 🎉 **2026.11.15**: **`Dobot Nexus v1.0.0`** foundation release (`Pi0.5`, `Pi0`, FSDP2 `BCTrainer`, Schema v2 Artifacts, `RECAP`, LeRobot `v2.1`/`v3`, and CPU contract CI).
</details>

---

## ✨ Capability Matrix

Legend: ✅ Supported · 🧩 Extension hooks ready · 🚧 In Design ([`docs/wm/`](docs/wm/README.md)) · 📅 Roadmap · ➖ N/A

### 1. Models × Training, RTC & Serving

| Model | Dim | BC | Memory | RECAP | RLToken | RTC / Acceleration | Serving |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **[Pi0.5](docs/pi05_training.md)** | Configurable (`32D` default) | [✅](examples/configs/train/pi05.yaml) | [✅](examples/configs/train/pi05_memory.yaml) | [✅](examples/configs/train/pi05_recap.yaml) | [✅](examples/configs/rltoken/td3_online.yaml) | [TTAC / ΠGDM](examples/configs/infer/pi05_rtc.yaml) · CUDA Graph · Async | CLI/HTTP/WS |
| **[Pi0](docs/pi0_training.md)** | `1–32D` | [✅](examples/configs/train/pi0.yaml) | [✅](examples/configs/train/pi0_memory.yaml) | [✅](examples/configs/train/pi0_recap.yaml) | ➖ | [TTAC / ΠGDM](examples/configs/infer/pi0_rtc.yaml) · CUDA Graph · Async | CLI/HTTP/WS |
| **[GR00T-N1.7](docs/groot.md)** | `1–132D` | [✅](examples/configs/train/groot.yaml) | [✅](examples/configs/train/groot_memory.yaml) | [✅](examples/configs/train/groot_recap.yaml) | 🧩 | `blend` · Async · History KV Cache | CLI/HTTP/WS |
| **[ACT](docs/act.md)** | Arbitrary | [✅](examples/configs/train/act.yaml) | ➖ | ➖ | ➖ | Temporal Ensembling · `blend` · Async | CLI/HTTP/WS |
| **[Fusion Value](docs/recap/README.md)** | Img + Lang + State | ➖ | ➖ | [✅](docs/recap/README.md) | ➖ | Critic scoring & dataset labeling | Offline |
| **[Wan2.2](docs/wm/README.md)** | Video `RGB[B,T,H,W,3]` | 🚧 | ➖ | ➖ | ➖ | Flow-matching video WM draft | [Design](docs/wm/README.md) |
| **Embodied WAM** | Video + State + Action | 📅 | 📅 | 📅 | 📅 | Action-conditioned rollout | Roadmap |

### 2. Datasets & Real-Robot Embodiments

| Layer / Embodiment | Contract & Scope | Supported Policies | Documentation |
| :--- | :--- | :--- | :--- |
| **LeRobot Datasets & Converter** | `v2.1` (Parquet/MP4), `v3` delegated video; Dobot 14D PKL → `v2.1` | All VLA (`BC`, `Memory`, `RECAP`, `RLToken`) | [`02_data.md`](docs/getting_started/02_data.md) · [`data_processing/`](data_processing/README.md) |
| **Dobot Dual-Arm 14D** | 14D bimanual WS (`OpenPI` / `Memory`) + Robot TCP v2 | `Pi0.5` (`BC`/`Memory`/`RECAP`/`RLToken`) | [`dobot_dual_arm_14d`](examples/real_robot/dobot_dual_arm_14d/README.md) |
| **ATOM D / W 0759 (18D)** | 18D humanoid & bimanual folding closed-loop runtimes | `Pi0.5` (`BC` + async prefetch) | [`atom_d_inference.md`](docs/robots/atom_d_inference.md) · [`atom_w_0759`](examples/real_robot/atom_w_0759/README.md) |
| **ATOM DH (24D)** | 24D upper-body / dexterous-hand contract specification | Spec defined | [`atom_dh_24d.md`](docs/robots/atom_dh_24d.md) |

> **Verification scope**: Supported VLA features are covered by CI CPU contract and wheel packaging tests; multi-GPU FSDP2 scaling, CUDA Graph speedups, live Ray/RLinf execution, and real-robot performance require validation on target GPU/robot hardware. **WM (`Wan2.2`)** currently provides design specs in [`docs/wm/`](docs/wm/README.md) with no runnable CLI yet.

---

## 🛠️ Installation

Create an isolated virtual environment per model family (`pi05`, `pi0`, `groot`, or `act`):

```bash
git clone https://github.com/embodied-dobot/dobot-nexus.git
cd dobot-nexus

# Create an isolated Pi0.5 environment (with HTTP serve + WebSocket extras)
python3.11 scripts/env/create_model_env.py --model pi05 --extra serve --extra websocket
source .venvs/pi05/bin/activate
python scripts/env/check_model_env.py --model pi05 --extra serve --extra websocket
```

Or install directly into an existing environment via `pip` extras (`pi05`, `pi0`, `groot`, `act`, `accelerate`, `serve`, `websocket`, `tensorboard`, `tracking`, `legacy-data`, `dev`):

```bash
pip install -e ".[pi05,accelerate,serve,websocket]"
```

**Requirements**: `Python >=3.10` (CI `3.11`), `PyTorch 2.10` (CUDA `12.8` / B300 supported), `LeRobot 0.3–0.4`, `Accelerate >=1.14`, and optional `Ray`/`RLinf` for online `RLToken`. See [`docs/environments.md`](docs/environments.md) for exact per-model dependency pins.

---

<a id="从哪里开始"></a>
## 🚀 Quick Start

### 1. Train a VLA Policy & Monitor with TensorBoard

`examples/train.sh` selects single-GPU `local`, multi-GPU `accelerate` (FSDP2), or `RLToken` Stage 2 (`rlinf` / `local`) automatically:

```bash
# Multi-GPU (or single-GPU via --gpus 0) Pi0.5 BC training
bash examples/train.sh \
  --config examples/configs/train/pi05.yaml \
  --gpus 0,1 \
  --run-name pi05_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# Enable Training-Time RTC (TTAC) — or switch config to act.yaml / groot.yaml / rltoken/stage1_pi05.yaml
bash examples/train.sh \
  --config examples/configs/train/pi05_rtc.yaml \
  --gpus 0,1 \
  --run-name pi05_rtc_demo \
  -- data.path=/path/to/lerobot_dataset model.checkpoint=/path/to/pi05_base_torch

# Launch TensorBoard on 127.0.0.1:6006
dobot-nexus tensorboard --logdir runs --port 6006
```

### 2. Offline Inference, RTC & HTTP/WS Serving

Pass a run directory, `latest_deployment.txt` pointer, or `step_XXXXXXXX` Schema v2 Artifact directory:

```bash
# Offline action-chunk prediction (.json or .npz observation -> actions.npz)
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions.npz

# Start loopback HTTP policy server (127.0.0.1:12021; set NEXUS_POLICY_TOKEN for non-loopback binds)
bash examples/infer.sh \
  --model pi05 \
  --artifact runs/pi05_demo/checkpoints/latest_deployment.txt \
  --serve

# Direct CLI with RTC inference config (mode=auto/prefix/guided/blend & AsyncPolicySession)
dobot-nexus serve --config examples/configs/infer/pi05_rtc.yaml \
  model.artifact=runs/pi05_rtc_demo/checkpoints/latest_deployment.txt runtime.device=cuda
```

### 3. Deploy to a Real Robot

- **5-Step Pi0.5 Onboarding (incl. 18D T-shirt folding in [§3.8](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务))**: [`01_environment.md`](docs/getting_started/01_environment.md) → [`02_data.md`](docs/getting_started/02_data.md) → [`03_training.md`](docs/getting_started/03_training.md) → [`04_inference.md`](docs/getting_started/04_inference.md) → [`05_deployment.md`](docs/getting_started/05_deployment.md).
- **ATOM D 18D Closed-Loop Folding**: [`docs/robots/atom_d_inference.md`](docs/robots/atom_d_inference.md) ([recipe](examples/recipes/infer/pi05_atom18.yaml)).
- **Dobot Dual-Arm 14D (`BC` / `Memory` / `RECAP` / `RLToken`)**: [`examples/real_robot/dobot_dual_arm_14d/README.md`](examples/real_robot/dobot_dual_arm_14d/README.md) & [`start_policy_server.sh`](examples/real_robot/start_policy_server.sh).

---

<a id="进阶参考"></a>
## 📚 Documentation Hub

| Category | Document | Scope |
| :--- | :--- | :--- |
| **Getting Started** | [01 Environment](docs/getting_started/01_environment.md) · [02 Data](docs/getting_started/02_data.md) · [03 Training](docs/getting_started/03_training.md) · [04 Inference](docs/getting_started/04_inference.md) · [05 Deployment](docs/getting_started/05_deployment.md) | End-to-end Pi0.5 BC walkthrough, LeRobot v2.1 checks, and [18D T-shirt folding (§3.8)](docs/getting_started/03_training.md#38-训练-18-维叠衣服任务) |
| **Models & Precision** | [Pi0.5](docs/pi05_training.md) · [Pi0](docs/pi0_training.md) · [GR00T](docs/groot.md) · [ACT](docs/act.md) · [Precision Matrix](docs/precision.md) · [Environments](docs/environments.md) | Model configs, normalization, FSDP2, resume, precision boundaries, and isolated venvs |
| **RLToken, RTC & Memory** | [RLToken Guide](docs/rltoken_implementation.md) · [TD3 Recipe](docs/rltoken_td3_recipe.md) · [Runtime & Retention](docs/rltoken_resource_management.md) · [VLA RTC](docs/rtc.md) · [Pi0.5 Memory](docs/pi05_memory.md) · [RECAP / ACP](docs/recap/README.md) · [ManiSkill Eval](docs/maniskill_evaluation_plan.md) | Residual/online RL, `runtime/ray`, TTAC / ΠGDM / async RTC, FrameSample memory, and RECAP labeling |
| **World Models (WM/WAM)** | [WM Overview](docs/wm/README.md) · [WM Plan](docs/wm/PLAN.md) · [Pseudocode](docs/wm/PSEUDOCODE.md) · [Sources](docs/wm/SOURCES.md) | Proposed `Wan2.2` video WM architecture draft and embodied dynamics design |
| **Real-Robot & Recipes** | [Real-Robot Index](examples/real_robot/README.md) · [ATOM D 18D](docs/robots/atom_d_inference.md) · [ATOM W 0759](examples/real_robot/atom_w_0759/README.md) · [ATOM DH 24D](docs/robots/atom_dh_24d.md) · [Dual-Arm 14D](examples/real_robot/dobot_dual_arm_14d/README.md) · [Data Conversion](data_processing/README.md) · [Recipes](examples/recipes/README.md) · [Examples](examples/README.md) | Robot launchers, hardware contracts, PKL converter, and task training/deployment recipes |
| **Engineering & Governance** | [Architecture Guide](docs/nexus_architecture_and_integration_guide.md) · [RLToken Architecture](docs/rltoken_nexus_architecture.md) · [Integration Rules](docs/code_integration_and_change_rules.md) · [AGENTS.md](AGENTS.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [Tests Guide](tests/README.md) | Module boundaries, contribution workflow, security model, and CPU contract test suite |

---

## 🗺️ Roadmap

<p align="center">
  <img src="docs/assets/capability-map.png" alt="Dobot Nexus Capability and Evolution Roadmap" width="96%">
</p>

- **Delivered (`v1.0+`)**: `Pi0.5`, `Pi0`, `GR00T-N1.7` (`BC` / `Memory` / `RECAP`), `ACT` (`BC` + Temporal Ensembling + LeRobot/ALOHA interop), `Pi0.5 RLToken` (`Stage 1` + `TD3` + `runtime/ray`), VLA-wide `RTC` (`TTAC` / ΠGDM / `AsyncPolicySession` / CUDA Graph), B300 SDPA auto-fallback, and Dual-Arm 14D / ATOM 18D real-robot runtimes.
- **Near-Term VLA & RL**: Configurable `zscore`/`quantile` normalization for Pi0, Learner prefetching / bounded async queues in `RLToken` ([`TODO.md`](TODO.md)), and formal 18D raw frame-wise data conversion.
- **Next Milestone — WM & WAM**: Land core WM contracts and `Wan2.2` (`TI2V-5B` / `I2V-A14B`) video generation pipelines ([`docs/wm/`](docs/wm/README.md)), followed by action-conditioned embodied dynamics toward unified **World-Action Models (WAM)**.

---

## 🏛️ License

Dobot Nexus is licensed under the **[Apache License 2.0](LICENSE)**. Third-party and per-model operator provenance notices are maintained in [`NOTICE`](NOTICE) and each module's `NOTICE.md`. Downloaded pretrained weights, datasets, hardware SDKs, and external dependencies remain subject to their respective licenses.
