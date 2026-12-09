# ACT（Action Chunking with Transformers）行为克隆训练与推理指南

本文说明如何在 Dobot Nexus v2 中使用原生自包含的 **ACT（`ActModel`）** 完成 **行为克隆（BC）** 从头训练、微调、外部 LeRobot / ALOHA 权重导入、Schema v2 Artifact 导出、离线评测、HTTP / OpenPI WebSocket 服务部署，以及可选的 **Temporal Ensembling（时间集成）** 与通用块空间 **RTC `blend`** 推理。

> **范围说明**：当前 ACT 集成聚焦于 **行为克隆（BC）**（支持 `BCTrainer`、`InferencePolicy`、`PolicySession`、`AsyncPolicySession`、HTTP 与 OpenPI WebSocket）；不包含 Memory、RECAP 或 RLToken 扩展。

---

## 1. 架构与能力边界

`src/dobot_nexus/models/act/` 采用与 `models/pi05/`、`models/groot/` 一致的自包含设计：

- **原生 PyTorch DETR-CVAE 算子（`models/act/torch_core/`）**：纯 `torch` + 延迟导入 `torchvision` 实现，包含共享视觉骨干（`resnet18` 默认，支持 `resnet34` / `resnet50` + `FrozenBatchNorm2d` + 可选 `replace_final_stride_with_dilation`）、2D 正弦空间位置编码、多视角特征展平、条件变分自编码器（CVAE，`use_vae: true`）以及 DETR Transformer Encoder-Decoder，不依赖上游 `lerobot` 模型实现。
- **任意本体与多相机支持**：支持任意 `state_dim`、`action_dim`、`action_horizon`（默认 `100`）与任意数量相机（按 `data.field_mapping.images` 声明顺序对齐，不依赖文本语言指令）。
- **数据、填充与归一化管线（`models/act/data/`）**：复用 `dobot_nexus.data` 读取 LeRobot v2.1 / v3 数据集（含 `<action_key>_is_pad` 回合尾部填充掩码），在 CVAE 编码器注意力掩码与 Masked L1 损失中精确忽略填充时间步；支持 `zscore`（默认）与 `quantile` 归一化、`absolute`（默认）与 `delta` 动作变换，以及可配置的 `image_resize_mode`（`resize` 默认 / `resize_with_pad`）与 `image_norm`（`imagenet` 默认 / `none`）。
- **混合精度与分布式契约**：ACT 为轻量级模型（ResNet18 + Transformer 约 50M 参数），默认配置为 **FP32 单卡或 DDP 训练**（`model.precision: fp32`、`runtime.precision: fp32`、`runtime.fsdp.enabled: false`），同时兼容 `bf16` 混合精度（内置 NVIDIA Blackwell B300 `sm_103` cuDNN SDPA 自动探测回退）、`lr_backbone` 骨干独立学习率分组（默认 `1e-5`，主网络 `1e-4`）以及多卡 `Accelerate` DDP / FSDP2。
- **100% 自包含 Schema v2 Artifact**：每次导出检查点生成 `deployment/pytorch/full_weights.pt`、`deployment/act_config.json`、`deployment/assets/norm_stats.json`、`config_resolved.yaml` 与 `manifest.yaml`，脱离原始训练目录或预训练视觉骨干文件即可离线加载。

---

## 2. 独立环境准备

ACT 仅依赖 PyTorch、TorchVision、LeRobot 数据读取组件及轻量图像处理库，无需 `transformers` 或 `diffusers`：

```bash
python3.11 scripts/env/create_model_env.py --model act --extra serve --extra websocket
source .venvs/act/bin/activate
python scripts/env/check_model_env.py --model act --extra serve --extra websocket
```

也可直接通过 `pip` extras 安装到兼容环境：

```bash
pip install -e ".[act,accelerate,serve,websocket]"
```

详情参见 [模型环境与安装入口](environments.md)。

---

## 3. 权重初始化与外部检查点互操作

`ActModel` 支持四种权重初始化/加载来源（均执行严格 `weights_only=True` 与形状/元数据防呆校验，拒绝静默缺省）：

1. **从头训练（默认 `model.checkpoint: null`）**
   - `model.pretrained_backbone: imagenet`（默认）：加载 TorchVision 官方 ImageNet ResNet 权重，强制校验完整 64 位 SHA-256 摘要并使用 `weights_only=True` 反序列化。
   - `model.pretrained_backbone: /path/to/resnet.pth`：从本地已验证权重文件初始化视觉骨干（适用于离线训练集群）。
   - `model.pretrained_backbone: none`（或 `false`）：视觉骨干与 Transformer 全部随机初始化。
2. **基于 Nexus Schema v2 Artifact 继续微调或精确续训**
   - **微调**：设置 `model.checkpoint=/path/to/artifact_or_latest_deployment.txt`，自动继承 `deployment/act_config.json`、`config_resolved.yaml` 与 `deployment/assets/norm_stats.json` 中的结构与编解码契约。
   - **断点续训**：设置 `train.resume_from=auto` 或具体 `step_XXXXXXXX` 目录（并遵循 `train.trust_resume_checkpoint=true`），恢复完整优化器、学习率调度器与数据进度。
3. **直接加载 Hugging Face LeRobot ACT 检查点（v0.3 与 v0.4）**
   - 将 `model.checkpoint` 指向 LeRobot ACT 检查点目录（包含 `model.safetensors` 或 `pytorch_model.bin` 及 `config.json`）。
   - 自动识别并兼容 **LeRobot v0.3 内嵌归一化 buffer**（`normalize_inputs.*` / `unnormalize_outputs.*`）与 **LeRobot v0.4 独立 Processor sidecar**（`policy_preprocessor.json` / `policy_postprocessor.json` 及配套 `.safetensors`），自动保留 LeRobot 的 `std + 1e-8` 归一化算术契约（`model.norm_convention: lerobot`）以及保存的 `n_action_steps` / `temporal_ensemble_coeff` 推理节拍。
   - 若 LeRobot `config.json` 与当前配置存在冲突（如变更 `image_norm`、`dropout`、`kl_weight` 或相机映射用于迁移微调），需显式开启 `model.allow_artifact_codec_override=true`（结构维度与层数等不可变字段仍强制一致）。
4. **直接加载原版 Tony Zhao ALOHA ACT 检查点（`policy_best.ckpt`）**
   - 将 `model.checkpoint` 指向 ALOHA `DETRVAE` 检查点文件或目录，自动完成权重键名映射，并保持原版 ALOHA 第一层解码器读出语义（`aloha_first_decoder_layer: true`），同时冻结未参与读出的下游解码器层以兼容多卡 DDP。
   - 原版 ALOHA 检查点不包含归一化统计量，用于推理或微调时需通过 `data.norm_stats_path` 提供对应的 `norm_stats.json`（或从训练数据集自动计算）。

---

## 4. 启动 BC 训练

通用训练模板位于 [`examples/configs/train/act.yaml`](../examples/configs/train/act.yaml)（与打包模板 `src/dobot_nexus/models/act/templates/train.yaml` 逐字节一致）：

```bash
# 单卡 BC 训练（默认 FP32 + ImageNet ResNet18 + zscore + absolute）
bash examples/train.sh \
  --python .venvs/act/bin/python \
  --config examples/configs/train/act.yaml \
  --gpus 0 \
  --run-name act_bc_demo \
  -- \
  data.path=/path/to/lerobot_dataset

# 多卡 DDP 训练（离线环境指定本地 ResNet18 权重）
bash examples/train.sh \
  --python .venvs/act/bin/python \
  --config examples/configs/train/act.yaml \
  --gpus 0,1 \
  --run-name act_bc_ddp \
  -- \
  data.path=/path/to/lerobot_dataset \
  model.pretrained_backbone=/path/to/resnet18-f37072fd.pth \
  data.batch_size=16

# 从 LeRobot ACT 检查点迁移微调
bash examples/train.sh \
  --python .venvs/act/bin/python \
  --config examples/configs/train/act.yaml \
  --gpus 0 \
  --run-name act_finetune \
  -- \
  data.path=/path/to/lerobot_dataset \
  model.checkpoint=/path/to/lerobot_act_ckpt
```

> **提示**：Nexus YAML 配方中请使用规范字段名（如 `model.action_horizon`、`model.nheads`、`model.hidden_dim`、`model.backbone`）；外部 LeRobot `config.json` 中的别名字段（`chunk_size`、`n_heads`、`dim_model`、`vision_backbone` 等）仅在导入外部检查点时自动转换。

### 常用模型与数据参数

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `model.checkpoint` | `null` | 可选 Nexus Artifact、LeRobot ACT 目录或 ALOHA `.ckpt` 路径 |
| `model.backbone` | `"resnet18"` | 共享视觉骨干（`resnet18` / `resnet34` / `resnet50`） |
| `model.pretrained_backbone` | `"imagenet"` | `imagenet`（校验 64 位 SHA-256）、`none` 或本地 `.pth` 路径 |
| `model.replace_final_stride_with_dilation` | `false` | 将 `layer4` 末级步幅替换为扩张卷积以提高空间特征分辨率 |
| `model.lr_backbone` | `1.0e-5` | 视觉骨干参数组学习率（其余参数使用 `optim.lr`，默认 `1.0e-4`） |
| `model.state_dim` / `model.action_dim` | `14` / `14` | 机器人公开状态与动作维度（支持任意正整数） |
| `model.action_horizon` | `100` | 动作块预测长度 $H$（对应 ACT `chunk_size`） |
| `model.use_vae` | `true` | 是否启用 CVAE 风格潜在变量编码器 |
| `model.latent_dim` / `model.kl_weight` | `32` / `10.0` | CVAE 潜在维度与 KL 散度损失权重 $\beta$ |
| `model.hidden_dim` / `model.dim_feedforward` | `512` / `3200` | Transformer 隐藏维度与 FFN 中间维度 |
| `model.enc_layers` / `model.dec_layers` / `model.vae_enc_layers` | `4` / `7` / `4` | 主编码器、解码器与 CVAE 编码器层数 |
| `model.nheads` / `model.dropout` / `model.pre_norm` | `8` / `0.1` / `false` | 多头注意力头数、Dropout 与 Pre-Norm 开关 |
| `model.image_size` | `[480, 640]` | 输入图像目标尺寸 `[H, W]` |
| `model.image_resize_mode` | `"resize"` | `resize`（默认双线性拉伸）或 `resize_with_pad`（等比缩放黑边填充） |
| `model.image_norm` | `"imagenet"` | `imagenet`（标准 ImageNet 均值/方差）或 `none`（仅 `[0, 1]` 缩放） |
| `model.precision` | `"fp32"` | 权重与计算精度（`fp32` 默认，支持 `bf16`） |
| `data.normalization` | `"zscore"` | 状态/动作归一化模式（`zscore` 默认，可选 `quantile`） |
| `data.transforms.action.type` | `"absolute"` | 动作空间语义（`absolute` 默认，可选 `delta` 及 `delta_mask`） |
| `data.field_mapping.images` | 三相机示例 | 公开相机名到 LeRobot 图像/视频特征列的有序映射 |

---

## 5. 离线推理、Temporal Ensembling 与服务部署

通用推理配置位于 [`examples/configs/infer/act.yaml`](../examples/configs/infer/act.yaml)（默认服务端口 `127.0.0.1:12022`）：

```bash
# 1) 离线单次动作块预测（输出 float32[B, H, action_dim] 到 actions.npz）
bash examples/infer.sh \
  --python .venvs/act/bin/python \
  --model act \
  --artifact runs/act_bc_demo/checkpoints/latest_deployment.txt \
  --input /path/to/observation.npz \
  --output actions.npz

# 2) 启动本机回环 HTTP 策略服务（/predict, /act, /sessions, /reset）
bash examples/infer.sh \
  --python .venvs/act/bin/python \
  --model act \
  --artifact runs/act_bc_demo/checkpoints/latest_deployment.txt \
  --serve

# 3) 直接加载外部 LeRobot ACT 检查点推理（无需预先转换格式）
dobot-nexus infer \
  --config examples/configs/infer/act.yaml \
  --input /path/to/observation.npz \
  --output actions.npz \
  model.artifact=null \
  model.checkpoint=/path/to/lerobot_act_ckpt
```

同时支持通过 [`examples/real_robot/start_policy_server.sh`](../examples/real_robot/start_policy_server.sh)（自动分发至模型无关的 `dobot_nexus.modules.serving.openpi_server`，无需 Pi0.5 依赖）启动 OpenPI WebSocket 策略服务。对接 XTrainer 双臂 14D 时，训练建议使用 `224×224` 配方 [`examples/recipes/act_xtrainer14_bc.yaml`](../examples/recipes/act_xtrainer14_bc.yaml)，部署示例：

```bash
POLICY_PYTHON=.venvs/act/bin/python GPU=0 POLICY_PORT=8000 \
bash examples/real_robot/dobot_dual_arm_14d/start_policy_server.sh \
  runs/act_xtrainer14_bc/checkpoints/latest_deployment.txt \
  --config examples/recipes/infer/act_xtrainer14.yaml
```

> 注：OpenPI WebSocket 路径返回完整动作块由客户端切片执行（Chunk Execution）；如需启用 Temporal Ensembling，请使用 Python `PolicySession` 或 HTTP `/sessions` + `/act`。

### 三种在线执行模式对比

| 执行模式 | 配置方式 | 适用场景与约束 |
| --- | --- | --- |
| **标准开环分块（Chunk Execution，默认）** | `inference.execute_steps: null`（默认取训练 `action_horizon`，或设 `1..H`） | 吞吐最高；每执行 `execute_steps` 步推理一次新动作块 |
| **Temporal Ensembling（时间集成，可选）** | `inference.execute_steps: 1` + `inference.temporal_ensemble_coeff: 0.01` | 每步重推理并对重叠动作按 $w_i = \exp(-m \cdot i)$ 指数加权融合；状态仅在 `PolicySession` 维护，`reset()` 清空；与 RTC 互斥，不支持 `AsyncPolicySession` |
| **通用块空间 RTC 软融合（`blend`）** | `inference.rtc.enabled: true`、`inference.rtc.mode: blend`（支持 `AsyncPolicySession`） | 高频闭环控制下后台异步预取新动作块并平滑过渡（ACT 不支持训练期 TTAC 或原生引导去噪） |

在 Python 中通过 `PolicySession` 启用 Temporal Ensembling 示例：

```python
from dobot_nexus.core.config import load_config
from dobot_nexus.inference import SessionOptions, load_policy

cfg = load_config(
    "examples/configs/infer/act.yaml",
    ["model.artifact=runs/act_bc_demo/checkpoints/latest_deployment.txt"],
    expected_task="infer",
)
policy = load_policy(cfg)

# 启用 ACT 时间集成（m = 0.01，必须配合 execute_steps=1）
session = policy.create_session(
    SessionOptions(execute_steps=1, temporal_ensemble_coeff=0.01)
)
action = session.act(observation)
session.reset()  # 切换回合时清空历史集成队列
```

若导入的 LeRobot 检查点自带 `temporal_ensemble_coeff`，在配置中省略该字段会自动继承，显式设置 `inference.temporal_ensemble_coeff=null` 可主动关闭时间集成并回退到分块执行。
