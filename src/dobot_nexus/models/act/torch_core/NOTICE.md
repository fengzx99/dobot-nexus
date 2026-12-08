# Action Chunking Transformer

Dobot Nexus implements ACT in native PyTorch under the Apache License 2.0.
The operators use torchvision ResNet backbones and support LeRobot and ALOHA
checkpoint layouts.

The architecture follows Zhao et al., *Learning Fine-Grained Bimanual
Manipulation with Low-Cost Hardware* (2023). The original ALOHA ACT code is
copyright © 2023 Tony Z. Zhao, MIT License. [Paper](https://arxiv.org/abs/2304.13705)
and [reference implementation](https://github.com/tonyzhaozh/act).

Tensor names, positional encodings and the masked objective follow Hugging Face
LeRobot ACT, copyright © 2024 Tony Z. Zhao and the HuggingFace Inc. team,
Apache License 2.0. [LeRobot ACT](https://github.com/huggingface/lerobot/tree/v0.3.3/src/lerobot/policies/act).
