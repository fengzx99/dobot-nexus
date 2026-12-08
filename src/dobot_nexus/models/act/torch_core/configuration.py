"""Serializable configuration of the ACT tensor operators."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

LEROBOT_CONFIG_ALIASES = {
    "chunk_size": "action_horizon",
    "vision_backbone": "backbone",
    "dim_model": "hidden_dim",
    "n_encoder_layers": "enc_layers",
    "n_decoder_layers": "dec_layers",
    "n_vae_encoder_layers": "vae_enc_layers",
    "n_heads": "nheads",
}


def validate_recipe_keys(model, source="Nexus recipe"):
    if not isinstance(model, Mapping):
        raise ValueError(f"Expected an ACT model mapping in {source}")
    for alias, canonical in LEROBOT_CONFIG_ALIASES.items():
        if alias in model:
            raise ValueError(f"{source} uses model.{alias}. Use model.{canonical} for Nexus ACT.")


@dataclass(frozen=True)
class ActCoreConfig:
    state_dim: int = 14
    action_dim: int = 14
    action_horizon: int = 100
    backbone: str = "resnet18"
    pretrained_backbone: str | bool | None = "imagenet"
    replace_final_stride_with_dilation: bool = False
    use_vae: bool = True
    latent_dim: int = 32
    kl_weight: float = 10.0
    hidden_dim: int = 512
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    enc_layers: int = 4
    dec_layers: int = 7
    vae_enc_layers: int = 4
    nheads: int = 8
    dropout: float = 0.1
    pre_norm: bool = False
    # Original ALOHA policies regress actions from transformer(...)[0].
    aloha_first_decoder_layer: bool = False

    def __post_init__(self):
        self.validate()

    def validate(self):
        for name in (
            "state_dim",
            "action_dim",
            "action_horizon",
            "latent_dim",
            "hidden_dim",
            "dim_feedforward",
            "enc_layers",
            "dec_layers",
            "vae_enc_layers",
            "nheads",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"model.{name} must be a positive integer")
        if self.hidden_dim % self.nheads or self.hidden_dim % 2:
            raise ValueError("model.hidden_dim must be even and divisible by model.nheads")
        if self.backbone not in {"resnet18", "resnet34", "resnet50"}:
            raise ValueError("model.backbone must be resnet18, resnet34 or resnet50")
        if self.pretrained_backbone is not None and not (
            type(self.pretrained_backbone) is bool
            or isinstance(self.pretrained_backbone, (str, Path))
            and str(self.pretrained_backbone)
        ):
            raise ValueError("model.pretrained_backbone requires imagenet, none or a file path")
        if self.feedforward_activation not in {"relu", "gelu", "glu"}:
            raise ValueError("model.feedforward_activation must be relu, gelu or glu")
        for name in (
            "use_vae",
            "pre_norm",
            "replace_final_stride_with_dilation",
            "aloha_first_decoder_layer",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"model.{name} must be boolean")
        for name in ("kl_weight", "dropout"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"model.{name} must be a finite nonnegative number")
        if self.dropout >= 1:
            raise ValueError("model.dropout must be less than one")

    def to_dict(self):
        result = asdict(self)
        if isinstance(self.pretrained_backbone, Path):
            result["pretrained_backbone"] = str(self.pretrained_backbone)
        return result

    @classmethod
    def from_dict(cls, values):
        return cls(**values)
