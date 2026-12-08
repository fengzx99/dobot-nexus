"""Shared-vision DETR with a conditional variational action encoder."""

from __future__ import annotations

import hashlib
import io
import math
from itertools import chain
from pathlib import Path
from urllib.parse import urlsplit

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from dobot_nexus.core.artifacts import checkpoint_path_variants

from .attention import configure_cuda_sdpa_for_act
from .configuration import ActCoreConfig

_IMAGENET_SHA256 = {
    "resnet18-f37072fd.pth": "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec",
    "resnet34-b627a593.pth": "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f",
    "resnet50-11ad3fa6.pth": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
}


def read_tensor_file(path: Path, *, format_path: Path | None = None):
    if not path.is_file():
        raise FileNotFoundError(f"ACT weight file not found: {path}")
    suffix = next((p.suffix for p in checkpoint_path_variants(format_path or path)
                   if p.suffix in {".safetensors", ".pt", ".pth", ".ckpt", ".bin"}), None)
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError("Install safetensors to read ACT safetensors weights") from exc
        return load_file(str(path), device="cpu")
    if suffix is None:
        raise ValueError(f"Unsupported ACT weight file extension: {path.suffix}")
    return torch.load(path, weights_only=True, map_location="cpu")


def check_tensor(name, tensor, expected=None):
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_meta:
        raise ValueError(f"ACT weight {name} must be a dense materialized tensor")
    if expected is not None and (tensor.shape != expected.shape or tensor.dtype != expected.dtype):
        raise ValueError(
            f"ACT weight {name}: expected {tuple(expected.shape)} {expected.dtype}, "
            f"got {tuple(tensor.shape)} {tensor.dtype}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError(f"ACT weight {name} contains non-finite values")

    if name.rsplit(".", 1)[-1] == "running_var" and (tensor < 0).any():
        raise ValueError(f"ACT weight {name} contains negative running variance")


def _imagenet_state(url):
    filename = Path(urlsplit(url).path).name
    digest = _IMAGENET_SHA256.get(filename)
    if digest is None:
        raise ValueError(
            f"Unpinned torchvision backbone {filename!r}. Pin its full SHA-256 digest or use "
            "a verified local file via model.pretrained_backbone=/path/to/resnet.pth"
        )
    cache = Path(torch.hub.get_dir()) / "checkpoints" / filename
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(url, str(cache), hash_prefix=digest)
    # Deserialize the verified bytes, including when another worker updates the cache.
    payload = cache.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for cached torchvision backbone: {cache}")
    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)


def _build_backbone(cfg, initialize):
    try:
        from torchvision import models
        from torchvision.models._utils import IntermediateLayerGetter

        from .vision import ActFrozenBatchNorm2d
    except (ImportError, RuntimeError) as exc:
        raise ImportError("Install torchvision matching your torch version for ACT vision") from exc

    source = cfg.pretrained_backbone if initialize else None
    dilate = cfg.replace_final_stride_with_dilation
    backbone = getattr(models, cfg.backbone)(
        weights=None,
        norm_layer=ActFrozenBatchNorm2d,
        replace_stride_with_dilation=[False, False, dilate and cfg.backbone == "resnet50"],
    )
    if dilate and cfg.backbone != "resnet50":
        # torchvision BasicBlock constructors reject dilation. Keep the trained
        # kernels and sample layer4 densely by removing its first downsample.
        first = backbone.layer4[0]
        first.stride = 1
        first.conv1.stride = first.downsample[0].stride = (1, 1)
        convolutions = [first.conv2]
        for block in backbone.layer4[1:]:
            convolutions.extend((block.conv1, block.conv2))
        for conv in convolutions:
            conv.padding = conv.dilation = (2, 2)
    if source is not None and source is not False and source != "none":
        if source is True or source == "imagenet":
            state = _imagenet_state(models.get_model_weights(cfg.backbone).DEFAULT.url)
        else:
            state = read_tensor_file(Path(source).expanduser())
        if not isinstance(state, dict):
            raise ValueError("ACT pretrained backbone requires a ResNet state dict")
        expected = backbone.state_dict()
        for key, tensor in state.items():
            check_tensor(key, tensor, expected.get(key))
        # FrozenBatchNorm2d consumes the standard BatchNorm num_batches_tracked entries.
        backbone.load_state_dict(state, strict=True)
    return IntermediateLayerGetter(backbone, {"layer4": "feature_map"}), backbone.fc.in_features


def _sinusoids(positions, width):
    channels = torch.arange(width, device=positions.device)
    scales = 10000 ** (2 * (channels // 2).to(positions.dtype) / width)
    angles = positions.unsqueeze(-1) / scales
    return torch.where(channels % 2 == 0, angles.sin(), angles.cos())


def sinusoidal_position_embedding_1d(length, dimension):
    return _sinusoids(torch.arange(length, dtype=torch.float64), dimension).float()


class ActSinusoidalPositionEmbedding2d(nn.Module):
    """Encode each spatial axis with `dimension` channels, vertical axis first."""

    def __init__(self, dimension):
        super().__init__()
        self.dimension = dimension

    def forward(self, feature_map):
        height, width = feature_map.shape[-2:]
        grid = torch.ones((height, width), dtype=torch.float32, device=feature_map.device)
        y = grid.cumsum(0) / (height + 1e-6) * (2 * math.pi)
        x = grid.cumsum(1) / (width + 1e-6) * (2 * math.pi)
        pos = torch.cat((_sinusoids(y, self.dimension), _sinusoids(x, self.dimension)), dim=-1)
        return pos.permute(2, 0, 1).unsqueeze(0)


def _transformer_options(cfg):
    return dict(
        d_model=cfg.hidden_dim,
        nhead=cfg.nheads,
        dim_feedforward=cfg.dim_feedforward,
        dropout=cfg.dropout,
        activation=getattr(F, cfg.feedforward_activation),
        batch_first=True,
        norm_first=cfg.pre_norm,
    )


class ActEncoderLayer(nn.TransformerEncoderLayer):
    def __init__(self, cfg):
        super().__init__(**_transformer_options(cfg))
        if cfg.feedforward_activation == "glu":
            self.linear1 = nn.Linear(cfg.hidden_dim, 2 * cfg.dim_feedforward)

    def forward(self, x, pos, padding_mask=None):
        value = self.norm1(x) if self.norm_first else x
        query = value + pos
        attended = self.self_attn(
            query, query, value, key_padding_mask=padding_mask, need_weights=False
        )[0]
        x = x + self.dropout1(attended)
        if not self.norm_first:
            x = self.norm1(x)
        value = self.norm2(x) if self.norm_first else x
        x = x + self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(value)))))
        return x if self.norm_first else self.norm2(x)


class ActDecoderLayer(nn.TransformerDecoderLayer):
    def __init__(self, cfg):
        super().__init__(**_transformer_options(cfg))
        if cfg.feedforward_activation == "glu":
            self.linear1 = nn.Linear(cfg.hidden_dim, 2 * cfg.dim_feedforward)

    def forward(self, x, memory, query_pos, memory_pos):
        value = self.norm1(x) if self.norm_first else x
        query = value + query_pos
        x = x + self.dropout1(self.self_attn(query, query, value, need_weights=False)[0])
        if not self.norm_first:
            x = self.norm1(x)
        value = self.norm2(x) if self.norm_first else x
        attended = self.multihead_attn(
            value + query_pos, memory + memory_pos, memory, need_weights=False
        )[0]
        x = x + self.dropout2(attended)
        if not self.norm_first:
            x = self.norm2(x)
        value = self.norm3(x) if self.norm_first else x
        x = x + self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(value)))))
        return x if self.norm_first else self.norm3(x)


class ActEncoder(nn.Module):
    def __init__(self, cfg, *, is_vae_encoder=False):
        super().__init__()
        depth = cfg.vae_enc_layers if is_vae_encoder else cfg.enc_layers
        self.layers = nn.ModuleList(ActEncoderLayer(cfg) for _ in range(depth))
        self.norm = nn.LayerNorm(cfg.hidden_dim) if cfg.pre_norm else nn.Identity()
        self.gradient_checkpointing = False

    def forward(self, x, pos, padding_mask=None):
        for layer in self.layers:
            if self.training and self.gradient_checkpointing:
                x = checkpoint(layer, x, pos, padding_mask, use_reentrant=False)
            else:
                x = layer(x, pos, padding_mask)
        return self.norm(x)


class ActDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList(ActDecoderLayer(cfg) for _ in range(cfg.dec_layers))
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        self.gradient_checkpointing = False
        self._readout_frozen: dict[str, nn.Parameter] = {}
        self.set_readout(cfg.aloha_first_decoder_layer)

    def set_readout(self, first_layer):
        self.readout_depth = 1 if first_layer else len(self.layers)
        if first_layer:
            for name, parameter in self.layers.named_parameters():
                if not name.startswith("0.") and parameter.requires_grad:
                    parameter.requires_grad_(False)
                    self._readout_frozen[name] = parameter
        else:
            for name, parameter in self.layers.named_parameters():
                if self._readout_frozen.get(name) is parameter:
                    parameter.requires_grad_(True)
            self._readout_frozen.clear()

    def forward(self, x, memory, query_pos, memory_pos):
        for index in range(self.readout_depth):
            layer = self.layers[index]
            if self.training and self.gradient_checkpointing:
                x = checkpoint(layer, x, memory, query_pos, memory_pos, use_reentrant=False)
            else:
                x = layer(x, memory, query_pos, memory_pos)
        return self.norm(x)


class ActCore(nn.Module):
    def __init__(self, config: ActCoreConfig, *, initialize_backbone=True):
        super().__init__()
        configure_cuda_sdpa_for_act(config.hidden_dim // config.nheads)
        self.config = config
        width = config.hidden_dim
        self.backbone, channels = _build_backbone(config, initialize_backbone)
        self.encoder_img_feat_input_proj = nn.Conv2d(channels, width, kernel_size=1)
        self.encoder_robot_state_input_proj = nn.Linear(config.state_dim, width)
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, width)
        self.encoder_1d_feature_pos_embed = nn.Embedding(2, width)
        self.encoder_cam_feat_pos_embed = ActSinusoidalPositionEmbedding2d(width // 2)
        self.encoder = ActEncoder(config)
        self.decoder = ActDecoder(config)
        self.decoder_pos_embed = nn.Embedding(config.action_horizon, width)
        self.action_head = nn.Linear(width, config.action_dim)
        if config.use_vae:
            self.vae_encoder = ActEncoder(config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, width)
            self.vae_encoder_robot_state_input_proj = nn.Linear(config.state_dim, width)
            self.vae_encoder_action_input_proj = nn.Linear(config.action_dim, width)
            self.vae_encoder_latent_output_proj = nn.Linear(width, 2 * config.latent_dim)
            positions = sinusoidal_position_embedding_1d(2 + config.action_horizon, width)
            self.register_buffer("vae_encoder_pos_enc", positions.unsqueeze(0), persistent=False)
        for param in chain(self.encoder.parameters(), self.decoder.parameters()):
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)

    def backbone_parameter_ids(self):
        return {id(parameter) for parameter in self.backbone.parameters()}

    def set_gradient_checkpointing(self, enabled):
        self.encoder.gradient_checkpointing = self.decoder.gradient_checkpointing = enabled
        if self.config.use_vae:
            self.vae_encoder.gradient_checkpointing = enabled

    def _predict(self, state, images, latent):
        if state.ndim != 2 or state.shape[-1] != self.config.state_dim:
            raise ValueError(f"ACT state must have shape [B,{self.config.state_dim}]")
        if (
            images.ndim != 5
            or images.shape[0] != len(state)
            or images.shape[1] == 0
            or images.shape[2] != 3
        ):
            raise ValueError("ACT images must have shape [B,N_cam,3,H,W]")
        batch, cameras = images.shape[:2]
        features = self.backbone(images.flatten(0, 1))["feature_map"]
        features = self.encoder_img_feat_input_proj(features)
        spatial_pos = self.encoder_cam_feat_pos_embed(features).to(features.dtype)
        # Cameras share weights and each starts its own spatial coordinate system.
        vision = features.flatten(2).transpose(1, 2).reshape(batch, -1, self.config.hidden_dim)
        spatial_pos = spatial_pos.flatten(2).transpose(1, 2).repeat(1, cameras, 1)
        prefix = torch.stack(
            (self.encoder_latent_input_proj(latent), self.encoder_robot_state_input_proj(state)), 1
        )
        pos = torch.cat((self.encoder_1d_feature_pos_embed.weight[None], spatial_pos), 1)
        memory = self.encoder(torch.cat((prefix, vision), 1), pos)
        queries = self.decoder_pos_embed.weight[None]
        target = memory.new_zeros((batch, self.config.action_horizon, self.config.hidden_dim))
        return self.action_head(self.decoder(target, memory, queries, pos))

    def forward_train(self, state, images, actions, action_is_pad):
        cfg = self.config
        if actions.shape != (len(state), cfg.action_horizon, cfg.action_dim):
            raise ValueError("ACT actions must have shape [B,action_horizon,action_dim]")
        if action_is_pad.shape != actions.shape[:2] or action_is_pad.dtype != torch.bool:
            raise ValueError("ACT action_is_pad must be boolean [B,action_horizon]")
        valid = (~action_is_pad).unsqueeze(-1)
        actions_clean = torch.where(valid, actions, 0.0)
        if cfg.use_vae:
            tokens = torch.cat(
                (
                    self.vae_encoder_cls_embed.weight.expand(len(state), 1, -1),
                    self.vae_encoder_robot_state_input_proj(state).unsqueeze(1),
                    self.vae_encoder_action_input_proj(actions_clean),
                ),
                dim=1,
            )
            mask = F.pad(action_is_pad, (2, 0), value=False)
            pos = self.vae_encoder_pos_enc.to(dtype=tokens.dtype)
            cls_token = self.vae_encoder(tokens, pos, mask)[:, 0]
            mu, logvar = self.vae_encoder_latent_output_proj(cls_token).float().chunk(2, dim=-1)
            latent = (mu + torch.randn_like(mu) * (0.5 * logvar).exp()).to(state.dtype)
            kl_loss = (-0.5 * (1 + logvar - mu.square() - logvar.exp())).sum(1).mean()
        else:
            latent = state.new_zeros((len(state), cfg.latent_dim))
            kl_loss = state.new_zeros(())
        prediction = self._predict(state, images, latent)
        l1_loss = (F.l1_loss(prediction, actions_clean, reduction="none") * valid).mean()
        return l1_loss + cfg.kl_weight * kl_loss, {
            "l1_loss": l1_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "pad_fraction": action_is_pad.float().mean().detach(),
        }

    def forward_infer(self, state, images):
        latent = state.new_zeros((len(state), self.config.latent_dim))
        return self._predict(state, images, latent)
