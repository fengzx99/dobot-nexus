"""ACT integration with the common behavior cloning trainer and inference policy."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from dobot_nexus.core.contracts import (
    ObservationBatch,
    PolicyOutput,
    PolicySpec,
    SamplingOptions,
    TrainOutput,
)
from dobot_nexus.data import save_norm_stats
from dobot_nexus.models.base import BaseVLAModule

from .configuration_act import ActConfig, validate_artifact_data_overrides
from .data_adapter_act import ActDataAdapter
from .torch_core.act import ActCore
from .training.checkpoint import export_act_deployment, restore_act_checkpoint, strip_state_dict


class ActModel(BaseVLAModule):
    validate_artifact_data_overrides = staticmethod(validate_artifact_data_overrides)

    def __init__(self, config, *, mode):
        super().__init__()
        self.mode = mode
        cfg = ActConfig.from_config(config, mode=mode)
        self.core_model = ActCore(cfg.core_config(), initialize_backbone=not cfg.checkpoint)
        stats = None
        if cfg.checkpoint:
            stats, checkpoint_format = restore_act_checkpoint(
                self.core_model,
                cfg.checkpoint,
                image_norm=cfg.image_norm,
                field_mapping=config["data"]["field_mapping"],
                allow_artifact_codec_override=cfg.allow_artifact_codec_override,
                metadata=cfg.checkpoint_metadata,
            )
            if checkpoint_format == "lerobot":
                requested = config["model"].get("norm_convention")
                if requested == "nexus" and not cfg.allow_artifact_codec_override:
                    raise ValueError(
                        "LeRobot checkpoints require model.norm_convention=lerobot. "
                        "Set model.allow_artifact_codec_override=true for intentional transfer"
                    )
                cfg = replace(cfg, norm_convention=requested or "lerobot")
        self.core_config = self.core_model.config
        self.act_config = replace(
            cfg, aloha_first_decoder_layer=self.core_config.aloha_first_decoder_layer
        )
        self.adapter = ActDataAdapter(self.act_config, config, mode=mode, checkpoint_stats=stats)
        if mode == "train":
            self._record_config(config)
            if config.get("train", {}).get("gradient_checkpointing", False):
                self.gradient_checkpointing_enable()
        else:
            if cfg.precision == "bf16":
                for parameter in self.core_model.parameters():
                    if parameter.is_floating_point():
                        parameter.data = parameter.detach().to(torch.bfloat16)
            self.eval()

    @classmethod
    def from_config(cls, config, *, mode: str):
        return cls(config, mode=mode)

    def _record_config(self, config):
        cfg = self.act_config
        config["model"].update(
            **self.core_config.to_dict(),
            precision=cfg.precision,
            lr_backbone=cfg.lr_backbone,
            image_size=list(cfg.image_size),
            image_norm=cfg.image_norm,
            norm_convention=cfg.norm_convention,
            image_resize_mode=cfg.image_resize_mode,
            camera_names=list(cfg.camera_names),
        )
        pipeline = self.adapter.pipeline
        config["data"]["normalization"] = pipeline.normalization
        if pipeline.norm_stats_path and cfg.resume_stats_path is None:
            config["data"]["norm_stats_path"] = str(pipeline.norm_stats_path)

    def build_train_dataloader(self, config):
        if self.mode != "train":
            raise RuntimeError("ACT training dataloader requires train mode")
        loader = self.adapter.pipeline.build_dataloader()
        source = loader.dataset.source
        if not source.is_local:
            config["data"]["revision"] = source.resolved_revision
        self._record_config(config)
        return loader

    def training_step(self, batch) -> TrainOutput:
        if self.mode != "train":
            raise RuntimeError("ACT training_step requires train mode")
        parameter = next(self.core_model.parameters())
        loss, metrics = self.core_model.forward_train(
            batch["state"].to(parameter),
            batch["images"].to(parameter),
            batch["actions"].to(parameter),
            batch["action_is_pad"].to(parameter.device),
        )
        return TrainOutput(loss=loss, metrics=metrics)

    @torch.no_grad()
    def predict_action_chunk(
        self,
        observation: ObservationBatch,
        options: SamplingOptions,
    ) -> PolicyOutput:
        if self.mode != "infer":
            raise RuntimeError("ACT predict_action_chunk requires infer mode")
        encoded = self.adapter.encode_observation(observation)
        parameter = next(self.core_model.parameters())
        actions = self.core_model.forward_infer(
            encoded["state"].to(parameter), encoded["images"].to(parameter)
        )
        return self.adapter.decode_actions(actions, aux={"raw_state": encoded["raw_state"]})

    @property
    def policy_spec(self) -> PolicySpec:
        cfg = self.act_config
        return PolicySpec(
            model_name="act",
            implementation="dobot-nexus-act-torch",
            camera_names=cfg.camera_names,
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            action_horizon=cfg.action_horizon,
            image_size=cfg.image_size,
        )

    def get_param_groups(self, optim_config):
        backbone_ids = self.core_model.backbone_parameter_ids()
        main, vision = [], []
        for param in self.parameters():
            if param.requires_grad:
                group = vision if id(param) in backbone_ids else main
                group.append(param)
        return [
            {"params": main, "lr": optim_config.get("lr", 1e-4)},
            {"params": vision, "lr": self.act_config.lr_backbone},
        ]

    def gradient_checkpointing_enable(self):
        self.core_model.set_gradient_checkpointing(True)

    def gradient_checkpointing_disable(self):
        self.core_model.set_gradient_checkpointing(False)

    def save_nexus_weights(self) -> bool:
        return False

    def export_backend_state_dict(self, state_dict):
        return strip_state_dict(state_dict)

    def export_deployment_artifacts(self, *, source_weights: Path, artifact_dir: Path):
        stats = self.adapter.pipeline.stats
        if stats is None:
            raise ValueError("Resolve ACT normalization statistics before exporting")
        # A deployed policy always has complete vision weights, including for an
        # originally local pretrained backbone. It needs no initializer at load time.
        files = export_act_deployment(
            replace(self.core_config, pretrained_backbone=None),
            artifact_dir,
            norm_convention=self.act_config.norm_convention,
        )
        files["norm_stats"] = "deployment/assets/norm_stats.json"
        save_norm_stats(artifact_dir / files["norm_stats"], stats)
        return files

    def artifact_metadata(self):
        cfg = self.act_config
        metadata = {
            **super().artifact_metadata(),
            "family": "act",
            "precision": cfg.precision,
            "backbone": cfg.backbone,
            "use_vae": cfg.use_vae,
            "image_resize_mode": cfg.image_resize_mode,
            "image_norm": cfg.image_norm,
            "normalization": self.adapter.pipeline.normalization,
            "norm_convention": cfg.norm_convention,
        }
        local = self.adapter.pipeline.source_is_local
        if local is not None:
            metadata["data_source"] = "local" if local else "hub"
        return metadata
