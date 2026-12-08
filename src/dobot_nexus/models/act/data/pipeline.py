"""The ACT image, state and action codec shared by BC training and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dobot_nexus.data import (
    ActionTransform,
    apply_action_transform,
    convert_image,
    image_uint8,
    invert_action_transform,
    load_norm_stats,
    normalize,
    resize_with_pad,
    unnormalize,
    validate_norm_stats,
)
from dobot_nexus.data.lerobot import (
    LeRobotNormStatsSpec,
    LeRobotSource,
    resolve_or_compute_lerobot_norm_stats,
)

from .codec import validate_codec_field
from .source import build_source
from .statistics import check_stats_override


class ActTrainDataset(Dataset):
    def __init__(self, source, pipeline):
        self.source = source
        self.pipeline = pipeline

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        return self.pipeline.encode_train_sample(
            self.source[index],
            require_padding=isinstance(self.source, LeRobotSource),
            dataset_root=getattr(self.source, "dataset_root", None),
        )


class ActPipeline:
    def __init__(self, root_config, model_config, *, mode=None, checkpoint_stats=None):
        self.source_is_local = None
        self.root_config = root_config
        self.config = model_config
        data = root_config["data"]
        mapping = data["field_mapping"]
        self.state_key = mapping.get("state", "observation.state")
        self.action_key = mapping.get("action", "action")
        self.normalization = data.get("normalization", "zscore")
        validate_codec_field("normalization", self.normalization)
        action = data.get("transforms", {}).get("action", {})
        self.action_transform = ActionTransform.create(
            action.get("type", "absolute"),
            action.get("delta_mask"),
            action_dim=model_config.action_dim,
        )
        external = model_config.checkpoint and not model_config.artifact
        if (
            external
            and not model_config.allow_artifact_codec_override
            and (self.action_transform.kind != "absolute" or self.normalization != "zscore")
        ):
            raise ValueError(
                "External ACT checkpoints require absolute actions and data.normalization=zscore. "
                "Set model.allow_artifact_codec_override=true for intentional transfer"
            )
        if (
            self.action_transform.kind == "delta"
            and model_config.state_dim != model_config.action_dim
        ):
            raise ValueError("ACT delta actions require matching state and action dimensions")

        self.stats = None
        self.norm_stats_path = None
        stats_path = model_config.resume_stats_path or data.get("norm_stats_path")
        if stats_path:
            self._load_stats(stats_path, checkpoint_stats=checkpoint_stats)
        elif (
            checkpoint_stats
            and self.normalization == "zscore"
            and self.action_transform.kind == "absolute"
        ):
            self._set_stats(checkpoint_stats)
        elif (mode or root_config["task"]) != "train":
            raise ValueError(
                "ACT inference requires normalization statistics for the selected codec"
            )

    def _load_stats(self, path, *, checkpoint_stats=None):
        path = Path(path).expanduser()
        if path.is_dir():
            path = path / "norm_stats.json"
        supplied = load_norm_stats(path)
        if checkpoint_stats is not None and not self.config.allow_artifact_codec_override:
            check_stats_override(
                supplied,
                checkpoint_stats,
                self.root_config["data"]["field_mapping"],
                normalization=self.normalization,
                norm_convention=self.config.norm_convention,
            )
        self._set_stats(supplied)
        self.norm_stats_path = path.resolve()

    def _set_stats(self, stats):
        result = {}
        for name, key, width in (
            ("state", self.state_key, self.config.state_dim),
            ("actions", self.action_key, self.config.action_dim),
        ):
            value = stats.get(name, stats.get(key))
            if value is None:
                raise ValueError(f"Missing ACT {name} normalization statistics")
            validate_norm_stats(value, width, name=name, mode=self.normalization)
            result[name] = value
        self.stats = result

    def _transform_stats(self, value, name, *, inverse=False):
        stats = self.stats[name]
        if self.config.norm_convention == "lerobot" and self.normalization == "zscore":
            value = np.asarray(value, dtype=np.float32)
            width = value.shape[-1]
            mean = stats.mean[..., :width].astype(np.float32, copy=False)
            std = stats.std[..., :width].astype(np.float32, copy=False)
            if np.broadcast_shapes(mean.shape, value.shape) != value.shape:
                raise ValueError(f"LeRobot {name} statistics would expand shape {value.shape}")
            if inverse:
                return value * std + mean
            return (value - mean) / (std + np.float32(1e-8))
        transform = unnormalize if inverse else normalize
        return transform(value, stats, mode=self.normalization)

    def _state(self, raw_state):
        if self.stats is None:
            raise RuntimeError("Build the ACT dataloader or set data.norm_stats_path first")
        if raw_state.shape[-1:] != (self.config.state_dim,):
            raise ValueError(
                f"Expected ACT state_dim={self.config.state_dim}, got {raw_state.shape}"
            )
        state = self._transform_stats(raw_state, "state")
        return torch.as_tensor(state, dtype=torch.float32)

    def _image(self, frame, *, root=None):
        array = image_uint8(frame, root=root) if isinstance(frame, dict) else convert_image(frame)
        height, width = self.config.image_size
        if array.shape[:2] != (height, width):
            try:
                from PIL import Image, ImageOps
            except ImportError as exc:
                raise ImportError("Install Pillow to resize ACT camera images") from exc
            if self.config.image_resize_mode == "resize_with_pad" and height == width:
                array = resize_with_pad(array, height)
            else:
                image = Image.fromarray(array)
                size = (width, height)
                if self.config.image_resize_mode == "resize_with_pad":
                    image = ImageOps.pad(image, size, method=Image.Resampling.BILINEAR)
                else:
                    image = image.resize(size, resample=Image.Resampling.BILINEAR)
                array = np.asarray(image)
        pixels = torch.from_numpy(array.transpose(2, 0, 1).copy()).float().div_(255)
        if self.config.image_norm == "imagenet":
            pixels.sub_(pixels.new_tensor([0.485, 0.456, 0.406])[:, None, None])
            std = pixels.new_tensor([0.229, 0.224, 0.225])[:, None, None]
            if self.config.norm_convention == "lerobot":
                std.add_(1e-8)
            pixels.div_(std)
        return pixels

    def encode_train_sample(self, sample, *, require_padding=False, dataset_root=None):
        cfg = self.config
        raw_state = np.asarray(sample[self.state_key])
        if raw_state.shape != (cfg.state_dim,):
            raise ValueError(f"Expected ACT sample state with shape ({cfg.state_dim},)")
        state = self._state(raw_state)
        pad_key = f"{self.action_key}_is_pad"
        if require_padding and pad_key not in sample:
            raise KeyError(f"LeRobot ACT sample is missing {pad_key}")
        mask = (
            np.asarray(sample[pad_key]) if pad_key in sample else np.zeros(cfg.action_horizon, bool)
        )
        if mask.shape != (cfg.action_horizon,) or mask.dtype != np.bool_:
            raise ValueError(f"{pad_key} must be boolean with shape ({cfg.action_horizon},)")
        actions = np.asarray(sample[self.action_key])
        if actions.shape != (cfg.action_horizon, cfg.action_dim):
            raise ValueError(f"Expected ACT action chunk [{cfg.action_horizon},{cfg.action_dim}]")
        clean = np.where(mask[:, None], 0, actions)
        transformed = apply_action_transform(clean, raw_state, self.action_transform)
        encoded = self._transform_stats(transformed, "actions")
        return {
            "state": state,
            "images": torch.stack(
                [self._image(sample[k], root=dataset_root) for k in cfg.camera_mapping.values()]
            ),
            "actions": torch.as_tensor(np.where(mask[:, None], 0, encoded), dtype=torch.float32),
            "action_is_pad": torch.from_numpy(mask.copy()),
        }

    def encode_observation(self, observation):
        images = torch.stack(
            [
                torch.stack(
                    [self._image(observation.images[k][i]) for k in self.config.camera_names]
                )
                for i in range(observation.batch_size)
            ]
        )
        return {
            "state": self._state(observation.state),
            "images": images,
            "raw_state": observation.state,
        }

    def decode_actions(self, actions, raw_state):
        if torch.is_tensor(actions):
            actions = actions.detach().to(device="cpu", dtype=torch.float32).numpy()
        expected = (len(raw_state), self.config.action_horizon, self.config.action_dim)
        if np.shape(actions) != expected:
            raise ValueError(f"Expected ACT action output {expected}, got {np.shape(actions)}")
        decoded = self._transform_stats(actions, "actions", inverse=True)
        absolute = invert_action_transform(decoded, raw_state, self.action_transform)
        return np.ascontiguousarray(absolute, dtype=np.float32)

    def build_dataloader(self):
        cfg = self.config
        data = self.root_config["data"]
        exp = self.root_config.get("exp", {})
        source = build_source(data, cfg.action_horizon)
        self.source_is_local = source.is_local
        if self.stats is None:
            spec = LeRobotNormStatsSpec(
                state_key=self.state_key,
                action_key=self.action_key,
                state_dim=cfg.state_dim,
                action_dim=cfg.action_dim,
                action_horizon=cfg.action_horizon,
                action_transform=self.action_transform,
                mask_episode_padding=True,
            )
            run = exp.get("run_dir") or Path(exp.get("output_dir", "runs")) / exp.get(
                "name", "act_bc"
            )
            cache = data.get("norm_stats_cache_dir") or Path(run) / "data"
            self._load_stats(
                resolve_or_compute_lerobot_norm_stats(source.dataset_root, spec, cache_root=cache)
            )
        workers = data.get("num_workers", 0)
        return DataLoader(
            ActTrainDataset(source, self),
            batch_size=data.get("batch_size", 1),
            shuffle=True,
            num_workers=workers,
            drop_last=data.get("drop_last", True),
            pin_memory=True,
            persistent_workers=workers > 0,
            prefetch_factor=data.get("prefetch_factor", 2) if workers else None,
            generator=torch.Generator().manual_seed(exp.get("seed", 0)),
        )
