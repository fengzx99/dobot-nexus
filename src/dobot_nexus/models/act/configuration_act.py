"""ACT model settings and reconstruction of the trained observation/action codec."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path

from dobot_nexus.core.artifacts import load_manifest, resolve_artifact
from dobot_nexus.core.config import Config, clone_config, is_template_default
from dobot_nexus.data import load_norm_stats
from dobot_nexus.data.lerobot.hub import is_commit_sha, is_local_dataset
from dobot_nexus.modules.rtc import TrainRTCConfig

from .data.codec import IMAGE_CODEC_DEFAULTS, validate_camera_mapping, validate_codec_field
from .data.statistics import check_stats_override
from .torch_core.configuration import ActCoreConfig, validate_recipe_keys
from .training.checkpoint import (
    LeRobotCheckpointMetadata,
    act_artifact_root,
    artifact_file,
    check_checkpoint_field,
    read_artifact_config,
    resolve_lerobot_checkpoint,
    same_camera_mapping,
    validate_camera_coverage,
)

_CORE_FIELDS = tuple(f.name for f in fields(ActCoreConfig))


def _map_external_visuals(metadata, mapping, stock_cameras, allow_override):
    visuals = metadata.input_visuals
    if not visuals:
        return
    cameras = mapping.get("images")
    if cameras is None or (stock_cameras and set(cameras.values()) != set(visuals)):
        cameras = {key.removeprefix("observation.images."): key for key in visuals}
        if len(cameras) != len(visuals):
            cameras = {key: key for key in visuals}
        mapping["images"] = cameras
    if (
        not isinstance(cameras, Mapping)
        or not cameras
        or not all(isinstance(key, str) and key.strip() for key in cameras.values())
    ):
        raise ValueError("data.field_mapping.images must map camera names to dataset fields")
    if not allow_override:
        validate_camera_coverage(cameras, visuals)


def _external_config(metadata, source, data, *, stock_fields, allow_override):
    if metadata.policy is None and not metadata.processors:
        return {}, {}
    payload = metadata.policy or {}
    mapping = data.setdefault("field_mapping", Config())
    _map_external_visuals(metadata, mapping, "images" in stock_fields, allow_override)
    result = metadata.model_fields(source)
    for public, vector in (("state", metadata.state), ("action", metadata.action)):
        if vector is not None and (public not in mapping or public in stock_fields):
            mapping[public] = vector[0]
    return result, {
        "execute_steps": payload.get("n_action_steps"),
        "temporal_ensemble_coeff": payload.get("temporal_ensemble_coeff"),
    }


def _same_value(key, left, right):
    if key == "images":
        return same_camera_mapping(left, right)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return list(left) == list(right)
    return left == right


def _codec_fields(data):
    mapping = data.get("field_mapping", {})
    action = data.get("transforms", {}).get("action", {})
    if not isinstance(mapping, Mapping) or not isinstance(action, Mapping):
        raise ValueError("data.field_mapping and data.transforms.action must be mappings")
    return {
        ("normalization",): data.get("normalization", "zscore"),
        ("field_mapping", "images"): mapping.get("images", {}),
        ("field_mapping", "state"): mapping.get("state", "observation.state"),
        ("field_mapping", "action"): mapping.get("action", "action"),
        ("transforms", "action", "type"): action.get("type", "absolute"),
        ("transforms", "action", "delta_mask"): action.get("delta_mask"),
    }


def _explicit_value(section, path):
    for part in path:
        if not isinstance(section, Mapping) or part not in section:
            return None
        section = section[part]
    return section


def validate_artifact_data_overrides(requested, trained):
    """Called by InferencePolicy before it replaces caller data with the saved codec."""
    for path, trained_value in _codec_fields(trained).items():
        value = _explicit_value(requested, path)
        if value is not None and not _same_value(path[-1], value, trained_value):
            raise ValueError(f"Cannot override trained data.{'.'.join(path)}")


def _copy_saved_field(data, trained, path):
    """Preserve omitted leaves and containers in the saved training fingerprint."""
    key, *rest = path
    if rest:
        if key in trained or key in data:
            child = data.setdefault(key, Config())
            _copy_saved_field(child, trained.get(key, {}), rest)
            if not child and key not in trained:
                del data[key]
    elif key in trained:
        data[key] = trained[key]
    else:
        data.pop(key, None)


def _restore_data(config, trained, *, allow_override, resuming):
    data = clone_config(config.get("data", {}))
    if resuming:
        pin = trained.get("revision")
        if pin and is_commit_sha(data.get("revision")) and data["revision"] != pin:
            raise ValueError(f"data.revision conflicts with the saved resume revision {pin}")
        _copy_saved_field(data, trained, ("revision",))
    stats_changed = False
    for path, trained_value in _codec_fields(trained).items():
        value = _explicit_value(data, path)
        untouched = is_template_default(config, "data", *path)
        if value is not None and not untouched and not _same_value(path[-1], value, trained_value):
            if not allow_override:
                raise ValueError(
                    f"data.{'.'.join(path)} conflicts with the Artifact. "
                    "Set model.allow_artifact_codec_override=true for intentional transfer"
                )
            if path[0] in {"normalization", "transforms"}:
                stats_changed = True
            continue
        if resuming:
            _copy_saved_field(data, trained, path)
        elif trained_value is not None:
            dest = data
            for part in path[:-1]:
                dest = dest.setdefault(part, Config())
            dest[path[-1]] = trained_value
    return data, stats_changed


def _finetuning_stats_path(data, bundled, *, allow_override, convention):
    requested = data.get("norm_stats_path")
    if requested:
        path = Path(requested).expanduser().resolve()
        if path.is_dir():
            path /= "norm_stats.json"
        if path != bundled:
            if allow_override:
                return path
            check_stats_override(
                load_norm_stats(path),
                load_norm_stats(bundled),
                data["field_mapping"],
                normalization=data.get("normalization", "zscore"),
                norm_convention=convention,
            )
    return bundled


def _from_artifact(config, root, *, allow_override, resuming):
    manifest = load_manifest(root)
    saved, values = read_artifact_config(root, manifest)
    if resuming:
        source = manifest["model"].get("data_source")
        if source not in (None, "hub", "local"):
            raise ValueError("ACT Artifact data_source must be local or hub")
        pin = saved.data.get("revision")
        local = (is_local_dataset(saved.data["path"], pin) if source is None else source == "local")
        if not local and not is_commit_sha(pin):
            raise ValueError("Cannot exact-resume a Hub dataset run without a pinned "
                             "data.revision commit")
        if source == "local" and not is_local_dataset(saved.data["path"], pin):
            raise FileNotFoundError(f"Missing local resume dataset: {saved.data['path']}")
    convention = values["norm_convention"]
    data, stats_changed = _restore_data(
        config, saved.data, allow_override=allow_override, resuming=resuming
    )
    resume_stats = None
    if resuming or not stats_changed:
        bundled = artifact_file(root, manifest, "norm_stats", "deployment/assets/norm_stats.json")
        if resuming:
            # The saved path identifies the recipe for BCTrainer's fingerprint.
            # The checkpoint owns the statistics that produced its optimizer state.
            _copy_saved_field(data, saved.data, ("norm_stats_path",))
            resume_stats = bundled
        else:
            data["norm_stats_path"] = str(
                _finetuning_stats_path(
                    data, bundled, allow_override=allow_override, convention=convention
                )
            )
    return values, data, resume_stats, saved.get("inference") or {}


def _inherit_session_defaults(config, defaults, horizon):
    steps = defaults.get("execute_steps")
    coeff = defaults.get("temporal_ensemble_coeff")
    if steps is None and coeff is None:
        return
    if steps is not None and (type(steps) is not int or not 1 <= steps <= horizon):
        raise ValueError("Checkpoint execute_steps must be an integer within the action horizon")
    if coeff is not None and (
        type(coeff) not in (int, float) or not math.isfinite(coeff) or steps not in (None, 1)
    ):
        raise ValueError(
            "Checkpoint temporal ensembling requires a finite coefficient and one step"
        )
    inference = config.setdefault("inference", Config())
    if inference.get("execute_steps") is None:
        ensemble = inference.get("temporal_ensemble_coeff", coeff) is not None
        inference["execute_steps"] = 1 if ensemble else steps
    # An explicit multi-step cadence selects chunk execution over the imported ensemble.
    if (
        coeff is not None
        and inference["execute_steps"] == 1
        and "temporal_ensemble_coeff" not in inference
    ):
        inference["temporal_ensemble_coeff"] = coeff


@dataclass(frozen=True)
class ActConfig(ActCoreConfig):
    image_size: tuple[int, int] = IMAGE_CODEC_DEFAULTS["image_size"]
    image_resize_mode: str = IMAGE_CODEC_DEFAULTS["image_resize_mode"]
    image_norm: str = IMAGE_CODEC_DEFAULTS["image_norm"]
    camera_mapping: dict[str, str] = field(default_factory=dict)
    norm_convention: str = "nexus"
    # External weight buffers describe the source codec even during intentional transfer.
    checkpoint_metadata: LeRobotCheckpointMetadata | None = field(
        default=None, repr=False, compare=False
    )
    resume_stats_path: Path | None = field(default=None, repr=False, compare=False)
    precision: str = "fp32"
    lr_backbone: float = 1e-5
    checkpoint: str | None = None
    artifact: str | None = None
    allow_artifact_codec_override: bool = False

    @property
    def camera_names(self):
        return tuple(self.camera_mapping)

    def core_config(self):
        return ActCoreConfig(**{key: getattr(self, key) for key in _CORE_FIELDS})

    def validate(self):
        super().validate()
        for key in (*IMAGE_CODEC_DEFAULTS, "norm_convention"):
            validate_codec_field(key, getattr(self, key))
        validate_camera_mapping(self.camera_mapping)
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("model.precision must be fp32 or bf16")
        if (
            type(self.lr_backbone) not in (int, float)
            or not math.isfinite(self.lr_backbone)
            or self.lr_backbone <= 0
        ):
            raise ValueError("model.lr_backbone must be finite and positive")
        if type(self.allow_artifact_codec_override) is not bool:
            raise ValueError("model.allow_artifact_codec_override must be boolean")

    @classmethod
    def from_config(cls, config, *, mode: str):
        if mode not in {"train", "infer"}:
            raise ValueError("ACT mode must be train or infer")
        model = config["model"]
        validate_recipe_keys(model)
        if TrainRTCConfig.from_mapping(model.get("rtc")).enabled:
            raise ValueError("ACT supports inference RTC blending only")
        allow_override = model.get("allow_artifact_codec_override", False)
        if type(allow_override) is not bool:
            raise ValueError("model.allow_artifact_codec_override must be boolean")

        source = model.get("checkpoint")
        # BCTrainer resolves "auto" to the concrete resume Artifact before building the model.
        resume = config.get("train", {}).get("resume_from") if mode == "train" else None
        if resume and resume != "auto":
            source = resume
        root = act_artifact_root(source) if source else None
        if mode == "infer" and model.get("artifact"):
            root = resolve_artifact(model["artifact"])
        values = {f.name: model[f.name] for f in fields(cls) if f.name in model}
        trained = {}
        resume_stats = None
        metadata = None
        data = config.get("data", {})
        if root is not None:
            trained, data, resume_stats, session_defaults = _from_artifact(
                config,
                root,
                allow_override=allow_override,
                resuming=bool(resume and resume != "auto"),
            )
            values.update(checkpoint=str(root), artifact=str(root))
        elif source:
            values["artifact"] = None
            data = clone_config(data)
            _, directory, metadata = resolve_lerobot_checkpoint(source)
            trained, session_defaults = _external_config(
                metadata,
                directory,
                data,
                stock_fields={
                    key for key in ("images", "state", "action")
                    if is_template_default(config, "data", "field_mapping", key)
                },
                allow_override=allow_override,
            )
        elif mode == "infer":
            raise ValueError("ACT inference requires a checkpoint or Artifact")

        values["resume_stats_path"] = resume_stats
        values["checkpoint_metadata"] = metadata
        for key, value in trained.items():
            requested = values.get(key)
            if requested is None or is_template_default(config, "model", key):
                values[key] = value
            else:
                check_checkpoint_field(key, requested, value, allow_override=allow_override)
        mapping = data.get("field_mapping", {})
        values["camera_mapping"] = mapping.get("images", {})
        if "camera_names" in model and (
            not isinstance(model["camera_names"], (list, tuple))
            or list(model["camera_names"]) != list(values["camera_mapping"])
        ):
            raise ValueError("model.camera_names must match data.field_mapping.images in order")
        if isinstance(values.get("image_size"), list):
            values["image_size"] = tuple(values["image_size"])
        runtime = config.get("runtime", {})
        values.setdefault("precision", runtime.get("precision", "fp32"))
        if mode == "train" and runtime.get("precision", values["precision"]) != values["precision"]:
            raise ValueError("ACT model.precision and runtime.precision must match during training")
        result = cls(**values)
        if root is not None or source:
            _inherit_session_defaults(config, session_defaults, result.action_horizon)
            config["data"] = data
        return result
