"""Strict loading of Nexus, LeRobot and ALOHA ACT weights."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from dobot_nexus.core.artifacts import (
    checkpoint_path_variants,
    load_manifest,
    resolve_artifact,
    resolve_checkpoint_artifact,
)
from dobot_nexus.core.config import load_config
from dobot_nexus.data import NormStats
from dobot_nexus.data.images import read_contained_bytes

from ..data.codec import IMAGE_CODEC_DEFAULTS, validate_camera_mapping, validate_codec_field
from ..torch_core.act import check_tensor, read_tensor_file
from ..torch_core.configuration import LEROBOT_CONFIG_ALIASES, ActCoreConfig, validate_recipe_keys

_ARCHITECTURE_FIELDS = {
    "nheads", "feedforward_activation", "pre_norm", "replace_final_stride_with_dilation",
    "use_vae", "backbone", "aloha_first_decoder_layer", "state_dim", "action_dim",
    "action_horizon", "hidden_dim", "dim_feedforward", "enc_layers", "dec_layers",
    "vae_enc_layers", "latent_dim",
}
_WRAPPERS = {"model", "module", "core_model", "_orig_mod", "_fsdp_wrapped_module"}
_EXTERNAL_WEIGHTS = ("model.safetensors", "pytorch_model.bin", "policy_best.ckpt")
_ALOHA_NAMES = {
    "backbones.0.0.body": "backbone",
    "input_proj": "encoder_img_feat_input_proj",
    "input_proj_robot_state": "encoder_robot_state_input_proj",
    "latent_out_proj": "encoder_latent_input_proj",
    "additional_pos_embed": "encoder_1d_feature_pos_embed",
    "cls_embed": "vae_encoder_cls_embed",
    "encoder_joint_proj": "vae_encoder_robot_state_input_proj",
    "encoder_action_proj": "vae_encoder_action_input_proj",
    "latent_proj": "vae_encoder_latent_output_proj",
    "encoder.layers": "vae_encoder.layers",
    "encoder.norm": "vae_encoder.norm",
    "transformer.encoder": "encoder",
    "transformer.decoder": "decoder",
    "query_embed": "decoder_pos_embed",
    "action_head": "action_head",
}


def strip_prefixes(key):
    parts = key.split(".")
    while parts and parts[0] in _WRAPPERS:
        parts.pop(0)
    return ".".join(p for p in parts if p not in {"_orig_mod", "_fsdp_wrapped_module"})


def strip_state_dict(state):
    if not isinstance(state, Mapping) or not state:
        raise ValueError("ACT checkpoint requires a non-empty state dict")
    result = {}
    for key, tensor in state.items():
        if not isinstance(key, str):
            raise ValueError("ACT checkpoint keys must be strings")
        name = strip_prefixes(key)
        if name in result:
            raise ValueError(f"Duplicate ACT checkpoint key after removing wrappers: {name}")
        result[name] = tensor
    return result


def artifact_file(root, manifest, key, default):
    relative = Path(manifest["files"].get(key, default))
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"ACT Artifact {key} must be a path inside the Artifact")
    if not path.is_file():
        raise FileNotFoundError(f"Missing ACT Artifact {key}: {path}")
    return path


def act_artifact_root(checkpoint):
    path = Path(checkpoint).expanduser()
    root = resolve_checkpoint_artifact(path)
    owner_root = None
    for candidate in checkpoint_path_variants(path):
        directory = candidate if candidate.is_dir() else candidate.parent
        for folder in (directory, directory.parent, directory / "deployment"):
            marker = folder / "act_config.json"
            if marker.exists() or marker.is_symlink():
                if not marker.is_file():
                    raise FileNotFoundError(f"Missing ACT deployment configuration: {marker}")
                owner = folder.parent if folder.name == "deployment" else folder
                if root is not None and folder.resolve().is_relative_to(root):
                    # The manifest may explicitly place act_config next to its weights.
                    owner = root
                required = ("manifest.yaml", "config_resolved.yaml")
                if not all((owner / name).is_file() for name in required):
                    raise FileNotFoundError(
                        f"ACT deployment at {folder} requires a Schema v2 Artifact with "
                        "manifest.yaml and config_resolved.yaml"
                    )
                owner_root = owner_root or owner.resolve()
    if owner_root is not None:
        return owner_root
    if root is None and (path.is_dir() or path.name in {"latest.txt", "latest_deployment.txt"}):
        try:
            return resolve_artifact(path)
        except FileNotFoundError:
            pass
    if root is not None:
        return root
    if path.is_dir():
        weight = _directory_weight(path)
        if weight is not None and weight.is_symlink():
            return act_artifact_root(weight)
    return None


def _directory_weight(path):
    return next((path / name for name in _EXTERNAL_WEIGHTS if (path / name).is_file()), None)


def canonical_act_fields(payload, source):
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected an ACT configuration object in {source}")
    result = {}
    for key, value in payload.items():
        name = LEROBOT_CONFIG_ALIASES.get(key, key)
        if name in result and (type(value) is not type(result[name]) or value != result[name]):
            raise ValueError(f"Contradictory declarations for model.{name} in {source}")
        result[name] = value
    return result


def check_checkpoint_field(name, actual, declared, *, allow_override):
    if name in _ARCHITECTURE_FIELDS:
        if type(declared) is not type(actual) or declared != actual:
            raise ValueError(
                f"ACT architecture mismatch: model.{name}={actual!r}, checkpoint={declared!r}"
            )
    elif not allow_override:
        if isinstance(actual, (list, tuple)) and isinstance(declared, (list, tuple)):
            actual, declared = tuple(actual), tuple(declared)
        if actual != declared:
            raise ValueError(
                f"model.{name} conflicts with the checkpoint. "
                "Set model.allow_artifact_codec_override=true for intentional transfer"
            )


def _validate_architecture(config, payload, *, allow_override, readout=False):
    for name, declared in payload.items():
        if name in _ARCHITECTURE_FIELDS:
            # The loader installs the incoming decoder readout after checking the weights.
            actual = readout if name == "aloha_first_decoder_layer" else getattr(config, name)
            check_checkpoint_field(name, actual, declared, allow_override=allow_override)
    for name in ("dropout", "kl_weight", *IMAGE_CODEC_DEFAULTS, "norm_convention"):
        if name in payload and hasattr(config, name):
            if name in ("dropout", "kl_weight"):
                replace(config, **{name: payload[name]})  # Validate its type and range.
            check_checkpoint_field(name, getattr(config, name), payload[name],
                                   allow_override=allow_override)


def same_camera_mapping(left, right):
    return (
        isinstance(left, Mapping) and isinstance(right, Mapping)
        and list(left.items()) == list(right.items())
    )


def read_artifact_config(
    root, manifest, *, image_norm=None, camera_mapping=None, allow_override=False
):
    if manifest["schema_version"] != 2:
        raise ValueError("ACT requires a Schema v2 Artifact")
    path = artifact_file(root, manifest, "act_config", "deployment/act_config.json")
    stored = json.loads(path.read_bytes())
    validate_recipe_keys(stored, path)
    saved = load_config(root / "config_resolved.yaml", expected_task="train", allow_extends=False)
    meta = manifest["model"]
    if meta.get("family", "act") != "act" or meta.get("target") != saved.model.target:
        raise ValueError("ACT Artifact model family or target disagrees with its saved config")
    images = saved.data["field_mapping"]["images"]
    validate_camera_mapping(images)
    codec = {name: saved.model.get(name, default) for name, default in IMAGE_CODEC_DEFAULTS.items()}
    codec["camera_names"] = list(images)
    codec["normalization"] = saved.data.get("normalization", "zscore")
    stored_codec = {name: stored.pop(name) for name in codec if name in stored}
    convention = stored.pop("norm_convention", "nexus")  # Older Schema v2 bundles omit this.
    values = ActCoreConfig.from_dict(stored).to_dict()
    values.pop("pretrained_backbone")  # Exported weights replace the training initializer.
    values["norm_convention"] = convention
    validate_codec_field("norm_convention", convention)
    for key, value in codec.items():
        validate_codec_field(key, value)
    expected = {**values, **codec}
    for source, record in (
        ("config_resolved.yaml", saved.model),
        ("manifest.yaml", {"normalization": "zscore", **meta}),
        (path.name, stored_codec),
    ):
        validate_recipe_keys(record, source)
        for name, declared in record.items():
            if name not in expected:
                continue
            validate_codec_field(name, declared)
            trained = expected[name]
            if isinstance(trained, tuple) and isinstance(declared, list):
                declared = tuple(declared)
            if trained != declared or (
                name in _ARCHITECTURE_FIELDS and type(trained) is not type(declared)
            ):
                raise ValueError(f"ACT Artifact {name} in {source} disagrees with saved metadata")
    if not allow_override:
        if image_norm is not None and image_norm != codec["image_norm"]:
            raise ValueError(
                "model.image_norm conflicts with the Artifact. "
                "Set model.allow_artifact_codec_override=true for intentional transfer"
            )
        if camera_mapping is not None and not same_camera_mapping(camera_mapping, images):
            raise ValueError(
                "data.field_mapping.images conflicts with the Artifact. "
                "Set model.allow_artifact_codec_override=true for intentional transfer"
            )
    values.update({name: codec[name] for name in IMAGE_CODEC_DEFAULTS})
    return saved, values


def _read_checkpoint_source(
    checkpoint, config, metadata, *, image_norm, camera_mapping, allow_override
):
    if image_norm is not None:
        validate_codec_field("image_norm", image_norm)
    path = Path(checkpoint).expanduser()
    artifact = act_artifact_root(path)
    if artifact is not None:
        manifest = load_manifest(artifact)
        _, values = read_artifact_config(
            artifact, manifest, image_norm=image_norm, camera_mapping=camera_mapping,
            allow_override=allow_override,
        )
        readout = values["aloha_first_decoder_layer"]
        _validate_architecture(config, values, readout=readout,
                               allow_override=allow_override)
        name = manifest["files"].get("weights", "deployment/pytorch/full_weights.pt")
        weights = artifact_file(artifact, manifest, "weights", name)
        payload = read_tensor_file(weights, format_path=artifact / name)
        return payload, None, read_lerobot_metadata(None), readout

    weights, root, resolved = resolve_lerobot_checkpoint(path)
    if weights is None:
        raise FileNotFoundError(
            f"No model.safetensors, pytorch_model.bin or policy_best.ckpt in {path}"
        )
    if metadata is not None and metadata != resolved:
        raise ValueError(f"LeRobot metadata changed after configuring the model: {root}")
    metadata = resolved
    _validate_architecture(config, metadata.model_fields(root), allow_override=allow_override)
    return read_tensor_file(weights), root, metadata, False


def _aloha_key(key):
    for original, canonical in _ALOHA_NAMES.items():
        if key.startswith(original + "."):
            return canonical + key[len(original) :]
    raise ValueError(f"Unexpected ALOHA checkpoint key: {key}")


def _merge_buffers(buffers, new):
    for key, tensor in new.items():
        if key in buffers and not torch.equal(buffers[key], tensor):
            raise ValueError(f"Conflicting ACT normalization buffers for {'.'.join(key)}")
        buffers[key] = tensor


def _embedded_buffers(state, inputs, action_key, *, infer_cameras):
    action_buffer = "buffer_" + action_key.replace(".", "_")
    names = {
        f"normalize_targets.{action_buffer}": "actions",
        f"unnormalize_outputs.{action_buffer}": "actions",
    }
    for feature, name in inputs.items():
        prefix = f"normalize_inputs.buffer_{feature.replace('.', '_')}"
        if prefix in names and (prefix + ".mean" in state or prefix + ".std" in state):
            raise ValueError(f"Ambiguous LeRobot normalization buffer name: {prefix}")
        names[prefix] = name
    buffers = {}
    for key in list(state):
        prefix, _, kind = key.rpartition(".")
        if infer_cameras and prefix.startswith("normalize_inputs.buffer_"):
            names.setdefault(prefix, "image:" + prefix.removeprefix("normalize_inputs.buffer_"))
        if prefix in names and kind in {"mean", "std"}:
            _merge_buffers(buffers, {(names[prefix], kind): state.pop(key)})
    return buffers


def _validate_buffers(buffers, cfg, image_norm, required):
    names = {name for name, _ in buffers} | set(required)
    for name in names:
        for kind in ("mean", "std"):
            key = f"{name}.{kind}"
            if (name, kind) not in buffers:
                raise ValueError(f"Incomplete ACT normalization buffers: missing {key}")
            tensor = buffers[name, kind]
            check_tensor(key, tensor)
            if not tensor.is_floating_point():
                raise ValueError(f"ACT normalization buffer {key} must be floating point")
            if kind == "std" and (tensor < 0).any():
                raise ValueError(f"ACT normalization buffer {key} contains negative std")
            if name in {"state", "actions"}:
                width = cfg.state_dim if name == "state" else cfg.action_dim
                if tensor.shape != (width,):
                    raise ValueError(
                        f"Invalid ACT normalization buffer {key} for dimension {width}"
                    )
            else:
                if tensor.shape not in {(3,), (3, 1, 1)}:
                    raise ValueError(f"Invalid RGB normalization buffer shape for {key}")
                expected = [0.485, 0.456, 0.406] if kind == "mean" else [0.229, 0.224, 0.225]
                if image_norm == "imagenet" and not torch.allclose(
                    tensor.flatten().float(), torch.tensor(expected), atol=1e-5, rtol=1e-4
                ):
                    raise ValueError(
                        f"Checkpoint {key} disagrees with model.image_norm={image_norm}"
                    )


def _processor_bytes(root, name, suffix):
    if not isinstance(name, str) or not name.endswith(suffix):
        raise ValueError(f"Expected a {suffix} processor file in {root}, got {name!r}")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"LeRobot processor path escapes checkpoint directory: {name}")
    try:
        path = (root / relative).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Invalid LeRobot processor path: {name}") from exc
    read_root = root
    if not path.is_relative_to(root):
        repo = root.parent.parent
        if (
            root.parent.name != "snapshots"
            or not (root / relative).is_symlink()
            or path.parent != repo / "blobs"
        ):
            raise ValueError(f"LeRobot processor path escapes checkpoint directory: {name}")
        read_root = repo
    if not path.is_file():
        raise ValueError(f"Missing LeRobot processor file: {path}")
    # Reopen the verified path without following links, including the cache's blobs directory.
    try:
        return read_contained_bytes(read_root, path.relative_to(read_root))
    except ValueError as exc:
        raise ValueError(f"Cannot read contained LeRobot processor file: {path}") from exc


# LeRobot may serialize either a registry name or the fully qualified class.
_PROCESSOR_CLASSES = {
    "batch_processor.AddBatchDimensionProcessorStep": "to_batch_processor",
    "device_processor.DeviceProcessorStep": "device_processor",
    "rename_processor.RenameObservationsProcessorStep": "rename_observations_processor",
    "normalize_processor.NormalizerProcessorStep": "normalizer_processor",
    "normalize_processor.UnnormalizerProcessorStep": "unnormalizer_processor",
}


def _supported_auxiliary_step(identifier, config):
    # Batching and device placement are handled by the ACT adapter.
    if identifier == "device_processor":
        return config.keys() <= {"device", "float_dtype"} and config.get("float_dtype") in (
            None,
            "float32",
        )
    if identifier == "to_batch_processor":
        return not config
    return identifier == "rename_observations_processor" and config in ({}, {"rename_map": {}})


def _normalization_step(root, filename, registry):
    path = root / filename
    try:
        payload = json.loads(_processor_bytes(root, filename, ".json"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid LeRobot processor JSON: {path}") from exc
    steps = payload.get("steps") if isinstance(payload, dict) else None
    if not isinstance(steps, list):
        raise ValueError(f"Expected a list of LeRobot processor steps in {path}")
    matches = []
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError(f"Invalid LeRobot processor step in {path}")
        identifier = step.get("registry_name", step.get("class"))
        config = step.get("config", {})
        if not isinstance(identifier, str) or not identifier or not isinstance(config, dict):
            raise ValueError(f"Invalid LeRobot processor step in {path}")
        if identifier.startswith("lerobot.processor."):
            identifier = _PROCESSOR_CLASSES.get(
                identifier.removeprefix("lerobot.processor."), identifier
            )
        if identifier == registry:
            if "state_file" not in step:
                raise ValueError(f"Missing state_file for {registry} in {path}")
            matches.append((config, step["state_file"]))
            continue
        if "state_file" not in step and _supported_auxiliary_step(identifier, config):
            continue
        raise ValueError(f"Unsupported LeRobot processor step or configuration: {identifier}")
    if len(matches) != 1:
        raise ValueError(f"Expected one {registry} step in {path}")
    return matches[0]


def _validate_processor_config(config, filename, *, preprocessor, image_norm):
    if config.keys() - {"eps", "norm_map", "normalize_observation_keys", "features"}:
        raise ValueError(f"Unsupported LeRobot normalization processor configuration in {filename}")
    if config.get("eps", 1e-8) != 1e-8:
        raise ValueError(f"Unsupported LeRobot normalization epsilon in {filename}")
    modes = config.get("norm_map")
    if not isinstance(modes, dict):
        raise ValueError(f"Expected a LeRobot processor norm_map in {filename}")
    expected = {"ACTION": "MEAN_STD"}
    if preprocessor or "STATE" in modes:
        expected["STATE"] = "MEAN_STD"
    if preprocessor or "VISUAL" in modes:
        expected["VISUAL"] = "MEAN_STD" if image_norm == "imagenet" else "IDENTITY"
    # Upstream applies IDENTITY when a feature type is absent from norm_map.
    if any(modes.get(key, "IDENTITY") != mode for key, mode in expected.items()):
        raise ValueError(f"LeRobot processor norm_map disagrees with the ACT codec in {filename}")


def _features(value):
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(v, dict) for v in value.values()):
        raise ValueError("LeRobot feature declarations must be a mapping")
    return value


def _vector_feature(features, role, canonical):
    keys = [key for key, feature in features.items() if feature.get("type") == role]
    if canonical in keys:
        return canonical, features[canonical]
    if len(keys) == 1:
        return keys[0], features[keys[0]]
    if keys:
        raise ValueError(f"Ambiguous LeRobot ACT {role} features: {keys}")
    if canonical in features:
        if "type" in features[canonical]:
            raise ValueError(f"LeRobot {canonical} must be a {role} feature")
        return canonical, features[canonical]
    return None


@dataclass(frozen=True)
class LeRobotCheckpointMetadata:
    policy: dict | None
    processors: tuple[tuple[str, dict, str], ...]
    state: tuple[str, dict] | None
    action: tuple[str, dict] | None
    visuals: dict
    image_norm: str | None

    def model_fields(self, source):
        if self.policy is None and not self.processors:
            return {}
        payload = self.policy or {}
        result = {k: v for k, v in payload.items() if k in _ARCHITECTURE_FIELDS
                  or k in ("kl_weight", "dropout")}
        for role, vector, section in (
            ("state", self.state, "input_features"), ("action", self.action, "output_features")
        ):
            if vector is None:
                continue
            key, feature = vector
            shape = feature.get("shape")
            if shape is None and key not in (payload.get(section) or {}):
                continue
            if (not isinstance(shape, list) or len(shape) != 1
                    or type(shape[0]) is not int or shape[0] <= 0):
                raise ValueError(f"Expected a vector feature for {key}")
            dim = f"{role}_dim"
            if dim in result and (type(result[dim]) is not int or result[dim] != shape[0]):
                raise ValueError(f"Contradictory model.{dim} and {key} feature shape in {source}")
            result[dim] = shape[0]
        if result.get("aloha_first_decoder_layer", False) is not False:
            raise ValueError("LeRobot ACT requires model.aloha_first_decoder_layer=False")
        result["aloha_first_decoder_layer"] = False
        result["norm_convention"] = "lerobot"
        if self.image_norm is not None:
            result["image_norm"] = self.image_norm
        resolution = self._image_size(source)
        if resolution is not None:
            result["image_size"] = resolution
        for name in (*IMAGE_CODEC_DEFAULTS, "norm_convention"):
            if name in payload:
                validate_codec_field(name, payload[name])
                if name in result and result[name] != payload[name]:
                    raise ValueError(f"Conflicting model.{name} declarations in {source}")
                result[name] = payload[name]
        return result

    def _image_size(self, source):
        resolution = None
        inputs = (self.policy or {}).get("input_features") or {}
        for key, feature in self.input_visuals.items():
            shape = feature.get("shape")
            if shape is None and key not in inputs:
                continue  # Processor feature declarations may omit geometry.
            if (
                not isinstance(shape, list)
                or len(shape) != 3
                or shape[0] != 3
                or any(type(n) is not int or n <= 0 for n in shape)
            ):
                raise ValueError(f"Expected a VISUAL RGB shape [3,H,W] for {key} in {source}")
            if resolution is not None and resolution != shape[1:]:
                raise ValueError("ACT checkpoint VISUAL features must share one image resolution")
            resolution = shape[1:]
        return resolution

    @property
    def input_visuals(self):
        # A processor can describe additional dataset cameras unused by the policy.
        inputs = (self.policy or {}).get("input_features") or {}
        return {k: v for k, v in inputs.items() if v.get("type") == "VISUAL"} or self.visuals


def read_lerobot_metadata(root):
    """Resolve source features and normalization directly from LeRobot checkpoint declarations."""
    if root is None:  # Nexus Artifacts have their own saved codec.
        return LeRobotCheckpointMetadata(None, (), None, None, {}, None)
    root = root.resolve()
    policy = None
    if (root / "config.json").exists() or (root / "config.json").is_symlink():
        policy = canonical_act_fields(json.loads(_processor_bytes(root, "config.json", ".json")),
                                      root / "config.json")
        if policy.get("type", "act") != "act":
            raise ValueError(f"Expected a LeRobot ACT config in {root / 'config.json'}")
    payload = policy or {}
    inputs = _features(payload.get("input_features"))
    state = _vector_feature(inputs, "STATE", "observation.state")
    action = _vector_feature(_features(payload.get("output_features")), "ACTION", "action")
    visuals = {k: v for k, v in inputs.items() if v.get("type") == "VISUAL"}
    modes = payload.get("normalization_mapping")
    if "normalization_mapping" in payload:
        if not isinstance(modes, dict):
            raise ValueError("Invalid LeRobot normalization_mapping")
        for kind in ("STATE", "ACTION"):
            if modes.get(kind, "IDENTITY") != "MEAN_STD":
                raise ValueError(f"ACT requires MEAN_STD for LeRobot {kind} normalization")
    processors = []
    pipelines = (
        ("policy_preprocessor.json", "normalizer_processor"),
        ("policy_postprocessor.json", "unnormalizer_processor"),
    )
    if any((root / name).exists() or (root / name).is_symlink() for name, _ in pipelines):
        for filename, registry in pipelines:
            config, state_file = _normalization_step(root, filename, registry)
            processors.append((filename, config, state_file))
            declared = _features(config.get("features"))
            for key, feature in declared.items():
                if feature.get("type") == "VISUAL":
                    visuals.setdefault(key, feature)
            vector = _vector_feature(declared, "STATE", "observation.state")
            if state and vector and state[0] != vector[0]:
                raise ValueError(
                    f"LeRobot ACT expects state feature {state[0]}, {filename} declares {vector[0]}"
                )
            state = state or vector
            if action is None:
                action = _vector_feature(declared, "ACTION", "action")
            if registry == "normalizer_processor" and modes is None:
                modes = config.get("norm_map")
    elif any(root.glob("policy_*processor_step_*.safetensors")):
        raise ValueError(f"Missing LeRobot processor JSON for normalization sidecars in {root}")

    image_norm = None
    if modes is not None:
        if not isinstance(modes, dict):
            raise ValueError("Invalid LeRobot normalization mapping")
        visual_mode = modes.get("VISUAL", "IDENTITY")
        if visual_mode not in ("MEAN_STD", "IDENTITY"):
            raise ValueError("ACT VISUAL normalization must be MEAN_STD or IDENTITY")
        image_norm = "imagenet" if visual_mode == "MEAN_STD" else "none"
    elif policy is not None:
        image_norm = "imagenet"  # LeRobot ACT's default normalization mapping.
    return LeRobotCheckpointMetadata(policy, tuple(processors), state, action, visuals, image_norm)


def _source_declarations(root, metadata):
    """Compare overlapping sidecars, retaining JSON types and feature order."""
    declarations = {}
    if metadata.policy is not None:
        policy = metadata.policy
        declarations["config.json"] = (
            json.dumps(policy, sort_keys=True), tuple(policy.get("input_features") or ()),
        )
    for filename, config, state_file in metadata.processors:
        declarations[filename] = (
            json.dumps(config, sort_keys=True), tuple(config.get("features") or ()),
            _processor_bytes(root, state_file, ".safetensors"),
        )
    return declarations


def resolve_lerobot_checkpoint(checkpoint):
    """Find weights and their source codec, including metadata beside a weight alias."""
    path = Path(checkpoint).expanduser()
    weights = _directory_weight(path) if path.is_dir() else path
    if weights is None:  # Configuration can be inspected before weights are available.
        root = path.resolve()
        return None, root, read_lerobot_metadata(root)

    variants = checkpoint_path_variants(weights)
    owners = {}
    for root in dict.fromkeys(p.parent.resolve() for p in variants):
        record = read_lerobot_metadata(root)
        if record.policy is not None or record.processors:
            owners[root] = record
    if not owners:
        return weights, variants[-1].parent, read_lerobot_metadata(None)

    owner = next(iter(owners))
    if len(owners) > 1:
        # An alias may repeat a subset of the complete codec. All declarations
        # must agree with a single owner, including the referenced tensor files.
        declarations = {root: _source_declarations(root, data) for root, data in owners.items()}
        owner = max(declarations, key=lambda root: len(declarations[root]))
        for root, files in declarations.items():
            if root != owner:
                for name, value in files.items():
                    if value != declarations[owner].get(name):
                        raise ValueError(
                            f"Conflicting LeRobot {name} metadata at {root} and {owner}"
                        )
    return weights, owner, owners[owner]


def _validate_processor_observations(config, state_key, visual_keys, image_norm):
    if image_norm == "imagenet" and not visual_keys:
        raise ValueError("LeRobot processor VISUAL=MEAN_STD requires a declared VISUAL camera")
    declared = config.get("features")
    active = {state_key} | (visual_keys if image_norm == "imagenet" else set())
    if declared is not None:
        for key in active | (visual_keys & declared.keys()):
            feature = declared.get(key)
            expected_type = "STATE" if key == state_key else "VISUAL"
            if not isinstance(feature, dict) or feature.get("type") != expected_type:
                raise ValueError(f"Invalid LeRobot processor feature for {key}")
    selected = config.get("normalize_observation_keys")
    if selected is not None and (
        not isinstance(selected, list)
        or not all(isinstance(key, str) for key in selected)
        or not active.issubset(selected)
    ):
        raise ValueError("LeRobot normalize_observation_keys excludes a required ACT observation")


def validate_camera_coverage(mapping, visuals):
    if (
        not isinstance(mapping, Mapping) or len(mapping) != len(visuals)
        or not all(isinstance(key, str) for key in mapping.values())
        or set(mapping.values()) != set(visuals)
    ):
        raise ValueError(
            "data.field_mapping.images must map every declared VISUAL feature exactly once. "
            "Set model.allow_artifact_codec_override=true for intentional transfer"
        )


def _processor_buffers(root, metadata, features, cfg, image_norm):
    if not metadata.processors:
        return {}
    try:
        from safetensors import SafetensorError
        from safetensors.torch import load
    except ImportError as exc:
        raise ImportError("Install safetensors to read LeRobot ACT processor state") from exc

    state_key = metadata.state[0] if metadata.state else "observation.state"
    buffers = {}
    for filename, config, state_file in metadata.processors:
        preprocessor = filename == "policy_preprocessor.json"
        _validate_processor_config(
            config, filename, preprocessor=preprocessor, image_norm=image_norm
        )
        try:
            tensors = load(_processor_bytes(root, state_file, ".safetensors"))
        except (OSError, SafetensorError) as exc:
            raise ValueError(f"Invalid LeRobot processor safetensors: {state_file}") from exc
        required_names = {"actions"}
        if preprocessor:
            _validate_processor_observations(
                config, state_key, metadata.input_visuals.keys(), image_norm
            )
            required_names.add("state")
            if image_norm == "imagenet":
                required_names.update(v for v in features.values() if v.startswith("image:"))
        elif state_key in (config.get("features") or {}):
            required_names.add("state")
        local = {}
        for feature, name in features.items():
            for kind in ("mean", "std"):
                key = f"{feature}.{kind}"
                if key in tensors:
                    local[name, kind] = tensors[key]
                elif name in required_names:
                    raise ValueError(
                        f"Incomplete ACT normalization buffers: missing {name}.{kind} "
                        f"(source {key} in {filename})"
                    )
        _validate_buffers(local, cfg, image_norm, required_names)
        # Each visual codec is checked against image_norm above. Only the vector
        # statistics participate in the policy's state/action normalization.
        _merge_buffers(buffers, {k: v for k, v in local.items() if k[0] in {"state", "actions"}})
    return buffers


def _checkpoint_stats(
    state, root, cfg, metadata, image_norm, camera_mapping, *, lerobot, allow_override
):
    cameras = {key: f"image:{key}" for key in metadata.input_visuals}
    if cameras and camera_mapping is not None and not allow_override:
        validate_camera_coverage(camera_mapping, cameras)
    state_key = metadata.state[0] if metadata.state else "observation.state"
    action_key = metadata.action[0] if metadata.action else "action"
    inputs = {**cameras, state_key: "state"}
    undeclared_inputs = not (metadata.processors or (metadata.policy or {}).get("input_features"))
    buffers = _embedded_buffers(state, inputs, action_key, infer_cameras=undeclared_inputs)
    # 0.3 writes visual buffers only for an active normalizer. In 0.4 the processor
    # norm_map determines whether its measured RGB statistics are used.
    source_norm = metadata.image_norm
    embedded_images = {name for name, _ in buffers if name.startswith("image:")}
    if lerobot and embedded_images:
        if source_norm == "none":
            raise ValueError(
                "LeRobot VISUAL=IDENTITY contradicts active embedded visual normalization buffers"
            )
        source_norm = "imagenet"
    if source_norm and image_norm not in (None, source_norm) and not allow_override:
        raise ValueError(
            f"LeRobot checkpoint requires model.image_norm={source_norm}. "
            "Set model.allow_artifact_codec_override=true for intentional transfer"
        )
    source_norm = source_norm or image_norm or "imagenet"
    # LeRobot's processor applies the action transform to the literal transition key "action".
    processor = _processor_buffers(
        root, metadata, {**inputs, "action": "actions"}, cfg, source_norm
    )
    _merge_buffers(buffers, processor)
    # With sidecars, every normalized camera must be present in the preprocessor itself.
    # Older checkpoints carry the entire observation codec in embedded buffers.
    required = set()
    if lerobot and not processor and source_norm == "imagenet":
        required.update(cameras.values())
        if undeclared_inputs and camera_mapping is not None and not allow_override:
            # Raw 0.3 weights store dotted feature names with underscores in buffer names.
            mapped = {"image:" + key.replace(".", "_") for key in camera_mapping.values()}
            if embedded_images - mapped or len(mapped) != len(camera_mapping):
                raise ValueError(
                    "data.field_mapping.images must map every embedded camera exactly once. "
                    "Set model.allow_artifact_codec_override=true for intentional transfer"
                )
            required.update(mapped)
    if buffers:
        required.update(("state", "actions"))
    _validate_buffers(buffers, cfg, source_norm, required)
    if not buffers:
        return None
    return {
        name: NormStats(*(buffers[name, k].detach().double().numpy() for k in ("mean", "std")))
        for name in ("state", "actions")
    }


def load_act_checkpoint(
    core_model,
    checkpoint,
    *,
    image_norm=None,
    field_mapping=None,
    camera_mapping=None,
    allow_artifact_codec_override=False,
):
    """Validate all weights and codec buffers before loading. Return the normalization stats."""
    mapping = dict(field_mapping or {})
    if camera_mapping is not None:
        if (
            allow_artifact_codec_override is not True and mapping.get("images") is not None
            and not same_camera_mapping(camera_mapping, mapping["images"])
            and act_artifact_root(checkpoint) is not None
        ):
            raise ValueError(
                "camera_mapping disagrees with field_mapping.images. "
                "Set model.allow_artifact_codec_override=true for intentional transfer"
            )
        mapping["images"] = camera_mapping
    stats, _ = restore_act_checkpoint(
        core_model,
        checkpoint,
        image_norm=image_norm,
        field_mapping=mapping,
        allow_artifact_codec_override=allow_artifact_codec_override,
    )
    return stats


def restore_act_checkpoint(
    core_model,
    checkpoint,
    *,
    image_norm,
    field_mapping,
    allow_artifact_codec_override=False,
    metadata=None,
):
    """Restore the operator and identify the codec independently of the statistics source."""
    if image_norm is None:
        image_norm = getattr(core_model.config, "image_norm", None)
    if "images" not in field_mapping and hasattr(core_model.config, "camera_mapping"):
        field_mapping = {**field_mapping, "images": core_model.config.camera_mapping}
    payload, root, metadata, artifact_readout = _read_checkpoint_source(
        checkpoint, core_model.config, metadata, image_norm=image_norm,
        camera_mapping=field_mapping.get("images"),
        allow_override=allow_artifact_codec_override is True,
    )
    if isinstance(payload, Mapping) and isinstance(payload.get("model"), Mapping):
        payload = payload["model"]
    state = strip_state_dict(payload)
    is_aloha = any(name.startswith(("backbones.", "transformer.")) for name in state)
    checkpoint_format = "nexus" if root is None else ("aloha" if is_aloha else "lerobot")
    if (
        checkpoint_format == "aloha"
        and image_norm not in (None, "imagenet")
        and allow_artifact_codec_override is not True
    ):
        raise ValueError(
            "ALOHA checkpoints require model.image_norm=imagenet. "
            "Set model.allow_artifact_codec_override=true for intentional transfer"
        )
    stats = _checkpoint_stats(
        state,
        root,
        core_model.config,
        metadata,
        image_norm,
        field_mapping.get("images"),
        lerobot=checkpoint_format == "lerobot",
        allow_override=allow_artifact_codec_override is True,
    )
    expected = core_model.state_dict()
    translated = {}
    for key, tensor in state.items():
        if is_aloha and key in {"is_pad_head.weight", "is_pad_head.bias"}:
            check_tensor(key, tensor)
            continue
        if key == "vae_encoder_pos_enc" or (is_aloha and key == "pos_table"):
            expected_pos = getattr(core_model, "vae_encoder_pos_enc", None)
            if expected_pos is None:
                raise ValueError(f"Unexpected {key} for ACT without a VAE")
            check_tensor(key, tensor, expected_pos)
            if not torch.allclose(
                tensor.detach().cpu().float(), expected_pos.detach().cpu().float(),
                atol=1e-5, rtol=1e-4,
            ):
                raise ValueError(f"ACT {key} disagrees with the trained sinusoidal positions")
            continue
        name = _aloha_key(key) if is_aloha else key
        if name not in expected:
            raise ValueError(f"Unexpected ACT checkpoint key: {key}")
        if name in translated:
            raise ValueError(f"Duplicate ACT checkpoint key: {name}")
        check_tensor(name, tensor, expected[name])
        translated[name] = tensor
    missing = expected.keys() - translated.keys()
    if missing:
        raise ValueError(f"Missing ACT checkpoint keys: {sorted(missing)[:10]}")
    core_model.load_state_dict(translated, strict=True)
    readout = artifact_readout if checkpoint_format == "nexus" else is_aloha
    core_model.config = replace(core_model.config, aloha_first_decoder_layer=readout)
    core_model.decoder.set_readout(readout)
    return stats, checkpoint_format


def export_act_deployment(core_config, artifact_dir, *, norm_convention="nexus"):
    path = Path(artifact_dir) / "deployment/act_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**core_config.to_dict(), "norm_convention": norm_convention}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"act_config": "deployment/act_config.json"}
