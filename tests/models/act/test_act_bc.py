"""CPU contracts for ACT behavior cloning, deployment and checkpoint import."""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

from dobot_nexus.core.artifacts import ArtifactManager, load_manifest, resume_fingerprint
from dobot_nexus.core.config import clone_config, load_config, save_config
from dobot_nexus.core.contracts import RTCGuidanceOptions, SamplingOptions
from dobot_nexus.data import NormStats, load_norm_stats, save_norm_stats
from dobot_nexus.inference.policy import InferencePolicy, load_policy
from dobot_nexus.inference.session import PolicySession
from dobot_nexus.models.act import ActConfig, ActDataAdapter, ActModel, train_template_path
from dobot_nexus.models.act.data.source import build_source
from dobot_nexus.models.act.data.statistics import check_stats_override
from dobot_nexus.models.act.torch_core import attention
from dobot_nexus.models.act.torch_core.act import ActCore, _imagenet_state
from dobot_nexus.models.act.torch_core.configuration import ActCoreConfig
from dobot_nexus.models.act.training.checkpoint import load_act_checkpoint
from dobot_nexus.training.bc_trainer import BCTrainer
from dobot_nexus.training.runtime import LocalRuntime
from examples.real_robot.shared.resolve_model import resolve_model_path

ROOT = Path(__file__).resolve().parents[3]
TINY = ActCoreConfig(
    pretrained_backbone=None,
    state_dim=7,
    action_dim=7,
    action_horizon=3,
    latent_dim=4,
    hidden_dim=16,
    dim_feedforward=24,
    enc_layers=1,
    dec_layers=2,
    vae_enc_layers=1,
    nheads=4,
    dropout=0.0,
)


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    unittest.addModuleCleanup(torch.set_rng_state, torch.get_rng_state())
    torch.set_num_threads(1)
    torch.manual_seed(23)
    network = patch("socket.socket.connect", side_effect=AssertionError("Unexpected network I/O"))
    network.start()
    unittest.addModuleCleanup(network.stop)


def tiny_config():
    cfg = load_config("act", expected_task="train")
    cfg.model.update(TINY.to_dict(), image_size=[32, 32])
    cfg.runtime.device = "cpu"
    cfg.data.field_mapping.images = {"front": "rgb"}
    return cfg


class ActCoreTest(unittest.TestCase):
    def test_cuda_sdpa_fallback_is_cached_per_head_dim(self):
        planner_error = RuntimeError(
            "cuDNN Frontend error: [cudnn_frontend] Error: No valid execution plans built."
        )
        cpu_zeros = torch.zeros
        with (
            patch.object(attention, "_CONFIGURED_HEAD_DIMS", set()),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            patch.object(torch.backends.cuda, "cudnn_sdp_enabled", return_value=True),
            patch.object(torch.backends.cuda, "enable_cudnn_sdp") as enable,
            patch.object(torch, "zeros", side_effect=lambda shape, device, dtype: cpu_zeros(
                shape, dtype=dtype
            )),
            patch.object(attention.F, "scaled_dot_product_attention",
                         side_effect=[None, planner_error, RuntimeError("unrelated")]) as sdpa,
        ):
            attention.configure_cuda_sdpa_for_act(32)
            attention.configure_cuda_sdpa_for_act(32)
            enable.assert_called_once_with(False)
            self.assertEqual(sdpa.call_count, 2)
            self.assertEqual(sdpa.call_args.kwargs["attn_mask"].shape, (1, 1, 4, 4))
            with self.assertRaisesRegex(RuntimeError, "unrelated"):
                attention.configure_cuda_sdpa_for_act(64)
            self.assertEqual(sdpa.call_args.args[0].shape, (1, 1, 4, 64))
            self.assertEqual(attention._CONFIGURED_HEAD_DIMS, {32})

    def test_backbones_transformers_and_trainable_gradients(self):
        for backbone, cams, state_dim, action_dim, vae, pre_norm, activation in (
            ("resnet18", 1, 7, 18, True, False, "relu"),
            ("resnet34", 2, 18, 24, False, True, "glu"),
            ("resnet50", 3, 24, 7, True, True, "gelu"),
        ):
            with self.subTest(backbone=backbone):
                cfg = replace(
                    TINY,
                    backbone=backbone,
                    state_dim=state_dim,
                    action_dim=action_dim,
                    use_vae=vae,
                    pre_norm=pre_norm,
                    feedforward_activation=activation,
                    replace_final_stride_with_dilation=True,
                )
                model = ActCore(cfg)
                model.set_gradient_checkpointing(True)
                state = torch.randn(2, state_dim)
                images = torch.randn(2, cams, 3, 32, 32)
                actions = torch.randn(2, cfg.action_horizon, action_dim)
                pad = torch.tensor([[False, False, True], [False, True, True]])
                loss, metrics = model.forward_train(state, images, actions, pad)
                self.assertEqual(loss.shape, ())
                self.assertTrue(loss.isfinite())
                torch.testing.assert_close(
                    loss, metrics["l1_loss"] + cfg.kl_weight * metrics["kl_loss"]
                )
                if not vae:
                    self.assertEqual(metrics["kl_loss"].item(), 0)
                    with torch.no_grad():
                        prediction = model.forward_infer(state, images)
                        expected_l1 = (prediction - actions).abs().masked_fill(pad[:, :, None], 0)
                        torch.testing.assert_close(metrics["l1_loss"], expected_l1.mean())
                loss.backward()
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(param.grad.isfinite().all(), name)
                with torch.no_grad():
                    model.eval()
                    self.assertEqual(model.backbone(images[:, 0])["feature_map"].shape[-2:], (2, 2))
                    self.assertEqual(model.forward_infer(state, images).shape, actions.shape)

    def test_imagenet_download_and_cache_hits_require_verified_weights_only_loads(self):
        from torchvision import models

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            original = models.resnet18(weights=None)
            fixture = directory / "fixture.pth"
            torch.save(original.state_dict(), fixture)
            digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
            filename = f"resnet18-{digest[:8]}.pth"
            url = f"https://download.pytorch.org/models/{filename}"
            weights = SimpleNamespace(DEFAULT=SimpleNamespace(url=url))
            cfg = replace(TINY, pretrained_backbone="imagenet")
            with (
                patch.dict(
                    "dobot_nexus.models.act.torch_core.act._IMAGENET_SHA256",
                    {
                        filename: digest,
                    },
                ),
                patch.object(models, "get_model_weights", return_value=weights),
                patch.object(torch.hub, "get_dir", return_value=tmp),
                patch.object(
                    torch.hub,
                    "download_url_to_file",
                    side_effect=lambda u, dst, hash_prefix: shutil.copyfile(fixture, dst),
                ) as download,
                patch.object(models, "resnet18", wraps=models.resnet18) as constructor,
                patch.object(torch, "load", wraps=torch.load) as load,
            ):
                for _ in range(2):
                    core = ActCore(cfg)
                    self.assertIsNone(constructor.call_args.kwargs["weights"])
                    self.assertEqual(
                        load.call_args.kwargs, {"weights_only": True, "map_location": "cpu"}
                    )
                    torch.testing.assert_close(core.backbone.conv1.weight, original.conv1.weight)
                cache = directory / "checkpoints" / url.rsplit("/", 1)[-1]
                download.assert_called_once_with(url, str(cache), hash_prefix=digest)
                with cache.open("ab") as stream:
                    stream.write(b"corrupt")
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    ActCore(cfg)
                self.assertEqual(load.call_count, 2)

    def test_unpinned_torchvision_filename_is_rejected_before_cache_access(self):
        url = "https://download.pytorch.org/models/resnet18-deadbeef.pth"
        with patch.object(torch.hub, "get_dir") as cache:
            with self.assertRaisesRegex(ValueError, r"Unpinned.*model\.pretrained_backbone="):
                _imagenet_state(url)
            cache.assert_not_called()

    def test_bfloat16_parameters_with_float32_buffers_without_autocast(self):
        for vae in (True, False):
            with self.subTest(use_vae=vae), torch.autocast("cpu", enabled=False):
                core = ActCore(replace(TINY, use_vae=vae)).bfloat16()
                for name, buffer in core.named_buffers():
                    owner, _, key = name.rpartition(".")
                    setattr(core.get_submodule(owner), key, buffer.float())
                state = torch.rand(1, 7, dtype=torch.bfloat16)
                images = torch.rand(1, 1, 3, 32, 32, dtype=torch.bfloat16)
                actions = torch.rand(1, 3, 7, dtype=torch.bfloat16)
                pad = torch.zeros(1, 3, dtype=torch.bool)
                loss, _ = core.forward_train(state, images, actions, pad)
                loss.backward()
                self.assertTrue(loss.isfinite())
                self.assertTrue(core.action_head.weight.grad.isfinite().all())
                prediction = core.forward_infer(state, images)
                self.assertEqual(prediction.dtype, torch.bfloat16)
                self.assertTrue(prediction.isfinite().all())

    def test_official_resnets_reject_a_matching_prefix_with_a_different_full_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stem in ("resnet18-f37072fd", "resnet34-b627a593", "resnet50-11ad3fa6"):
                url = f"https://download.pytorch.org/models/{stem}.pth"
                prefix = stem.split("-")[1]
                with (
                    self.subTest(stem=stem),
                    patch.object(torch.hub, "get_dir", return_value=tmp),
                    patch.object(
                        torch.hub,
                        "download_url_to_file",
                        side_effect=lambda u, dst, hash_prefix: Path(dst).write_bytes(b"x"),
                    ) as download,
                    patch.object(hashlib, "sha256") as digest,
                    patch.object(torch, "load") as load,
                ):
                    digest.return_value.hexdigest.return_value = prefix + "0" * 56
                    with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                        _imagenet_state(url)
                    self.assertRegex(
                        download.call_args.kwargs["hash_prefix"], rf"^{prefix}[a-f0-9]{{56}}$"
                    )
                    load.assert_not_called()

    def test_padded_targets_do_not_change_loss_or_any_gradient(self):
        state = torch.randn(2, TINY.state_dim)
        images = torch.randn(2, 1, 3, 32, 32)
        actions = torch.randn(2, TINY.action_horizon, TINY.action_dim)
        pad = torch.tensor([[False, True, True], [True, True, True]])
        corrupt = actions.clone()
        corrupt[0, pad[0]] = float("nan")
        corrupt[1, pad[1]] = 1e30
        for vae in (True, False):
            with self.subTest(use_vae=vae):
                core = ActCore(replace(TINY, use_vae=vae))
                torch.manual_seed(71)
                loss, metrics = core.forward_train(state, images, actions, pad)
                loss.backward()
                # Keep references to the first gradients while allocating the second set.
                gradients = {name: p.grad for name, p in core.named_parameters()}
                core.zero_grad(set_to_none=True)
                torch.manual_seed(71)
                other_loss, other_metrics = core.forward_train(state, images, corrupt, pad)
                other_loss.backward()
                torch.testing.assert_close(other_loss, loss, atol=0, rtol=0)
                for key in ("l1_loss", "kl_loss"):
                    torch.testing.assert_close(other_metrics[key], metrics[key], atol=0, rtol=0)
                for name, param in core.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    torch.testing.assert_close(
                        param.grad, gradients[name], atol=0, rtol=0, msg=name
                    )

    def test_optimizer_groups_partition_trainable_parameters_by_learning_rate(self):
        cfg = tiny_config()
        cfg.model.lr_backbone, cfg.optim.lr = 2e-5, 5e-4
        model = ActModel.from_config(cfg, mode="train")
        model.core_model.backbone.conv1.requires_grad_(False)
        model.core_model.action_head.bias.requires_grad_(False)
        expected = {cfg.model.lr_backbone: set(), cfg.optim.lr: set()}
        for name, param in model.named_parameters():
            if param.requires_grad:
                lr = (
                    cfg.model.lr_backbone
                    if name.startswith("core_model.backbone.")
                    else cfg.optim.lr
                )
                expected[lr].add(id(param))
        groups = model.get_param_groups(cfg.optim)
        self.assertEqual(len(groups), 2)
        self.assertEqual({group["lr"] for group in groups}, set(expected))
        for group in groups:
            self.assertCountEqual([id(p) for p in group["params"]], expected[group["lr"]])


class ActCodecTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cfg = tiny_config()
        self.cfg.model.update(state_dim=2, action_dim=2)
        rgb = np.full((8, 16, 3), [51, 102, 204], dtype=np.uint8)
        self.state = np.array([10, 3], np.float32)
        self.actions = np.array([[13, 2], [11, 4], [12, 6]], np.float32)
        self.frame = {"observation.state": self.state, "action": self.actions, "rgb": rgb}
        self.observation = {"state": self.state, "images": {"front": rgb}, "prompt": "move"}
        self.stats = NormStats(
            np.array([1, 2]), np.array([2, 4]), np.array([0, 1]), np.array([8, 6])
        )
        self.cfg.data.norm_stats_path = str(
            save_norm_stats(
                Path(temp.name) / "stats.json", {"state": self.stats, "actions": self.stats}
            )
        )

    def adapter(self):
        return ActDataAdapter(ActConfig.from_config(self.cfg, mode="train"), self.cfg)

    def test_image_modes_match_expected_rgb_pixels_during_training_and_inference(self):
        for resize in ("resize", "resize_with_pad"):
            for image_norm in ("imagenet", "none"):
                with self.subTest(resize=resize, image_norm=image_norm):
                    self.cfg.model.update(image_resize_mode=resize, image_norm=image_norm)
                    adapter = self.adapter()
                    batch = adapter.encode_train_batch(self.frame)
                    obs = adapter.encode_observation(self.observation)
                    for key in ("images", "state"):
                        torch.testing.assert_close(batch[key], obs[key], atol=0, rtol=0)
                    pixels = np.zeros((3, 32, 32), dtype=np.float32)
                    rows = slice(8, 24) if resize == "resize_with_pad" else slice(None)
                    pixels[:, rows, :] = self.frame["rgb"][0, 0, :, None, None] / 255.0
                    if image_norm == "imagenet":
                        pixels -= np.array([0.485, 0.456, 0.406])[:, None, None]
                        pixels /= np.array([0.229, 0.224, 0.225])[:, None, None]
                    np.testing.assert_allclose(obs["images"][0, 0], pixels, atol=1e-6)

    def test_encoded_image_cells_use_the_same_pixels_and_require_a_root_for_paths(self):
        pipeline = self.adapter().pipeline
        expected = pipeline.encode_train_sample(self.frame)["images"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.fromarray(self.frame["rgb"]).save(root / "frame.png")
            for payload in ((root / "frame.png").read_bytes(), None):
                frame = {**self.frame, "rgb": {"bytes": payload, "path": "frame.png"}}
                actual = pipeline.encode_train_sample(frame, dataset_root=root)["images"]
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "dataset root"):
                pipeline.encode_train_sample(frame)
            frame["rgb"]["path"] = "../outside.png"
            with self.assertRaisesRegex(ValueError, "dataset root"):
                pipeline.encode_train_sample(frame, dataset_root=root)

    def test_quantile_override_uses_channel_width_for_both_endpoints(self):
        low = np.array([1000.0, 0.0])
        stats = NormStats(np.zeros(2), np.ones(2), low, np.array([1000.0, 100.0]))
        trained = {"actions": stats, "state": stats}
        for q01, q99 in ((999.9995, 1000.0), (1000.0, 1000.0005), (1000.0005, 1000.0005)):
            with self.subTest(q01=q01, q99=q99):
                requested = replace(stats, q01=np.array([q01, 0.0]), q99=np.array([q99, 100.0]))
                with self.assertRaisesRegex(ValueError, "allow_artifact_codec_override=true"):
                    check_stats_override(
                        {**trained, "state": requested}, trained, {},
                        normalization="quantile", norm_convention="nexus",
                    )
        # The same absolute shift is negligible on the channel with a wide range.
        requested = replace(stats, q01=stats.q01 + [0, 0.0005], q99=stats.q99 + [0, 0.0005])
        check_stats_override(
            {**trained, "state": requested}, trained, {},
            normalization="quantile", norm_convention="nexus",
        )

    def test_action_codecs_encode_expected_values_and_round_trip(self):
        for normalization in ("quantile", "zscore"):
            for transform in ("delta", "absolute"):
                with self.subTest(normalization=normalization, transform=transform):
                    self.cfg.data.normalization = normalization
                    self.cfg.data.transforms.action.update(type=transform, delta_mask=[True, False])
                    adapter = self.adapter()
                    batch = adapter.encode_train_batch(self.frame)
                    obs = adapter.encode_observation(self.observation)
                    target = self.actions.copy()
                    if transform == "delta":
                        target[:, 0] -= self.state[0]
                    stats = self.stats
                    if normalization == "quantile":
                        target = 2 * (target - stats.q01) / (stats.q99 - stats.q01 + 1e-6) - 1
                    else:
                        target = (target - stats.mean) / (stats.std + 1e-6)
                    np.testing.assert_allclose(batch["actions"][0], target, atol=1e-6)
                    decoded = adapter.decode_actions(batch["actions"], aux=obs).actions
                    np.testing.assert_allclose(decoded[0], self.actions, atol=1e-6)


def aloha_state_dict(core):
    # Original ACTPolicy/DETRVAE names, including the nested Joiner -> BackboneBase.
    names = {
        "backbone": "backbones.0.0.body",
        "encoder_img_feat_input_proj": "input_proj",
        "encoder_robot_state_input_proj": "input_proj_robot_state",
        "encoder_latent_input_proj": "latent_out_proj",
        "encoder_1d_feature_pos_embed": "additional_pos_embed",
        "vae_encoder_cls_embed": "cls_embed",
        "vae_encoder_robot_state_input_proj": "encoder_joint_proj",
        "vae_encoder_action_input_proj": "encoder_action_proj",
        "vae_encoder_latent_output_proj": "latent_proj",
        "vae_encoder": "encoder",
        "encoder": "transformer.encoder",
        "decoder": "transformer.decoder",
        "decoder_pos_embed": "query_embed",
        "action_head": "action_head",
    }
    result = {}
    for key, tensor in core.state_dict().items():
        module, suffix = key.split(".", 1)
        result[f"model.{names[module]}.{suffix}"] = tensor
    result["model.is_pad_head.weight"] = torch.randn(1, core.config.hidden_dim)
    result["model.is_pad_head.bias"] = torch.randn(1)
    result["model.pos_table"] = core.vae_encoder_pos_enc
    return result


@torch.no_grad()
def reference_actions(core, state, images, *, aloha):
    """Evaluate post-norm DETR-CVAE using the external layouts and inference readouts."""
    # ALOHA joins camera maps along the width. LeRobot appends each camera’s token sequence.
    maps = [
        core.encoder_img_feat_input_proj(core.backbone(camera)["feature_map"])
        for camera in images.unbind(1)
    ]
    batch, width, height, columns = maps[0].shape
    vision = torch.cat(maps, dim=3 if aloha else 2).flatten(2).transpose(1, 2)
    scales = 10000 ** (torch.arange(0, width // 2, 2) / (width // 2))

    def axis_positions(length):
        angles = torch.arange(1, length + 1)[:, None] * (2 * math.pi / (length + 1e-6)) / scales
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)

    y = axis_positions(height)[:, None].expand(-1, columns, -1)
    x = axis_positions(columns)[None].expand(height, -1, -1)
    tiles = (1, len(maps), 1) if aloha else (len(maps), 1, 1)
    spatial = torch.cat((y, x), dim=-1).repeat(tiles).reshape(-1, width)
    position = torch.cat((core.encoder_1d_feature_pos_embed.weight, spatial))[None]
    latent = torch.zeros(batch, core.config.latent_dim)
    prefix = torch.stack(
        (core.encoder_latent_input_proj(latent), core.encoder_robot_state_input_proj(state)), dim=1
    )
    memory = torch.cat((prefix, vision), dim=1)
    for layer in core.encoder.layers:
        query = memory + position
        memory = layer.norm1(memory + layer.self_attn(query, query, memory)[0])
        memory = layer.norm2(memory + layer.linear2(torch.relu(layer.linear1(memory))))

    query = core.decoder_pos_embed.weight.expand(batch, -1, -1)
    target = torch.zeros_like(query)
    layers = core.decoder.layers[:1] if aloha else core.decoder.layers
    for layer in layers:
        q = target + query
        target = layer.norm1(target + layer.self_attn(q, q, target)[0])
        attended = layer.multihead_attn(target + query, memory + position, memory)[0]
        target = layer.norm2(target + attended)
        target = layer.norm3(target + layer.linear2(torch.relu(layer.linear1(target))))
    return core.action_head(core.decoder.norm(target))


def embedded_visual_weights(core, *cameras):
    weights = core.state_dict()
    for prefix, width in (
        ("normalize_inputs.buffer_observation_state", core.config.state_dim),
        ("normalize_targets.buffer_action", core.config.action_dim),
        ("unnormalize_outputs.buffer_action", core.config.action_dim),
    ):
        weights[prefix + ".mean"] = torch.zeros(width)
        weights[prefix + ".std"] = torch.ones(width)
    for camera in cameras:
        prefix = "normalize_inputs.buffer_" + camera.replace(".", "_")
        weights[prefix + ".mean"] = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        weights[prefix + ".std"] = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    return weights


class ActCheckpointTest(unittest.TestCase):
    def test_standalone_recipes_require_canonical_act_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "standalone.yaml"
            for alias, canonical in (("chunk_size", "action_horizon"), ("n_heads", "nheads")):
                for both in (False, True):
                    cfg = tiny_config()
                    cfg.model[alias] = cfg.model[canonical]
                    if not both:
                        del cfg.model[canonical]
                    save_config(cfg, saved)
                    with self.subTest(alias=alias, both=both):
                        message = f"model.{alias}.*{canonical}"
                        with self.assertRaisesRegex(ValueError, message):
                            load_config(saved)
                        with self.assertRaisesRegex(ValueError, message):
                            ActConfig.from_config(cfg, mode="train")

    def test_dangling_deployment_marker_prevents_external_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "deployment").mkdir()
            (root / "deployment/act_config.json").symlink_to("missing.json")
            weights = root / "model.safetensors"
            core = ActCore(TINY)
            save_file(core.state_dict(), str(weights))
            with self.assertRaisesRegex(FileNotFoundError, "act_config.json"):
                load_act_checkpoint(core, weights)
            cfg = tiny_config()
            cfg.model.checkpoint = str(root)
            with self.assertRaisesRegex(FileNotFoundError, "act_config.json"):
                ActConfig.from_config(cfg, mode="train")

    def test_weight_format_follows_extensionless_alias_and_blob_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / "act-step-42.safetensors"
            reference = ActCore(TINY)
            save_file(reference.state_dict(), str(canonical))
            alias = root / "current"
            alias.symlink_to(canonical.name)
            target = ActCore(TINY)
            for layout in ("direct", "blob"):
                if layout == "blob":
                    canonical.rename(root / "012345")
                    canonical.symlink_to("012345")
                with self.subTest(layout=layout):
                    load_act_checkpoint(target, alias)
                    for key, tensor in target.state_dict().items():
                        self.assertTrue(torch.equal(tensor, reference.state_dict()[key]), key)

    def test_structural_fields_and_aliases_have_one_checkpoint_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(ActCore(TINY).state_dict(), str(root / "model.safetensors"))
            target = ActCore(TINY)
            for declarations, error in (
                ({"n_heads": 8, "nheads": 4}, "Contradictory.*nheads"),
                ({"n_heads": 8}, "architecture mismatch.*nheads"),
                ({"chunk_size": 2}, "architecture mismatch.*action_horizon"),
                ({"state_dim": 14,
                  "input_features": {"joints": {"type": "STATE", "shape": [7]}}},
                 "Contradictory.*state_dim"),
                ({"action_dim": 14,
                  "output_features": {"command": {"type": "ACTION", "shape": [7]}}},
                 "Contradictory.*action_dim"),
            ):
                (root / "config.json").write_text(json.dumps(declarations))
                cfg = tiny_config()
                cfg.model.update(checkpoint=str(root), allow_artifact_codec_override=True)
                with self.subTest(declarations=declarations):
                    with self.assertRaisesRegex(ValueError, error):
                        ActConfig.from_config(cfg, mode="train")
                    with self.assertRaisesRegex(ValueError, error):
                        load_act_checkpoint(target, root, allow_artifact_codec_override=True)
            (root / "config.json").write_text(json.dumps({"n_heads": 4, "nheads": 4}))
            self.assertEqual(ActConfig.from_config(cfg, mode="train").nheads, 4)
            load_act_checkpoint(target, root)

    def test_deployment_with_symlinked_weights_directory_requires_its_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared"
            shared.mkdir()
            core = ActCore(TINY)
            torch.save(core.state_dict(), shared / "full_weights.pt")
            deployment = root / "orphan/deployment"
            deployment.mkdir(parents=True)
            (deployment / "act_config.json").write_text(json.dumps(TINY.to_dict()))
            (deployment / "pytorch").symlink_to(shared, target_is_directory=True)
            weights = deployment / "pytorch/full_weights.pt"
            alias = root / "alias.pt"
            alias.symlink_to(weights.relative_to(root))
            for path in (weights, alias):
                with self.subTest(path=path):
                    with self.assertRaisesRegex(FileNotFoundError, "manifest.*config_resolved"):
                        load_act_checkpoint(core, path)
                    cfg = tiny_config()
                    cfg.model.checkpoint = str(path)
                    with self.assertRaisesRegex(FileNotFoundError, "manifest.*config_resolved"):
                        ActConfig.from_config(cfg, mode="train")

    def test_orphan_deployment_cannot_load_as_lerobot(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployment = root / "deployment"
            weights = deployment / "pytorch/full_weights.pt"
            weights.parent.mkdir(parents=True)
            torch.save(core.state_dict(), weights)
            (deployment / "act_config.json").write_text(
                json.dumps(replace(TINY, aloha_first_decoder_layer=True).to_dict())
            )
            alias = root / "weights.pt"
            alias.symlink_to(weights)
            wrapper = root / "external"
            wrapper.mkdir()
            (wrapper / "pytorch_model.bin").symlink_to(weights)
            for path in (weights, weights.parent, deployment, root, alias, wrapper):
                with self.subTest(path=path), patch.object(core, "load_state_dict") as load:
                    with self.assertRaisesRegex(FileNotFoundError, "manifest.*config_resolved"):
                        load_act_checkpoint(core, path)
                    load.assert_not_called()

    def test_intermediate_weight_symlink_retains_its_deployment_contract(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = root / "shared.pt"
            shared.touch()
            deployment = root / "orphan/deployment"
            weights = deployment / "pytorch/full_weights.pt"
            weights.parent.mkdir(parents=True)
            (deployment / "act_config.json").write_text(json.dumps(TINY.to_dict()))
            weights.symlink_to("../../../shared.pt")
            alias = root / "alias.pt"
            alias.symlink_to(weights)
            self.assertEqual(alias.resolve(strict=True), shared.resolve())
            with self.assertRaisesRegex(FileNotFoundError, "manifest.*config_resolved"):
                load_act_checkpoint(core, alias)

            # Completing the intermediate Artifact makes its manifest authoritative,
            # including when it locates the codec next to the deployment weights.
            sidecar = weights.parent / "act_config.json"
            (deployment / "act_config.json").rename(sidecar)
            saved = tiny_config()
            save_config(saved, deployment.parent / "config_resolved.yaml")
            save_config({"schema_version": 2, "model": {"target": saved.model.target}, "files": {
                "weights": "deployment/pytorch/full_weights.pt",
                "act_config": "deployment/pytorch/act_config.json",
            }}, deployment.parent / "manifest.yaml")
            # Keep deployment weights contained in the complete Artifact.
            weights.unlink()
            torch.save(core.state_dict(), weights)
            load_act_checkpoint(core, alias)

    def test_public_artifact_loader_validates_saved_and_requested_codecs(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "deployment").mkdir()
            sidecar = root / "deployment/act_config.json"
            sidecar.write_text(json.dumps(TINY.to_dict()))
            saved = tiny_config()
            cameras = {"front": "rgb", "side": "rgb_side"}
            saved.data.field_mapping.images = cameras
            save_config(saved, root / "config_resolved.yaml")
            torch.save(core.state_dict(), root / "weights.pt")
            model = {"target": saved.model.target, "camera_names": list(cameras)}
            manifest = {"schema_version": 2, "model": model, "files": {"weights": "weights.pt"}}
            for key, value in (
                ("camera_names", ["side", "front"]), ("image_norm", "none"),
                ("image_resize_mode", "resize_with_pad"), ("image_size", [64, 32]),
                ("normalization", "quantile"), ("norm_convention", "lerobot"),
            ):
                with self.subTest(manifest_field=key):
                    changed = {**manifest, "model": {**model, key: value}}
                    save_config(changed, root / "manifest.yaml")
                    with self.assertRaisesRegex(ValueError, key):
                        load_act_checkpoint(core, root, allow_artifact_codec_override=True)
            save_config(manifest, root / "manifest.yaml")
            sidecar.write_text(json.dumps({**TINY.to_dict(), "image_norm": "none"}))
            with self.assertRaisesRegex(ValueError, "image_norm"):
                load_act_checkpoint(core, root)
            sidecar.write_text(json.dumps(TINY.to_dict()))
            load_act_checkpoint(core, root, image_norm="imagenet", camera_mapping=cameras)
            for request in (
                {"image_norm": "none"}, {"camera_mapping": {}},
                {"camera_mapping": dict(reversed(cameras.items()))},
                {"field_mapping": {"images": {**cameras, "side": "other"}}},
                {"field_mapping": {"images": {}}, "camera_mapping": cameras},
            ):
                with self.subTest(request=request):
                    with self.assertRaisesRegex(ValueError, "allow_artifact_codec_override=true"):
                        load_act_checkpoint(core, root, **request)
                    load_act_checkpoint(core, root, allow_artifact_codec_override=True, **request)

    def test_public_loader_rejects_consistently_invalid_artifact_codecs(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "deployment").mkdir()
            saved = tiny_config()
            for field, bad in (
                ("image_norm", "imagent"), ("image_resize_mode", "nearest"),
                ("image_size", [True, 32]), ("normalization", "unknown"),
                ("camera_names", ["", ""]), ("norm_convention", "lerbot"),
            ):
                with self.subTest(field=field):
                    recipe = clone_config(saved)
                    section = recipe.data if field == "normalization" else recipe.model
                    section[field] = bad
                    save_config(recipe, root / "config_resolved.yaml")
                    save_config({"schema_version": 2, "model": {
                        "target": saved.model.target, field: bad
                    }, "files": {}}, root / "manifest.yaml")
                    (root / "deployment/act_config.json").write_text(
                        json.dumps({**TINY.to_dict(), field: bad})
                    )
                    with self.assertRaisesRegex(ValueError, field):
                        load_act_checkpoint(core, root, allow_artifact_codec_override=True)

    def test_public_loader_requires_transfer_opt_in_for_training_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            external, artifact = (Path(tmp) / name for name in ("external", "artifact"))
            external.mkdir()
            (artifact / "deployment").mkdir(parents=True)
            core = ActCore(TINY)
            torch.save(core.state_dict(), external / "pytorch_model.bin")
            (external / "config.json").write_text(json.dumps(TINY.to_dict()))
            (artifact / "deployment/act_config.json").write_text(json.dumps(TINY.to_dict()))
            (artifact / "weights.pt").hardlink_to(external / "pytorch_model.bin")
            saved = tiny_config()
            save_config(saved, artifact / "config_resolved.yaml")
            save_config({"schema_version": 2, "model": {"target": saved.model.target},
                         "files": {"weights": "weights.pt"}}, artifact / "manifest.yaml")
            for field, changed in (("dropout", 0.2), ("kl_weight", 0.5)):
                target = ActCore(replace(TINY, **{field: changed}))
                for source in (artifact, external):
                    with self.subTest(field=field, source=source.name):
                        with self.assertRaisesRegex(ValueError, field + ".*override=true"):
                            load_act_checkpoint(target, source)
                        load_act_checkpoint(target, source, allow_artifact_codec_override=True)
                        self.assertEqual(getattr(target.config, field), changed)

    def test_readout_keeps_a_replacement_parameter_frozen(self):
        decoder = ActCore(TINY).decoder
        layer = decoder.layers[1].linear1
        decoder.set_readout(True)
        layer.weight = torch.nn.Parameter(layer.weight.detach().clone(), requires_grad=False)
        decoder.set_readout(False)
        self.assertFalse(layer.weight.requires_grad)
        self.assertTrue(layer.bias.requires_grad)

    def test_decoder_reload_preserves_caller_frozen_parameters(self):
        core = ActCore(TINY)
        first = next(core.decoder.layers[0].parameters())
        last = list(core.decoder.layers[1].parameters())
        first.requires_grad_(False)
        last[0].requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            full = Path(tmp) / "weights.pt"
            aloha = Path(tmp) / "policy_best.ckpt"
            torch.save(core.state_dict(), full)
            torch.save(aloha_state_dict(core), aloha)
            for previous in ("full", "aloha"):
                with self.subTest(previous=previous):
                    if previous == "aloha":
                        load_act_checkpoint(core, aloha)
                        load_act_checkpoint(core, aloha)
                        self.assertFalse(any(p.requires_grad for p in last))
                    load_act_checkpoint(core, full)
                    self.assertFalse(first.requires_grad)
                    self.assertFalse(last[0].requires_grad)
                    self.assertTrue(all(p.requires_grad for p in last[1:]))

    def test_lerobot_reload_after_aloha_restores_full_decoder(self):
        source, reused, fresh = (ActCore(TINY).eval() for _ in range(3))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aloha = root / "policy_best.ckpt"
            torch.save(aloha_state_dict(reused), aloha)
            load_act_checkpoint(reused, aloha)
            self.assertTrue(reused.config.aloha_first_decoder_layer)
            self.assertFalse(any(p.requires_grad for p in reused.decoder.layers[1].parameters()))
            path = root / "model.safetensors"
            save_file(source.state_dict(), str(path))
            (root / "config.json").write_text(json.dumps(TINY.to_dict()))
            for target in (reused, fresh):
                load_act_checkpoint(target, path)
                self.assertFalse(target.config.aloha_first_decoder_layer)
                self.assertEqual(target.decoder.readout_depth, TINY.dec_layers)
                self.assertTrue(all(p.requires_grad for p in target.decoder.layers.parameters()))
            state, images = torch.randn(1, 7), torch.randn(1, 2, 3, 32, 32)
            with torch.no_grad():
                torch.testing.assert_close(
                    reused.forward_infer(state, images), fresh.forward_infer(state, images),
                    atol=0, rtol=0,
                )

    def test_position_table_comparison_moves_both_operands_to_cpu(self):
        class ResidentPosition(torch.Tensor):
            def cpu(self):
                return self.as_subclass(torch.Tensor)

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.allclose:
                    raise AssertionError("Position tables must be moved to CPU before comparison")
                return super().__torch_function__(func, types, args, kwargs or {})

        target = ActCore(TINY)
        target.vae_encoder_pos_enc = target.vae_encoder_pos_enc.as_subclass(ResidentPosition)
        state = target.state_dict()
        state["vae_encoder_pos_enc"] = target.vae_encoder_pos_enc.clone()
        with tempfile.TemporaryDirectory() as tmp, patch(
            "dobot_nexus.models.act.training.checkpoint.read_tensor_file", return_value=state
        ):
            load_act_checkpoint(target, Path(tmp) / "weights.pt")

    def test_artifact_requires_consistent_metadata_and_restores_its_readout(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            deployment = root / "deployment"
            deployment.mkdir()
            saved = tiny_config()
            manifest = {
                "schema_version": 2,
                "files": {"weights": "weights.pt"},
                "model": {"family": "act", "target": saved.model.target},
            }
            weights = root / "weights.pt"
            torch.save(core.state_dict(), weights)
            act_config = deployment / "act_config.json"
            resolved = root / "config_resolved.yaml"
            for readout in (True, False):
                saved.model.aloha_first_decoder_layer = readout
                save_config(saved, resolved)
                save_config(manifest, root / "manifest.yaml")
                architecture = replace(TINY, aloha_first_decoder_layer=readout)
                act_config.write_text(json.dumps(architecture.to_dict()))
                load_act_checkpoint(core, root)
                self.assertEqual(core.config.aloha_first_decoder_layer, readout)
                self.assertEqual(core.decoder.readout_depth, 1 if readout else TINY.dec_layers)
                for parameter in core.decoder.layers[1].parameters():
                    self.assertEqual(parameter.requires_grad, not readout)

            for fault, error, message in (
                ("missing deployment", FileNotFoundError, "act_config"),
                ("missing recipe", FileNotFoundError, "config_resolved"),
                ("recipe mismatch", ValueError, "nheads"),
                ("manifest mismatch", ValueError, "nheads"),
            ):
                with self.subTest(fault=fault):
                    saved.model.nheads = 2 if fault == "recipe mismatch" else 4
                    manifest["model"]["nheads"] = 2 if fault == "manifest mismatch" else 4
                    save_config(saved, resolved)
                    save_config(manifest, root / "manifest.yaml")
                    act_config.write_text(json.dumps(TINY.to_dict()))
                    if fault == "missing deployment":
                        act_config.unlink()
                    if fault == "missing recipe":
                        resolved.unlink()
                    with patch.object(core, "load_state_dict") as load:
                        with self.assertRaisesRegex(error, message):
                            load_act_checkpoint(core, root)
                        load.assert_not_called()

    def test_long_horizon_vae_table_matches_upstream_float64_calculation(self):
        core = ActCore(replace(TINY, action_horizon=256, hidden_dim=512))
        positions = np.arange(258, dtype=np.float64)[:, None]
        channels = np.arange(512)
        angles = positions / np.power(10000.0, 2 * (channels // 2) / 512)
        table = np.where(channels % 2 == 0, np.sin(angles), np.cos(angles))
        upstream = torch.tensor(table, dtype=torch.float32)[None]
        torch.testing.assert_close(core.vae_encoder_pos_enc, upstream, atol=1e-7, rtol=0)
        state = {**core.state_dict(), "vae_encoder_pos_enc": upstream}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_file(state, str(path))
            load_act_checkpoint(core, path)
            upstream[0, 255, 10] += 0.1
            save_file(state, str(path))
            with self.assertRaisesRegex(ValueError, "sinusoidal positions"):
                load_act_checkpoint(core, path)

    def test_aloha_raw_and_wrapped_first_decoder_readout(self):
        core = ActCore(TINY).eval()
        state = torch.randn(2, TINY.state_dim)
        images = torch.randn(2, 2, 3, 64, 64)
        expected = reference_actions(core, state, images, aloha=True)
        # Distinguish ALOHA's first-layer readout from a normal last-layer ACT decoder.
        with torch.no_grad():
            self.assertFalse(torch.allclose(expected, core.forward_infer(state, images)))
        external = aloha_state_dict(core)
        with tempfile.TemporaryDirectory() as tmp:
            for wrapped in (False, True):
                with self.subTest(wrapped=wrapped):
                    torch.save(
                        {"model": external} if wrapped else external, Path(tmp) / "policy_best.ckpt"
                    )
                    cfg = tiny_config()
                    cfg.model.checkpoint = tmp
                    model = ActModel.from_config(cfg, mode="train")
                    self.assertTrue(model.act_config.aloha_first_decoder_layer)
                    self.assertFalse(
                        any(
                            p.requires_grad for p in model.core_model.decoder.layers[1].parameters()
                        )
                    )
                    torch.testing.assert_close(
                        model.core_model.state_dict(), core.state_dict(), rtol=0, atol=0
                    )
                    with torch.no_grad():
                        actual = model.core_model.eval().forward_infer(state, images)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

    def test_import_rejects_negative_backbone_variance_and_invalid_position_tables(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.pt"
            for key, value, message in (
                ("backbone.bn1.running_var", -torch.ones(64), "negative running variance"),
                ("model.pos_table", core.vae_encoder_pos_enc[:, :-1], "pos_table: expected"),
                ("vae_encoder_pos_enc", core.vae_encoder_pos_enc + 0.1, "sinusoidal positions"),
            ):
                with self.subTest(key=key):
                    state = (
                        aloha_state_dict(core) if key == "model.pos_table" else core.state_dict()
                    )
                    state[key] = value
                    torch.save(state, path)
                    with self.assertRaisesRegex(ValueError, message):
                        load_act_checkpoint(core, path)
                    self.assertTrue((core.backbone.bn1.running_var >= 0).all())

    def test_aloha_codec_changes_require_explicit_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy_best.ckpt"
            torch.save(aloha_state_dict(ActCore(TINY)), path)
            for field, value, expected in (
                ("image_norm", "none", "model.image_norm=imagenet"),
                ("normalization", "quantile", "data.normalization=zscore"),
            ):
                with self.subTest(field=field):
                    cfg = tiny_config()
                    cfg.model.checkpoint = str(path)
                    section = cfg.model if field == "image_norm" else cfg.data
                    section[field] = value
                    with self.assertRaisesRegex(
                        ValueError, rf"{expected}.*allow_artifact_codec_override=true"
                    ):
                        ActModel.from_config(cfg, mode="train")
                    cfg.model.allow_artifact_codec_override = True
                    model = ActModel.from_config(cfg, mode="train")
                    codec = model.act_config if field == "image_norm" else model.adapter.pipeline
                    self.assertEqual(getattr(codec, field), value)

    def test_lerobot_files_restore_configuration_parameters_and_stats(self):
        core = ActCore(replace(TINY, state_dim=5, action_dim=3)).eval()
        state = torch.randn(2, 5)
        images = torch.randn(2, 2, 3, 64, 64)
        expected = reference_actions(core, state, images, aloha=False)
        payload = {f"model.{key}": value for key, value in core.state_dict().items()}
        payload["model.vae_encoder_pos_enc"] = core.vae_encoder_pos_enc
        for prefix, width in (
            ("normalize_inputs.buffer_observation_state", 5),
            ("normalize_targets.buffer_action", 3),
            ("unnormalize_outputs.buffer_action", 3),
        ):
            payload[f"{prefix}.mean"] = torch.arange(width).float()
            payload[f"{prefix}.std"] = torch.arange(1, width + 1).float()
        for camera in ("rgb", "wrist_rgb"):
            prefix = f"normalize_inputs.buffer_{camera}"
            payload[f"{prefix}.mean"] = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            payload[f"{prefix}.std"] = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        config_json = {
            "type": "act",
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [5]},
                "rgb": {"type": "VISUAL", "shape": [3, 64, 64]},
                "wrist_rgb": {"type": "VISUAL", "shape": [3, 64, 64]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [3]}},
            "chunk_size": 3,
            "dim_model": 16,
            "dim_feedforward": 24,
            "n_heads": 4,
            "n_encoder_layers": 1,
            "n_decoder_layers": 2,
            "n_vae_encoder_layers": 1,
            "latent_dim": 4,
            "dropout": 0.0,
            "vision_backbone": "resnet18",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("model.safetensors", "pytorch_model.bin"):
                with self.subTest(file=name):
                    root = Path(tmp) / Path(name).suffix[1:]
                    root.mkdir()
                    (root / "config.json").write_text(json.dumps(config_json))
                    if name.endswith(".safetensors"):
                        save_file(payload, str(root / name))
                    else:
                        torch.save(payload, root / name)
                    cfg = load_config(
                        "act",
                        [f"model.checkpoint={root}", "model.pretrained_backbone=null"],
                        expected_task="train",
                    )
                    cfg.data.field_mapping.images = {"front": "rgb", "wrist": "wrist_rgb"}
                    model = ActModel.from_config(cfg, mode="infer")
                    self.assertEqual(model.act_config.core_config(), core.config)
                    torch.testing.assert_close(
                        model.core_model.state_dict(), core.state_dict(), rtol=0, atol=0
                    )
                    for field, width in (("state", 5), ("actions", 3)):
                        stats = model.adapter.pipeline.stats[field]
                        np.testing.assert_array_equal(stats.mean, np.arange(width))
                        np.testing.assert_array_equal(stats.std, np.arange(1, width + 1))
                    with torch.no_grad():
                        actual = model.core_model.forward_infer(state, images)
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

            for stat in ("mean", "std"):
                del payload[f"normalize_inputs.buffer_wrist_rgb.{stat}"]
            incomplete = Path(tmp) / "missing_camera.bin"
            torch.save(payload, incomplete)
            with self.assertRaisesRegex(ValueError, "missing image:wrist_rgb"):
                load_act_checkpoint(
                    core, incomplete, camera_mapping={"front": "rgb", "wrist": "wrist_rgb"}
                )

    def test_lerobot_rejects_invalid_weights_before_loading_parameters(self):
        source = ActCore(TINY)
        weights = {f"model.{key}": value for key, value in source.state_dict().items()}
        key = "model.action_head.bias"
        bias = weights[key]
        destination = ActCore(TINY)
        original = destination.backbone.conv1.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pytorch_model.bin"
            for case, value, error in (
                ("missing", None, "Missing ACT checkpoint keys.*action_head.bias"),
                ("unexpected", bias, "Unexpected ACT checkpoint key: extra"),
                ("shape", bias[1:], "action_head.bias: expected"),
                ("dtype", bias.double(), "action_head.bias: expected"),
                ("non-finite", torch.full_like(bias, float("inf")), "action_head.bias.*non-finite"),
            ):
                with self.subTest(case=case):
                    invalid = weights.copy()
                    if value is None:
                        del invalid[key]
                    else:
                        invalid["model.extra" if case == "unexpected" else key] = value
                    torch.save(invalid, path)
                    with self.assertRaisesRegex(ValueError, error):
                        load_act_checkpoint(destination, path)
                    torch.testing.assert_close(
                        destination.backbone.conv1.weight, original, atol=0, rtol=0
                    )

    def test_embedded_vectors_use_the_declared_checkpoint_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core = ActCore(TINY)

            def write_weights(state_key, action_key):
                weights = core.state_dict()
                for prefix in (
                    f"normalize_inputs.buffer_{state_key}",
                    f"normalize_targets.buffer_{action_key}",
                    f"unnormalize_outputs.buffer_{action_key}",
                ):
                    weights[prefix + ".mean"] = torch.arange(7).float()
                    weights[prefix + ".std"] = torch.ones(7)
                torch.save(weights, root / "pytorch_model.bin")

            policy = {
                **TINY.to_dict(),
                "input_features": {"observation.state": {"type": "STATE", "shape": [7]}},
                "output_features": {"action": {"type": "ACTION", "shape": [7]}},
                "normalization_mapping": {"STATE": "MEAN_STD", "ACTION": "MEAN_STD"},
            }
            path = root / "config.json"
            path.write_text(json.dumps(policy))
            cfg = tiny_config()
            cfg.model.update(checkpoint=tmp, image_norm="none")
            cfg.data.field_mapping.update(state="joint_pos", action="command")
            for state_key, action_key in (
                ("joint_pos", "command"), ("joint_pos", "action"), ("observation_state", "command")
            ):
                with self.subTest(state_key=state_key, action_key=action_key):
                    write_weights(state_key, action_key)
                    with self.assertRaisesRegex(ValueError, "checkpoint key|normalization"):
                        ActModel.from_config(clone_config(cfg), mode="infer")

            policy["input_features"] = {"sensors.position": {"type": "STATE", "shape": [7]}}
            policy["output_features"] = {"controls.motor": {"type": "ACTION", "shape": [7]}}
            path.write_text(json.dumps(policy))
            write_weights("sensors_position", "controls_motor")
            model = ActModel.from_config(cfg, mode="infer")
            for name in ("state", "actions"):
                np.testing.assert_array_equal(model.adapter.pipeline.stats[name].mean, np.arange(7))

    def test_raw_embedded_camera_norm_is_checked_before_destination_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tiny_config()
            cfg.model.update(checkpoint=tmp, image_norm="none")
            weights = embedded_visual_weights(ActCore(TINY), "rgb")
            prefix = "normalize_inputs.buffer_rgb"
            path = Path(tmp) / "pytorch_model.bin"
            torch.save(weights, path)
            with self.assertRaisesRegex(ValueError, "image_norm.*allow_artifact_codec_override"):
                ActModel.from_config(clone_config(cfg), mode="infer")
            cfg.model.allow_artifact_codec_override = True
            cfg.data.field_mapping.images = {"public": "destination.camera"}
            model = ActModel.from_config(clone_config(cfg), mode="infer")
            self.assertEqual(model.act_config.image_norm, "none")
            weights[prefix + ".mean"].zero_()
            torch.save(weights, path)
            with self.assertRaisesRegex(ValueError, "image_norm=imagenet"):
                ActModel.from_config(clone_config(cfg), mode="infer")

    def test_raw_embedded_camera_mapping_covers_each_camera_once(self):
        core = ActCore(TINY)
        front, wrist = "observation.images.front", "observation.images.wrist"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            save_file(embedded_visual_weights(core, front, wrist), str(path))
            load_act_checkpoint(core, path, camera_mapping={"left": front, "right": wrist})
            for mapping in ({}, {"a": front}, {"a": front, "b": front, "c": wrist}):
                with self.subTest(mapping=mapping):
                    with self.assertRaisesRegex(ValueError, "allow_artifact_codec_override"):
                        load_act_checkpoint(core, path, camera_mapping=mapping)
                    load_act_checkpoint(
                        core, path, camera_mapping=mapping, allow_artifact_codec_override=True
                    )

    def test_embedded_visual_buffers_contradict_declared_identity_even_with_override(self):
        core = ActCore(TINY)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(embedded_visual_weights(core, "front"), str(root / "model.safetensors"))
            (root / "config.json").write_text(json.dumps({
                "input_features": {"front": {"type": "VISUAL", "shape": [3, 32, 32]}},
                "normalization_mapping": {"STATE": "MEAN_STD", "ACTION": "MEAN_STD",
                                          "VISUAL": "IDENTITY"},
            }))
            for allow in (False, True):
                with self.subTest(allow=allow), self.assertRaisesRegex(ValueError, "IDENTITY"):
                    load_act_checkpoint(core, root, allow_artifact_codec_override=allow)

    def test_public_loader_checks_declared_architecture_before_loading_weights(self):
        target = ActCore(replace(TINY, nheads=2))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_file(ActCore(TINY).state_dict(), str(root / "model.safetensors"))
            with patch.object(target, "load_state_dict", wraps=target.load_state_dict) as load:
                for field, value in (
                    ("n_heads", 4), ("feedforward_activation", "gelu"), ("pre_norm", True),
                    ("replace_final_stride_with_dilation", True), ("use_vae", False),
                    ("vision_backbone", "resnet34"), ("aloha_first_decoder_layer", True),
                ):
                    with self.subTest(field=field):
                        (root / "config.json").write_text(json.dumps({field: value}))
                        canonical = {"vision_backbone": "backbone", "n_heads": "nheads"}
                        with self.assertRaisesRegex(ValueError, canonical.get(field, field)):
                            load_act_checkpoint(target, root, allow_artifact_codec_override=True)
                        load.assert_not_called()

    def test_stock_template_inherits_custom_vector_columns_independently(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(json.dumps({
                "input_features": {"sensors.position": {"type": "STATE", "shape": [7]}},
                "output_features": {"controls.motor": {"type": "ACTION", "shape": [7]}},
            }))
            for overrides, state, action in (
                ([], "sensors.position", "controls.motor"),
                (["data.field_mapping.state=observation.state"], "observation.state",
                 "controls.motor"),
                (["data.field_mapping.action=action"], "sensors.position", "action"),
                (["data.field_mapping.state=local", "data.field_mapping.action=target"],
                 "local", "target"),
            ):
                with self.subTest(overrides=overrides):
                    cfg = load_config(
                        "act", [f"model.checkpoint={tmp}", *overrides], expected_task="train"
                    )
                    ActConfig.from_config(cfg, mode="train")
                    self.assertEqual(cfg.data.field_mapping.state, state)
                    self.assertEqual(cfg.data.field_mapping.action, action)


class ActHubSourceTest(unittest.TestCase):
    def test_distributed_floating_source_opens_only_one_ref(self):
        head = "a" * 40
        messages, revisions = [], []

        def open_source(**kwargs):
            self.assertTrue(messages, "full reader was constructed before broadcast")
            revisions.append(kwargs["revision"])
            return SimpleNamespace(is_local=False, resolved_revision=kwargs["revision"] or head)

        def broadcast(message, src):
            self.assertEqual(src, 0)
            if not messages:
                messages.extend(message)
            else:
                message[:] = messages

        data = {"path": "org/robot", "revision": None}
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_rank", side_effect=[0, 1]),
            patch("torch.distributed.broadcast_object_list", side_effect=broadcast),
            patch("dobot_nexus.data.lerobot.hub.hub_info_snapshot",
                  side_effect=lambda *args: Path(head)) as metadata,
            patch("dobot_nexus.models.act.data.source.LeRobotSource", side_effect=open_source),
        ):
            first = build_source(data, 2)
            head = "b" * 40
            second = build_source(data, 2)
        self.assertEqual(messages, ["a" * 40])
        metadata.assert_called_once_with("org/robot", "auto", None)
        self.assertEqual(revisions, [first.resolved_revision] * 2)
        self.assertEqual(first.resolved_revision, second.resolved_revision)

    def test_remote_timestamps_use_native_metadata_before_opening_dataset(self):
        metadata = Mock(return_value=SimpleNamespace(fps=30, info={"codebase_version": "v3.0"}))
        dataset = Mock(return_value=SimpleNamespace(root=Path.cwd()))
        api = SimpleNamespace(LeRobotDatasetMetadata=metadata, LeRobotDataset=dataset)
        with (
            patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot", return_value=None),
            patch.dict(sys.modules, {"lerobot.datasets.lerobot_dataset": api}),
        ):
            cfg = {"path": "organization/synthetic-test"}
            source = build_source(cfg, 3)
            self.assertEqual(source.resolved_fps, 30)
            self.assertEqual(
                dataset.call_args.kwargs["delta_timestamps"]["action"], [0, 1 / 30, 2 / 30]
            )
            metadata.assert_called_once_with(repo_id=cfg["path"])
            with self.assertRaisesRegex(ValueError, "native LeRobot fps=30"):
                build_source({**cfg, "fps": 10}, 3)
            dataset.assert_called_once()


class ActProcessorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.core = ActCore(TINY).eval()
        cls.core.backbone.bn1.running_mean.copy_(torch.linspace(-0.1, 0.1, 64))
        cls.core.backbone.bn1.running_var.copy_(torch.linspace(0.8, 1.2, 64))
        cls.weights = Path(temp.name) / "model.safetensors"
        save_file(cls.core.state_dict(), str(cls.weights))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "policy"
        self.root.mkdir()
        (self.root / "model.safetensors").symlink_to(self.weights)
        normalization = {"STATE": "MEAN_STD", "ACTION": "MEAN_STD", "VISUAL": "IDENTITY"}
        config = {
            **TINY.to_dict(),
            "type": "act",
            "normalization_mapping": normalization,
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [7]},
                "observation.images.wrist": {"type": "VISUAL", "shape": [3, 64, 64]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        }
        (self.root / "config.json").write_text(json.dumps(config))
        self.std = torch.tensor([1e-8] + [0.5] * 6)
        self.pre = {
            "observation.state.mean": torch.zeros(7),
            "observation.state.std": self.std,
            "observation.images.wrist.mean": torch.zeros(3, 1, 1),
            "observation.images.wrist.std": torch.ones(3, 1, 1),
            "action.mean": torch.arange(7).float(),
            "action.std": self.std.clone(),
        }
        save_file(self.pre, str(self.root / "pre.safetensors"))
        save_file(
            {k: v for k, v in self.pre.items() if k.startswith("action.")},
            str(self.root / "post.safetensors"),
        )
        for stage, registry in (
            ("pre", "normalizer_processor"),
            ("post", "unnormalizer_processor"),
        ):
            features = config["output_features"].copy()
            if stage == "pre":
                features.update(config["input_features"])
            steps = [
                {
                    "registry_name": registry,
                    "config": {"features": features, "norm_map": normalization, "eps": 1e-8},
                    "state_file": f"{stage}.safetensors",
                }
            ]
            (self.root / f"policy_{stage}processor.json").write_text(json.dumps({"steps": steps}))

    def train_config(self, *overrides):
        return load_config(
            "act", [f"model.checkpoint={self.root}", *overrides], expected_task="train"
        )

    def test_codec_transfer_rules_match_for_recipe_and_configured_core(self):
        path = self.root / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "image_resize_mode": "resize"}))
        base = self.train_config("model.pretrained_backbone=null")
        trained = ActConfig.from_config(base, mode="train")
        core = ActCore(trained, initialize_backbone=False)
        for field, value in (("image_size", [32, 32]), ("image_resize_mode", "resize_with_pad"),
                             ("image_norm", "imagenet"), ("norm_convention", "nexus")):
            with self.subTest(field=field):
                cfg = self.train_config()
                cfg.model[field] = value
                with self.assertRaisesRegex(ValueError, field + ".*override=true"):
                    ActConfig.from_config(cfg, mode="train")
                core.config = replace(trained, **{field: value})
                with self.assertRaisesRegex(ValueError, field + ".*override=true"):
                    load_act_checkpoint(core, self.root)
                cfg.model.allow_artifact_codec_override = True
                ActConfig.from_config(cfg, mode="train")
                load_act_checkpoint(core, self.root, allow_artifact_codec_override=True)

    def test_weight_alias_uses_source_policy_and_processor_files(self):
        canonical = self.root / "model.safetensors"
        alias = self.root.parent / "aliases/model.safetensors"
        alias.parent.mkdir()
        alias.symlink_to(canonical)
        for field, value in (("nheads", 2), ("dropout", 0.2), ("kl_weight", 0.5)):
            target = ActCore(replace(TINY, **{field: value}))
            errors = []
            for path in (canonical, alias):
                with self.subTest(field=field, path=path):
                    cfg = self.train_config(f"model.checkpoint={path}", f"model.{field}={value}")
                    with self.assertRaisesRegex(ValueError, field) as config_error:
                        ActConfig.from_config(cfg, mode="train")
                    with self.assertRaisesRegex(ValueError, field) as load_error:
                        load_act_checkpoint(target, path)
                    errors.append((str(config_error.exception), str(load_error.exception)))
            self.assertEqual(errors[0], errors[1])

        config = self.train_config(f"model.checkpoint={alias.parent}")
        resolved = ActConfig.from_config(config, mode="train")
        self.assertEqual(resolved.camera_names, ("wrist",))
        self.assertEqual(resolved.image_norm, "none")
        stats = load_act_checkpoint(self.core, alias)
        np.testing.assert_array_equal(stats["state"].std, self.std.numpy())

    def test_weight_alias_cannot_shadow_source_metadata(self):
        alias = self.root.parent / "alias/model.safetensors"
        alias.parent.mkdir()
        alias.symlink_to(self.root / "model.safetensors")
        policy = json.loads((self.root / "config.json").read_text())
        alias_config = alias.parent / "config.json"
        cfg = self.train_config(
            f"model.checkpoint={alias}", "model.allow_artifact_codec_override=true"
        )
        for field, bad in (("nheads", 2), ("dropout", False)):
            with self.subTest(field=field):
                alias_config.write_text(json.dumps({**policy, field: bad}))
                with self.assertRaisesRegex(ValueError, "Conflicting LeRobot config.json"):
                    load_act_checkpoint(self.core, alias, allow_artifact_codec_override=True)
                with self.assertRaisesRegex(ValueError, "Conflicting LeRobot config.json"):
                    ActConfig.from_config(cfg, mode="train")

        alias_config.write_text(json.dumps(policy, indent=2))
        stats = load_act_checkpoint(self.core, alias)
        np.testing.assert_array_equal(stats["state"].std, self.std.numpy())
        for name in ("policy_preprocessor.json", "policy_postprocessor.json", "post.safetensors"):
            shutil.copyfile(self.root / name, alias.parent / name)
        save_file({**self.pre, "action.mean": torch.ones(7)}, str(alias.parent / "pre.safetensors"))
        with self.assertRaisesRegex(ValueError, "Conflicting LeRobot policy_preprocessor.json"):
            load_act_checkpoint(self.core, alias)

    def save_standalone_stats(self):
        return save_norm_stats(
            self.root / "stats.json",
            {
                "state": NormStats(
                    self.pre["observation.state.mean"].numpy(),
                    self.pre["observation.state.std"].numpy(),
                ),
                "actions": NormStats(
                    self.pre["action.mean"].numpy(), self.pre["action.std"].numpy()
                ),
            },
        )

    def test_public_loader_checks_camera_mapping_across_identity_and_storage_formats(self):
        wrist = "observation.images.wrist"
        for stage, mapping in (("0.4", {"wrist": "outside"}), ("0.3", {})):
            with self.subTest(stage=stage):
                if stage == "0.3":
                    for kind in ("pre", "post"):
                        (self.root / f"policy_{kind}processor.json").unlink()
                        (self.root / f"{kind}.safetensors").unlink()
                load_act_checkpoint(self.core, self.root, camera_mapping={"alias": wrist})
                with self.assertRaisesRegex(ValueError, "VISUAL feature exactly once"):
                    load_act_checkpoint(
                        self.core, self.root,
                        field_mapping={"state": "qpos"}, camera_mapping=mapping,
                    )
                load_act_checkpoint(
                    self.core, self.root, camera_mapping=mapping, allow_artifact_codec_override=True
                )

    def test_excluded_processor_camera_outside_policy_inputs_needs_no_stats(self):
        wrist, unused = "observation.images.wrist", "observation.images.unused"
        path = self.root / "config.json"
        policy = json.loads(path.read_text())
        policy["normalization_mapping"]["VISUAL"] = "MEAN_STD"
        path.write_text(json.dumps(policy))
        for kind in ("pre", "post"):
            path = self.root / f"policy_{kind}processor.json"
            processor = json.loads(path.read_text())
            step = processor["steps"][0]["config"]
            step["norm_map"] = policy["normalization_mapping"]
            if kind == "pre":
                step["features"][unused] = step["features"][wrist]
                step["normalize_observation_keys"] = ["observation.state", wrist]
            path.write_text(json.dumps(processor))
        self.pre[f"{wrist}.mean"] = torch.tensor([0.485, 0.456, 0.406])
        self.pre[f"{wrist}.std"] = torch.tensor([0.229, 0.224, 0.225])
        save_file(self.pre, str(self.root / "pre.safetensors"))
        model = ActModel.from_config(self.train_config(), mode="infer")
        self.assertEqual(model.act_config.camera_mapping, {"wrist": wrist})

    def test_external_camera_mapping_covers_each_trained_feature_once(self):
        path = self.root / "config.json"
        payload = json.loads(path.read_text())
        wrist, left = "observation.images.wrist", "observation.images.left"
        payload["input_features"][left] = payload["input_features"][wrist]
        path.write_text(json.dumps(payload))
        complete = self.train_config()
        complete.data.field_mapping.images = {"a": left, "b": wrist}
        self.assertEqual(ActConfig.from_config(complete, mode="train").camera_names, ("a", "b"))
        for mapping in (
            {"a": left},
            {"a": left, "b": left},
            {"a": left, "b": wrist, "c": left},
            {"a": "transfer_camera", "b": wrist},
        ):
            with self.subTest(mapping=mapping):
                cfg = self.train_config()
                cfg.data.field_mapping.images = mapping
                with self.assertRaisesRegex(
                    ValueError, "exactly once.*allow_artifact_codec_override"
                ):
                    ActModel.from_config(cfg, mode="train")
                cfg.model.allow_artifact_codec_override = True
                model = ActModel.from_config(cfg, mode="train")
                self.assertEqual(model.policy_spec.camera_names, tuple(mapping))

    def test_external_checkpoint_rejects_delta_even_with_explicit_stats(self):
        stats = self.save_standalone_stats()
        aloha = self.root.parent / "aloha"
        aloha.mkdir()
        torch.save(aloha_state_dict(self.core), aloha / "policy_best.ckpt")
        for path in (self.root, aloha):
            with self.subTest(path=path):
                cfg = tiny_config() if path == aloha else self.train_config()
                cfg.model.checkpoint = str(path)
                cfg.data.norm_stats_path = str(stats)
                cfg.data.transforms.action.update(type="delta", delta_mask=[True] * 7)
                with self.assertRaisesRegex(
                    ValueError, "absolute.*allow_artifact_codec_override=true"
                ):
                    ActModel.from_config(cfg, mode="train")
                cfg.model.allow_artifact_codec_override = True
                model = ActModel.from_config(cfg, mode="train")
                self.assertEqual(model.adapter.pipeline.action_transform.kind, "delta")

    def test_standalone_stats_keep_lerobot_arithmetic(self):
        path = self.save_standalone_stats()
        for stage in ("pre", "post"):
            (self.root / f"policy_{stage}processor.json").unlink()
            (self.root / f"{stage}.safetensors").unlink()
        cfg = self.train_config(f"data.norm_stats_path={path}")
        self.assertEqual(ActConfig.from_config(cfg, mode="infer").norm_convention, "lerobot")
        model = ActModel.from_config(cfg, mode="infer")
        self.assertEqual(model.act_config.norm_convention, "lerobot")
        state = np.full((1, 7), 1e-6, dtype=np.float32)
        expected = state / (self.std.numpy() + np.float32(1e-8))
        np.testing.assert_array_equal(model.adapter.pipeline._state(state).numpy(), expected)

    def test_bf16_inference_preserves_fp32_buffers_and_predictions(self):
        model = ActModel.from_config(self.train_config("model.precision=bf16"), mode="infer")
        for name, parameter in model.core_model.named_parameters():
            self.assertEqual(parameter.dtype, torch.bfloat16, name)
        for name, buffer in self.core.named_buffers():
            actual = model.core_model.get_buffer(name)
            self.assertEqual(actual.dtype, torch.float32, name)
            torch.testing.assert_close(actual, buffer, rtol=0, atol=0)
        reference = deepcopy(self.core).bfloat16()
        for name, buffer in self.core.named_buffers():
            parent, _, key = name.rpartition(".")
            setattr(reference.get_submodule(parent), key, buffer)
        observation = {
            "state": np.arange(7, dtype=np.float32),
            "images": {"wrist": np.full((64, 64, 3), 127, np.uint8)},
            "prompt": "move",
        }
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            encoded = model.adapter.encode_observation(observation)
            actions = reference.forward_infer(
                encoded["state"].bfloat16(), encoded["images"].bfloat16()
            )
            expected = model.adapter.decode_actions(actions, aux=encoded).actions
            actual = model.predict_action_chunk(observation, SamplingOptions()).actions
        np.testing.assert_array_equal(actual, expected)

    def test_identity_visual_normalization_ignores_measured_rgb_statistics(self):
        self.pre["observation.images.wrist.mean"] = torch.tensor([0.23, 0.47, 0.39])[:, None, None]
        self.pre["observation.images.wrist.std"] = torch.tensor([0.11, 0.17, 0.26])[:, None, None]
        save_file(self.pre, str(self.root / "pre.safetensors"))
        stats = load_act_checkpoint(ActCore(TINY), self.root)
        np.testing.assert_array_equal(stats["state"].std, self.std.numpy())
        model = ActModel.from_config(self.train_config(), mode="infer")
        rgb = np.full((64, 64, 3), 127, np.uint8)
        np.testing.assert_array_equal(model.adapter.pipeline._image(rgb), np.float32(127 / 255))

    def test_omitted_visual_mode_in_explicit_normalization_mapping_uses_identity(self):
        path = self.root / "config.json"
        source = json.loads(path.read_text())
        del source["normalization_mapping"]["VISUAL"]
        path.write_text(json.dumps(source))
        model = ActModel.from_config(self.train_config(), mode="infer")
        self.assertEqual(model.act_config.image_norm, "none")
        rgb = np.full((64, 64, 3), 127, np.uint8)
        np.testing.assert_array_equal(model.adapter.pipeline._image(rgb), np.float32(127 / 255))

    def test_imagenet_preprocessor_requires_verified_stats_for_every_camera(self):
        wrist, left = "observation.images.wrist", "observation.images.left"
        path = self.root / "config.json"
        source = json.loads(path.read_text())
        source["input_features"][left] = source["input_features"][wrist]
        source["normalization_mapping"]["VISUAL"] = "MEAN_STD"
        path.write_text(json.dumps(source))
        for stage in ("pre", "post"):
            path = self.root / f"policy_{stage}processor.json"
            payload = json.loads(path.read_text())
            step = payload["steps"][0]["config"]
            step["norm_map"] = source["normalization_mapping"]
            if stage == "pre":
                step["features"][left] = source["input_features"][left]
            path.write_text(json.dumps(payload))

        self.pre[f"{wrist}.mean"] = torch.tensor([0.485, 0.456, 0.406])
        self.pre[f"{wrist}.std"] = torch.tensor([0.229, 0.224, 0.225])
        save_file(self.pre, str(self.root / "pre.safetensors"))
        with self.assertRaisesRegex(ValueError, r"missing image:observation\.images\.left"):
            ActModel.from_config(self.train_config(), mode="infer")
        for stat in ("mean", "std"):
            self.pre[f"{left}.{stat}"] = self.pre[f"{wrist}.{stat}"].clone()
        save_file(self.pre, str(self.root / "pre.safetensors"))
        model = ActModel.from_config(self.train_config(), mode="infer")
        self.assertEqual(model.act_config.image_norm, "imagenet")

    def test_processor_rejects_excluded_state_and_unsupported_transforms(self):
        path = self.root / "policy_preprocessor.json"
        step = json.loads(path.read_text())["steps"][0]
        self.pre["observation.state.mean"] = torch.arange(1, 8).float()
        save_file(self.pre, str(self.root / "pre.safetensors"))
        for options, reason in (
            (
                {"normalize_observation_keys": ["observation.images.wrist"]},
                "normalize_observation_keys",
            ),
            ({"norm_map": {"ACTION": "MEAN_STD", "STATE": "IDENTITY"}}, "norm_map"),
            ({"norm_map": {"ACTION": "MIN_MAX", "STATE": "MEAN_STD"}}, "norm_map"),
            ({"eps": 1e-4}, "epsilon"),
            ({"new_transform": "quantile"}, "Unsupported LeRobot normalization"),
        ):
            with self.subTest(options=options):
                modified = {**step, "config": {**step["config"], **options}}
                path.write_text(json.dumps({"steps": [modified]}))
                with self.assertRaisesRegex(ValueError, reason):
                    ActModel.from_config(self.train_config(), mode="train")
        path.write_text(json.dumps({"steps": [step, {"registry_name": "clip_normalization"}]}))
        with self.assertRaisesRegex(ValueError, "Unsupported LeRobot processor step"):
            ActModel.from_config(self.train_config(), mode="train")
        step["config"]["normalize_observation_keys"] = ["observation.state"]
        path.write_text(
            json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "rename_observations_processor",
                            "config": {"rename_map": {}},
                        },
                        {"registry_name": "to_batch_processor"},
                        {
                            "registry_name": "device_processor",
                            "config": {"device": "cpu", "float_dtype": None},
                        },
                        step,
                    ]
                }
            )
        )
        model = ActModel.from_config(self.train_config(), mode="train")
        np.testing.assert_array_equal(model.adapter.pipeline.stats["state"].mean, np.arange(1, 8))

    def test_hub_snapshot_processor_symlinks_stay_inside_owning_blob_store(self):
        repo = self.root.parent / "models--test--act"
        snapshot = repo / "snapshots" / ("a" * 40)
        blobs = repo / "blobs"
        snapshot.parent.mkdir(parents=True)
        self.root.rename(snapshot)
        self.root = snapshot
        blobs.mkdir()
        for file in (snapshot / "policy_preprocessor.json", snapshot / "pre.safetensors"):
            name = hashlib.sha256(file.read_bytes()).hexdigest()
            file.rename(blobs / name)
            file.symlink_to(Path("../../blobs") / name)
        model = ActModel.from_config(self.train_config(), mode="infer")
        np.testing.assert_array_equal(model.adapter.pipeline.stats["state"].std, self.std.numpy())
        sidecar = snapshot / "pre.safetensors"
        other_blobs = repo.parent / "models--other--act" / "blobs"
        other_blobs.mkdir(parents=True)
        escaped = other_blobs / sidecar.resolve().name
        shutil.copyfile(sidecar, escaped)
        sidecar.unlink()
        sidecar.symlink_to(escaped)
        with self.assertRaisesRegex(ValueError, "escapes checkpoint directory"):
            ActModel.from_config(self.train_config(), mode="infer")

    def test_external_policy_from_infer_yaml_matches_raw_pixels_and_identity_normalization(self):
        cfg = load_config(
            ROOT / "examples/configs/infer/act.yaml",
            ["model.artifact=null", f"model.checkpoint={self.root}", "runtime.device=cpu"],
            expected_task="infer",
        )
        policy = load_policy(cfg)
        self.addCleanup(policy.close)
        policy.load()
        self.assertEqual(policy.spec.image_size, (64, 64))
        self.assertEqual(policy.spec.camera_names, ("wrist",))
        self.assertEqual(policy.create_session().options.execute_steps, 3)
        rgb = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        state = np.full(7, 1e-6, np.float32)
        obs = {"state": state, "images": {"wrist": rgb}, "prompt": "move"}
        pixels = torch.from_numpy(rgb).permute(2, 0, 1)[None, None].float() / 255
        encoded = policy.model.adapter.encode_observation(obs)
        torch.testing.assert_close(encoded["images"], pixels, atol=0, rtol=0)
        normalized = torch.from_numpy(state)[None] / (self.std + 1e-8)
        torch.testing.assert_close(encoded["state"], normalized, atol=0, rtol=0)
        with torch.no_grad():
            raw = self.core.forward_infer(normalized, pixels)
            expected = raw * self.std + self.pre["action.mean"]
        np.testing.assert_array_equal(policy.predict_chunk(obs).actions, expected.numpy())

    def test_visual_fields_respect_explicit_mapping_and_codec_overrides(self):
        for setting in ("model.image_norm=imagenet", "model.image_size=[480,640]"):
            with self.subTest(setting=setting):
                cfg = self.train_config(setting)
                with self.assertRaisesRegex(ValueError, "allow_artifact_codec_override=true"):
                    ActConfig.from_config(cfg, mode="train")
                cfg.model.allow_artifact_codec_override = True
                resolved = ActModel.from_config(cfg, mode="train").act_config
                if "image_norm" in setting:
                    self.assertEqual(resolved.image_norm, "imagenet")
                else:
                    self.assertEqual(resolved.image_size, (480, 640))
        cfg = self.train_config()
        cfg.data.field_mapping.images = {"base": "missing"}
        with self.assertRaisesRegex(ValueError, "declared VISUAL"):
            ActConfig.from_config(cfg, mode="train")
        config_path = self.root / "config.json"
        config = json.loads(config_path.read_text())
        config["normalization_mapping"]["VISUAL"] = "MEAN_STD"
        config_path.write_text(json.dumps(config))
        self.assertEqual(
            ActConfig.from_config(self.train_config(), mode="train").image_norm, "imagenet"
        )

    def save_imported_artifact(self):
        cfg = self.train_config()
        cfg.runtime.device = "cpu"
        cfg.train.resume_limit = 0
        model = ActModel.from_config(cfg, mode="train")
        artifact = ArtifactManager(self.root.parent / "run").save(
            model=model,
            runtime=LocalRuntime(cfg),
            config=cfg,
            optimizer=None,
            scheduler=None,
            step=1,
            metrics={},
        )
        return model, artifact

    def test_external_and_reloaded_artifact_use_lerobot_mean_std_arithmetic(self):
        model, artifact = self.save_imported_artifact()
        manifest = load_manifest(artifact)
        self.assertEqual(manifest["model"]["norm_convention"], "lerobot")
        self.assertEqual(
            load_config(artifact / "config_resolved.yaml").model.norm_convention, "lerobot"
        )
        core_json = json.loads((artifact / manifest["files"]["act_config"]).read_text())
        self.assertEqual(core_json["norm_convention"], "lerobot")
        policy = load_policy({"model": {"artifact": str(artifact)}, "runtime": {"device": "cpu"}})
        self.addCleanup(policy.close)
        state = np.full(7, 1e-6, np.float32)
        actions = np.full((3, 7), 1e-6, np.float32)
        frame = {
            "observation.state": state,
            "action": actions,
            "observation.images.wrist": np.zeros((64, 64, 3), dtype=np.uint8),
        }
        expected = (actions - self.pre["action.mean"].numpy()) / (
            self.std.numpy() + np.float32(1e-8)
        )
        for adapter in (model.adapter, policy.model.adapter):
            batch = adapter.encode_train_batch(frame)
            np.testing.assert_array_equal(batch["actions"][0], expected)
            decoded = adapter.decode_actions(
                batch["actions"], aux={"raw_state": state[None]}
            ).actions
            np.testing.assert_array_equal(
                decoded[0], expected * self.std.numpy() + self.pre["action.mean"].numpy()
            )
            self.assertAlmostEqual(decoded[0, 0, 0], 5e-7, places=12)

    def test_imported_session_cadence_survives_artifact_export_and_caller_overrides(self):
        path = self.root / "config.json"
        source = json.loads(path.read_text())
        del source["action_horizon"]
        source.update(chunk_size=100, n_action_steps=1, temporal_ensemble_coeff=0.01)
        path.write_text(json.dumps(source))
        weights = self.root / "model.safetensors"
        weights.unlink()
        save_file(ActCore(replace(TINY, action_horizon=100)).state_dict(), str(weights))

        cfg = load_config(
            ROOT / "examples/configs/infer/act.yaml",
            ["model.artifact=null", f"model.checkpoint={self.root}", "runtime.device=cpu"],
        )
        policy = load_policy(cfg)
        self.addCleanup(policy.close)
        options = policy.resolve_session_options()
        self.assertEqual(policy.spec.action_horizon, 100)
        self.assertEqual((options.execute_steps, options.temporal_ensemble_coeff), (1, 0.01))

        opt_out = load_config(
            ROOT / "examples/configs/infer/act.yaml",
            [
                "model.artifact=null", f"model.checkpoint={self.root}", "runtime.device=cpu",
                "inference.execute_steps=1", "inference.temporal_ensemble_coeff=null",
            ],
        )
        disabled = load_policy(opt_out)
        self.addCleanup(disabled.close)
        options = disabled.create_session().options
        self.assertEqual((options.execute_steps, options.temporal_ensemble_coeff), (1, None))

        _, artifact = self.save_imported_artifact()
        saved = load_config(artifact / "config_resolved.yaml").inference
        self.assertEqual((saved.execute_steps, saved.temporal_ensemble_coeff), (1, 0.01))
        for inference, expected in (
            ({}, (1, 0.01)),
            ({"temporal_ensemble_coeff": None}, (1, None)),
            ({"temporal_ensemble_coeff": 0.03}, (1, 0.03)),
            ({"execute_steps": 4}, (4, None)),
        ):
            with self.subTest(inference=inference):
                restored = load_policy(
                    {
                        "model": {"artifact": str(artifact)},
                        "runtime": {"device": "cpu"},
                        "inference": inference,
                    }
                )
                self.addCleanup(restored.close)
                options = restored.create_session().options
                self.assertEqual((options.execute_steps, options.temporal_ensemble_coeff), expected)

    def test_checkpoint_can_supply_either_session_default_independently(self):
        path = self.root / "config.json"
        source = json.loads(path.read_text())
        for setting, expected in (
            ({"n_action_steps": 2}, (2, None)),
            ({"temporal_ensemble_coeff": 0.01}, (1, 0.01)),
        ):
            with self.subTest(setting=setting):
                path.write_text(json.dumps({**source, **setting}))
                cfg = self.train_config()
                ActConfig.from_config(cfg, mode="train")
                self.assertEqual(
                    (cfg.inference.execute_steps, cfg.inference.get("temporal_ensemble_coeff")),
                    expected,
                )

    def test_processor_stats_conflict_with_explicit_finetuning_stats(self):
        supplied = {
            "state": NormStats(np.zeros(7), self.std.numpy()),
            "actions": NormStats(np.arange(7), self.std.numpy()),
        }
        path = save_norm_stats(self.root / "stats.json", supplied)
        cfg = self.train_config(f"data.norm_stats_path={path}")
        ActModel.from_config(cfg, mode="train")
        wrong_std = self.std.numpy().copy()
        wrong_std[0] = 1e-6
        save_norm_stats(path, {**supplied, "state": replace(supplied["state"], std=wrong_std)})
        with self.assertRaisesRegex(ValueError, r"state\.std.*allow_artifact_codec_override=true"):
            ActModel.from_config(self.train_config(f"data.norm_stats_path={path}"), mode="train")
        supplied["state"] = replace(supplied["state"], mean=np.ones(7))
        save_norm_stats(path, supplied)
        cfg = self.train_config(f"data.norm_stats_path={path}")
        with self.assertRaisesRegex(ValueError, "allow_artifact_codec_override=true"):
            ActModel.from_config(cfg, mode="train")
        cfg.model.allow_artifact_codec_override = True
        model = ActModel.from_config(cfg, mode="train")
        np.testing.assert_array_equal(model.adapter.pipeline.stats["state"].mean, np.ones(7))

    def test_zscore_override_compares_constant_channel_mean_in_normalized_units(self):
        self.pre["observation.state.std"][0] = 0
        save_file(self.pre, str(self.root / "pre.safetensors"))
        path = self.save_standalone_stats()
        supplied = load_norm_stats(path)
        supplied["state"] = replace(supplied["state"], q01=-np.ones(7), q99=np.ones(7))
        save_norm_stats(path, supplied)
        cfg = self.train_config(f"data.norm_stats_path={path}")
        ActModel.from_config(cfg, mode="train")
        supplied["state"].mean[0] += 8e-8
        save_norm_stats(path, supplied)
        with self.assertRaisesRegex(ValueError, r"state\.mean.*allow_artifact_codec_override=true"):
            ActModel.from_config(self.train_config(f"data.norm_stats_path={path}"), mode="train")

    def test_lerobot_quantile_finetuning_requires_codec_override_before_selecting_stats(self):
        for options in ([], [f"data.norm_stats_path={self.root / 'unused.json'}"]):
            with self.subTest(options=options):
                cfg = self.train_config("data.normalization=quantile", *options)
                with self.assertRaisesRegex(
                    ValueError, "zscore.*allow_artifact_codec_override=true"
                ):
                    ActModel.from_config(cfg, mode="train")
        cfg = self.train_config(
            "data.normalization=quantile", "model.allow_artifact_codec_override=true"
        )
        model = ActModel.from_config(cfg, mode="train")
        self.assertIsNone(model.adapter.pipeline.stats)

    def test_processor_rejects_missing_inconsistent_or_escaped_files(self):
        path = self.root / "policy_preprocessor.json"
        escaped = self.root.parent / "outside.safetensors"
        shutil.copyfile(self.root / "pre.safetensors", escaped)
        (self.root / "link.safetensors").symlink_to(escaped)
        original = json.loads(path.read_text())
        for name in (
            "../outside.safetensors",
            str(escaped),
            "link.safetensors",
            "missing.safetensors",
            "pre.pt",
        ):
            with self.subTest(file=name):
                step = {**original["steps"][0], "state_file": name}
                path.write_text(json.dumps({"steps": [step]}))
                with self.assertRaisesRegex(ValueError, "processor"):
                    ActModel.from_config(self.train_config(), mode="train")
        path.write_text("invalid JSON")
        with self.assertRaisesRegex(ValueError, "processor JSON"):
            ActModel.from_config(self.train_config(), mode="train")
        path.write_text(json.dumps(original))
        (self.root / "pre.safetensors").write_bytes(b"invalid safetensors")
        with self.assertRaisesRegex(ValueError, "processor safetensors"):
            ActModel.from_config(self.train_config(), mode="train")
        for key in ("observation.state.std", "observation.images.wrist.std", "action.mean"):
            with self.subTest(buffer=key):
                invalid = self.pre.copy()
                if key == "observation.images.wrist.std":
                    invalid[key] = -invalid[key]
                elif key.endswith("std"):
                    del invalid[key]
                else:
                    invalid[key] = invalid[key] + 1
                save_file(invalid, str(self.root / "pre.safetensors"))
                with self.assertRaisesRegex(ValueError, "Incomplete|negative std|Conflicting"):
                    ActModel.from_config(self.train_config(), mode="train")
        save_file(self.pre, str(self.root / "pre.safetensors"))
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing LeRobot processor"):
            ActModel.from_config(self.train_config(), mode="train")

    def test_processor_requires_matching_action_statistics_in_both_stages(self):
        pre_path = self.root / "policy_preprocessor.json"
        config = json.loads(pre_path.read_text())
        del config["steps"][0]["config"]["features"]["action"]
        pre_path.write_text(json.dumps(config))
        pre = {k: v for k, v in self.pre.items() if not k.startswith("action.")}
        post = {"action.mean": torch.full((7,), 10.0), "action.std": torch.full((7,), 2.0)}
        save_file(post, str(self.root / "post.safetensors"))
        for extra in ({}, {"command.mean": post["action.mean"], "command.std": post["action.std"]}):
            save_file({**pre, **extra}, str(self.root / "pre.safetensors"))
            cfg = self.train_config("data.field_mapping.action=command")
            with (
                self.subTest(keys=list(extra)),
                self.assertRaisesRegex(ValueError, "missing actions"),
            ):
                ActModel.from_config(cfg, mode="train")
        save_file(self.pre, str(self.root / "pre.safetensors"))
        with self.assertRaisesRegex(ValueError, r"Conflicting .* for actions\."):
            ActModel.from_config(self.train_config(), mode="train")

    def test_processor_requires_exact_source_state_with_a_mapped_dataset_column(self):
        override = "data.field_mapping.state=joint_pos"
        canonical = "observation.state"
        pre_path = self.root / "policy_preprocessor.json"
        processor = json.loads(pre_path.read_text())
        step = processor["steps"][0]["config"]
        features = step["features"]
        tensors = self.pre.copy()
        for kind in ("mean", "std"):
            tensors[f"joint_pos.{kind}"] = tensors.pop(f"{canonical}.{kind}")
        save_file(tensors, str(self.root / "pre.safetensors"))
        renamed = {key: val for key, val in features.items() if key != canonical}
        renamed["joint_pos"] = features[canonical]
        for declaration in (features, None, renamed, {**renamed, canonical: features[canonical]}):
            with self.subTest(declaration=declaration):
                if declaration is None:
                    step.pop("features")
                else:
                    step["features"] = declaration
                pre_path.write_text(json.dumps(processor))
                with self.assertRaisesRegex(ValueError, r"observation\.state"):
                    ActModel.from_config(self.train_config(override), mode="train")

        # Unrelated dataset statistics can coexist with the exact checkpoint statistics.
        tensors.update(self.pre)
        tensors["joint_pos.mean"] = torch.full((7,), 50.0)
        tensors["joint_pos.std"] = torch.full((7,), 2.0)
        save_file(tensors, str(self.root / "pre.safetensors"))
        path = self.root / "config.json"
        config = json.loads(path.read_text())
        config["input_features"]["joint_pos"] = {"type": "ENV", "shape": [18]}
        path.write_text(json.dumps(config))
        model = ActModel.from_config(self.train_config(override), mode="train")
        self.assertEqual(model.adapter.pipeline.state_key, "joint_pos")
        np.testing.assert_array_equal(model.adapter.pipeline.stats["state"].mean, np.zeros(7))

    def test_processor_accepts_custom_source_state_with_an_independent_dataset_key(self):
        for filename in ("config.json", "policy_preprocessor.json"):
            path = self.root / filename
            doc = json.loads(path.read_text())
            features = (
                doc["input_features"] if filename == "config.json"
                else doc["steps"][0]["config"]["features"]
            )
            features["sensors.position"] = features.pop("observation.state")
            path.write_text(json.dumps(doc))
        for kind in ("mean", "std"):
            self.pre[f"sensors.position.{kind}"] = self.pre.pop(f"observation.state.{kind}")
        save_file(self.pre, str(self.root / "pre.safetensors"))
        cfg = self.train_config("data.field_mapping.state=local")
        model = ActModel.from_config(cfg, mode="train")
        self.assertEqual(model.adapter.pipeline.state_key, "local")
        np.testing.assert_array_equal(model.adapter.pipeline.stats["state"].std, self.std.numpy())

    def test_public_loader_validates_cameras_from_policy_and_processor_declarations(self):
        front, wrist = "front", "observation.images.wrist"
        path = self.root / "config.json"
        payload = json.loads(path.read_text())
        visual = payload["input_features"].pop(wrist)
        payload["input_features"][front] = visual
        payload["normalization_mapping"]["VISUAL"] = "MEAN_STD"
        path.write_text(json.dumps(payload))
        for stage in ("pre", "post"):
            step_path = self.root / f"policy_{stage}processor.json"
            doc = json.loads(step_path.read_text())
            step = doc["steps"][0]["config"]
            step["norm_map"] = payload["normalization_mapping"]
            if stage == "pre":
                step["features"][front] = step["features"].pop(wrist)
            step_path.write_text(json.dumps(doc))
        for kind in ("mean", "std"):
            self.pre[f"{front}.{kind}"] = self.pre.pop(f"{wrist}.{kind}")
        save_file(self.pre, str(self.root / "pre.safetensors"))
        pre_path = self.root / "policy_preprocessor.json"
        pre = json.loads(pre_path.read_text())
        step_config = pre["steps"][0]["config"]
        declared = step_config["features"]
        core = ActCore(TINY)
        for source in ("both", "policy", "processor"):
            with self.subTest(camera_source=source):
                if source == "processor":
                    path.unlink()
                if source == "policy":
                    del step_config["features"]
                else:
                    step_config["features"] = declared
                pre_path.write_text(json.dumps(pre))
                with self.assertRaisesRegex(ValueError, "image:front.*image_norm=imagenet"):
                    load_act_checkpoint(core, self.root)
        self.pre["front.mean"] = torch.tensor([0.485, 0.456, 0.406])
        self.pre["front.std"] = torch.tensor([0.229, 0.224, 0.225])
        save_file(self.pre, str(self.root / "pre.safetensors"))
        stats = load_act_checkpoint(core, self.root)
        np.testing.assert_array_equal(stats["state"].std, self.std.numpy())

        # Processor-only names still identify the source codec when the recipe supplies geometry.
        for feature in declared.values():
            feature.pop("shape", None)
        pre_path.write_text(json.dumps(pre))
        cfg = tiny_config()
        cfg.model.checkpoint = str(self.root)
        cfg.data.field_mapping.images = {"public": "front"}
        model = ActModel.from_config(cfg, mode="infer")
        self.assertEqual(model.act_config.image_size, (32, 32))
        self.assertEqual(model.policy_spec.camera_names, ("public",))

    def test_active_visual_processor_requires_declared_source_cameras(self):
        (self.root / "config.json").unlink()
        for stage in ("pre", "post"):
            path = self.root / f"policy_{stage}processor.json"
            doc = json.loads(path.read_text())
            config = doc["steps"][0]["config"]
            config["norm_map"]["VISUAL"] = "MEAN_STD"
            config["features"].pop("observation.images.wrist", None)
            path.write_text(json.dumps(doc))
        for mapping in (None, {"wrist": "observation.images.wrist"}):
            with self.subTest(mapping=mapping), self.assertRaisesRegex(
                ValueError, "declared VISUAL"
            ):
                load_act_checkpoint(self.core, self.root, camera_mapping=mapping)

    def test_source_feature_roles_determine_dimensions_before_destination_mapping(self):
        path = self.root / "config.json"
        payload = json.loads(path.read_text())
        del payload["state_dim"], payload["action_dim"]
        payload["input_features"].pop("observation.state")
        payload["input_features"].update({
            "sensors.position": {"type": "STATE", "shape": [2]},
            "local": {"type": "ENV", "shape": [12]},
        })
        payload["output_features"] = {
            "controls": {"type": "ACTION", "shape": [3]},
            "action": {"shape": [18]},
        }
        path.write_text(json.dumps(payload))
        for stage in ("pre", "post"):
            (self.root / f"policy_{stage}processor.json").unlink()
            (self.root / f"{stage}.safetensors").unlink()
        cfg = self.train_config("data.field_mapping.state=local")
        resolved = ActConfig.from_config(cfg, mode="train")
        self.assertEqual((resolved.state_dim, resolved.action_dim), (2, 3))
        self.assertEqual(cfg.data.field_mapping.state, "local")


def write_episode(root, *, state_key="joints", action_key="command", action_offset=0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta, data = root / "meta", root / "data/chunk-000"
    meta.mkdir(parents=True)
    data.mkdir(parents=True)
    info = {"codebase_version": "v2.1", "fps": 10, "features": {"rgb": {"dtype": "image"}}}
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 4}) + "\n")
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "move"}) + "\n")
    rgb = np.arange(16 * 32 * 3, dtype=np.uint8).reshape(16, 32, 3)
    png = io.BytesIO()
    Image.fromarray(rgb).save(png, format="PNG")
    states = np.arange(4 * 7, dtype=np.float32).reshape(4, 7)
    rows = {
        "episode_index": [0] * 4,
        "frame_index": list(range(4)),
        "task_index": [0] * 4,
        "timestamp": [0, 0.1, 0.2, 0.3],
        state_key: pa.array(list(states), type=pa.list_(pa.float32(), 7)),
        action_key: pa.array(list(2 * states + 1 + action_offset), type=pa.list_(pa.float32(), 7)),
        "rgb": pa.array(
            [{"bytes": png.getvalue(), "path": None}] * 4,
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        ),
    }
    pq.write_table(pa.table(rows), data / "episode_000000.parquet")
    return {"state": states[0], "images": {"front": rgb}, "prompt": "move"}


class ActArtifactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import datasets

        fixture = tempfile.TemporaryDirectory()
        cls.addClassCleanup(fixture.cleanup)
        cls.root = Path(fixture.name).resolve()
        dataset = cls.root / "dataset"
        cfg = tiny_config()
        cfg.exp.output_dir = str(cls.root / "runs")
        cfg.model.update(
            replace_final_stride_with_dilation=True,
            kl_weight=1.5,
            image_resize_mode="resize_with_pad",
            image_norm="none",
        )
        cfg.data.update(path=str(dataset), batch_size=2, num_workers=0, normalization="quantile")
        cfg.data.field_mapping.update(state="joints", action="command")
        cfg.data.transforms.action.update(type="delta", delta_mask=[True, False] * 3 + [True])
        cfg.train.update(max_steps=1, save_every=1, resume_limit=1, gradient_checkpointing=True)
        cfg.scheduler.warmup_steps = 0
        cfg.tracking.tensorboard.enabled = False
        cls.resume_recipe = clone_config(cfg)
        trainer = BCTrainer(cfg)
        with (
            patch.object(datasets.config, "HF_DATASETS_CACHE", cls.root / "hf-cache"),
            patch.object(trainer.artifacts, "save", wraps=trainer.artifacts.save) as saved,
        ):
            cls.observation = write_episode(dataset)
            cls.result = trainer.run()
        # Evaluate the actual optimized parameters retained by the trainer's save call.
        trained = saved.call_args.kwargs["model"].eval()
        with torch.no_grad():
            encoded = trained.adapter.encode_observation(cls.observation)
            raw = trained.core_model.forward_infer(encoded["state"], encoded["images"])
            cls.expected = trained.adapter.decode_actions(raw, aux=encoded).actions
        cls.training_config = cfg
        cls.pointer = Path(cls.result.run_dir) / "checkpoints/latest.txt"
        # Prove the deployment carries the training statistics into a fresh policy.
        Path(cfg.data.norm_stats_path).unlink()

    def load_policy(self, *overrides):
        cfg = load_config(
            ROOT / "examples/configs/infer/act.yaml",
            [
                f"model.artifact={self.pointer}",
                "runtime.device=cpu",
                "inference.execute_steps=2",
                *overrides,
            ],
            expected_task="infer",
        )
        policy = InferencePolicy(cfg)
        self.addCleanup(policy.close)
        return policy

    def test_one_bc_update_exports_a_reloadable_v2_artifact(self):
        self.assertEqual(self.result.global_step, 1)
        self.assertTrue(math.isfinite(self.result.metrics["loss"]))
        resolved = resolve_model_path(self.pointer)
        self.assertEqual(resolved.artifact_dir, Path(self.result.checkpoint))
        manifest = load_manifest(resolved.artifact_dir)
        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(manifest["model"]["target"], self.training_config.model.target)
        self.assertEqual(
            resolved.torch_checkpoint, resolved.artifact_dir / manifest["files"]["weights"]
        )
        self.assertEqual(
            resolved.norm_stats, resolved.artifact_dir / manifest["files"]["norm_stats"]
        )
        policy = self.load_policy()
        self.assertIsInstance(policy.model, ActModel)
        self.assertEqual(policy.spec.camera_names, ("front",))
        actual = policy.predict_chunk(self.observation).actions
        self.assertEqual(actual.shape, (1, 3, 7))
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_array_equal(actual, self.expected)

    def test_public_loader_checks_deployed_architecture_through_latest_pointer(self):
        target = ActCore(replace(TINY, replace_final_stride_with_dilation=True, nheads=2))
        with self.assertRaisesRegex(ValueError, "nheads"):
            load_act_checkpoint(target, self.pointer)

    def test_converter_arrow_camera_is_decoded_by_the_training_source(self):
        import datasets

        with patch.object(datasets.config, "HF_DATASETS_CACHE", self.root / "hf-cache"):
            source = build_source(self.resume_recipe.data, TINY.action_horizon)
            np.testing.assert_array_equal(source[0]["rgb"], self.observation["images"]["front"])

    def test_export_uses_only_in_memory_stats_after_the_external_file_changes(self):
        cfg = clone_config(self.resume_recipe)
        stats = load_norm_stats(resolve_model_path(self.pointer).norm_stats)
        path = save_norm_stats(self.root / "export-input.json", stats)
        cfg.data.norm_stats_path = str(path)
        cfg.train.resume_limit = 0
        model = ActModel.from_config(cfg, mode="train")
        changed = replace(stats["state"], q01=stats["state"].q01 - 1)
        save_norm_stats(path, {**stats, "state": changed})
        manager = ArtifactManager(self.root / "export-test")
        with patch("dobot_nexus.core.artifacts.shutil.copy2", wraps=shutil.copy2) as copy:
            artifact = manager.save(
                model=model,
                runtime=LocalRuntime(cfg),
                config=cfg,
                optimizer=None,
                scheduler=None,
                step=1,
                metrics={},
            )
        self.assertNotIn(path, [call.args[0] for call in copy.call_args_list])
        files = load_manifest(artifact)["files"]
        self.assertNotIn("data.norm_stats_path", files.get("model_assets", {}))
        self.assertEqual(files["norm_stats"], "deployment/assets/norm_stats.json")
        bundled = resolve_model_path(artifact).norm_stats
        self.assertEqual(bundled, artifact / files["norm_stats"])
        self.assertEqual(list(bundled.parent.iterdir()), [bundled])
        path.unlink()
        policy = load_policy({"model": {"artifact": str(artifact)}, "runtime": {"device": "cpu"}})
        self.addCleanup(policy.close)
        self.assertEqual(policy.model.adapter.pipeline.norm_stats_path, bundled)
        np.testing.assert_array_equal(
            policy.model.adapter.pipeline.stats["state"].q01, stats["state"].q01
        )
        self.assertTrue(np.isfinite(policy.predict_chunk(self.observation).actions).all())

    def test_resume_second_bc_step_preserves_stats_fingerprint_without_original_cache(self):
        self.assert_second_bc_step_resumes(self.resume_recipe, self.result)

    def test_resume_uses_bundled_stats_after_an_opted_in_external_file_changes(self):
        import datasets

        recipe = clone_config(self.resume_recipe)
        recipe.exp.output_dir = str(self.root / "override-run")
        recipe.model.allow_artifact_codec_override = True
        stats = load_norm_stats(resolve_model_path(self.pointer).norm_stats)
        path = save_norm_stats(self.root / "resume-input.json", stats)
        recipe.data.norm_stats_path = str(path)
        with patch.object(datasets.config, "HF_DATASETS_CACHE", self.root / "hf-cache"):
            first = BCTrainer(clone_config(recipe)).run()
            bundled = resolve_model_path(first.checkpoint).norm_stats
            changed = replace(stats["actions"], q99=stats["actions"].q99 + 500)
            save_norm_stats(path, {**stats, "actions": changed})
            cfg = clone_config(recipe)
            cfg.train.update(
                max_steps=2, resume_from=first.checkpoint, trust_resume_checkpoint=True
            )
            trainer = BCTrainer(cfg)
            with patch.object(trainer.artifacts, "save", wraps=trainer.artifacts.save) as saved:
                second = trainer.run()
        self.assertEqual(second.global_step, 2)
        pipeline = saved.call_args.kwargs["model"].adapter.pipeline
        self.assertEqual(pipeline.norm_stats_path, bundled)
        np.testing.assert_array_equal(pipeline.stats["actions"].q99, stats["actions"].q99)
        saved_stats = resolve_model_path(second.checkpoint).norm_stats
        np.testing.assert_array_equal(
            load_norm_stats(saved_stats)["actions"].q99, stats["actions"].q99
        )
        before = load_config(Path(first.checkpoint) / "config_resolved.yaml")
        after = load_config(Path(second.checkpoint) / "config_resolved.yaml")
        self.assertEqual(before.data.norm_stats_path, str(path))
        self.assertEqual(after.data.norm_stats_path, str(path))
        self.assertEqual(resume_fingerprint(before), resume_fingerprint(after))

    def test_resume_second_bc_step_with_omitted_default_fields_and_action_transform(self):
        import datasets

        recipe = clone_config(self.resume_recipe)
        del recipe.data.field_mapping["state"]
        del recipe.data.field_mapping["action"]
        del recipe.data["transforms"]
        dataset = self.root / "default-fields"
        recipe.data.path = str(dataset)
        recipe.exp.output_dir = str(self.root / "implicit")
        write_episode(dataset, state_key="observation.state", action_key="action")
        with patch.object(datasets.config, "HF_DATASETS_CACHE", self.root / "hf-cache"):
            result = BCTrainer(clone_config(recipe)).run()
        first = load_config(Path(result.checkpoint) / "config_resolved.yaml")
        self.assertNotIn("state", first.data.field_mapping)
        self.assertNotIn("action", first.data.field_mapping)
        self.assertNotIn("transforms", first.data)
        Path(first.data.norm_stats_path).unlink()
        self.assert_second_bc_step_resumes(recipe, result)

    def test_exact_resume_reopens_pinned_hub_samples_after_branch_advances(self):
        base = self.root / "hub-resume"
        snapshots = base / "hub/datasets--org--act/snapshots"
        first, second = "a" * 40, "b" * 40
        write_episode(snapshots / first)
        write_episode(snapshots / second, action_offset=100)
        main = first
        revisions = []

        def info(repo_id, filename, *, repo_type, revision):
            revisions.append(revision)
            return str(snapshots / (main if revision == "main" else revision) / filename)

        recipe = clone_config(self.resume_recipe)
        recipe.exp.output_dir = str(base / "runs")
        recipe.data.path = "org/act"
        with (
            patch("huggingface_hub.hf_hub_download", side_effect=info),
            patch("huggingface_hub.snapshot_download",
                  side_effect=lambda **kw: str(snapshots / kw["revision"])),
        ):
            run = BCTrainer(clone_config(recipe)).run()
            saved = load_config(Path(run.checkpoint) / "config_resolved.yaml")
            self.assertEqual(saved.data.revision, first)
            main = second
            advanced = build_source(recipe.data, TINY.action_horizon)
            self.assertEqual(advanced.resolved_revision, second)
            self.assertEqual(advanced[0]["command"][0, 0], 101)
            revisions.clear()
            resumed = clone_config(recipe)
            resumed.train.update(max_steps=2, resume_from=run.checkpoint,
                                 trust_resume_checkpoint=True)
            trainer = BCTrainer(resumed)
            with patch.object(trainer.artifacts, "save", wraps=trainer.artifacts.save) as save:
                result = trainer.run()
            self.assertEqual(result.global_step, 2)
            self.assertEqual(revisions, [first])
            again = load_config(Path(result.checkpoint) / "config_resolved.yaml")
            self.assertEqual(resume_fingerprint(again), resume_fingerprint(saved))
            model = save.call_args.kwargs["model"]
            original = model.build_train_dataloader(again).dataset.source
            self.assertEqual(original.resolved_revision, first)
            self.assertEqual(original[0]["command"][0, 0], 1)

    def test_unverified_offline_hub_training_cannot_exact_resume(self):
        import os

        base = self.root / "unpinned-resume"
        native = base / "native"
        recipe = clone_config(self.resume_recipe)
        recipe.exp.output_dir = str(base / "runs")
        shadow = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(shadow.cleanup)
        recipe.data.path = str(Path(shadow.name) / "offline-act")
        write_episode(native / recipe.data.path)
        with (
            patch.dict(os.environ, HF_LEROBOT_HOME=str(native)),
            patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot", return_value=None),
        ):
            run = BCTrainer(clone_config(recipe)).run()
        saved = load_config(Path(run.checkpoint) / "config_resolved.yaml")
        self.assertIsNone(saved.data.revision)
        self.assertEqual(load_manifest(run.checkpoint)["model"]["data_source"], "hub")
        self.assertEqual(load_manifest(self.result.checkpoint)["model"]["data_source"], "local")
        write_episode(Path(recipe.data.path))
        recipe.train.update(max_steps=2, resume_from=run.checkpoint, trust_resume_checkpoint=True)
        with (
            patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot") as lookup,
            self.assertRaisesRegex(ValueError, "Cannot exact-resume.*pinned data.revision"),
        ):
            BCTrainer(recipe).run()
        lookup.assert_not_called()

    def assert_second_bc_step_resumes(self, recipe, first_result):
        import datasets

        first = load_config(Path(first_result.checkpoint) / "config_resolved.yaml")
        self.assertFalse(Path(first.data.norm_stats_path).exists())
        cfg = clone_config(recipe)
        cfg.exp.output_dir = str(Path(recipe.exp.output_dir) / "resumed")
        cfg.train.update(
            max_steps=2, resume_from=first_result.checkpoint, trust_resume_checkpoint=True
        )
        with patch.object(datasets.config, "HF_DATASETS_CACHE", self.root / "hf-cache"):
            result = BCTrainer(cfg).run()
        self.assertEqual(result.global_step, 2)
        self.assertTrue(math.isfinite(result.metrics["loss"]))
        second = load_config(Path(result.checkpoint) / "config_resolved.yaml")
        self.assertEqual(second.data.norm_stats_path, first.data.norm_stats_path)
        self.assertEqual(second.data, first.data)
        self.assertEqual(resume_fingerprint(second), resume_fingerprint(first))
        self.assertFalse(Path(first.data.norm_stats_path).exists())

    def test_chunk_execution_temporal_ensemble_and_rtc_blend(self):
        policy = self.load_policy()
        first = self.expected
        next_obs = {**self.observation, "state": self.observation["state"] + 7}
        second = policy.predict_chunk(next_obs).actions
        session = policy.create_session()
        self.assertIsInstance(session, PolicySession)
        np.testing.assert_array_equal(session.act(self.observation), first[:, 0])
        self.assertEqual(session.remaining_steps, 1)
        np.testing.assert_array_equal(session.act(next_obs), first[:, 1])
        np.testing.assert_array_equal(session.act(next_obs), second[:, 0])

        ensemble = self.load_policy(
            "inference.execute_steps=1", "inference.temporal_ensemble_coeff=0.01"
        ).create_session()
        np.testing.assert_array_equal(ensemble.act(self.observation), first[:, 0])
        weight = math.exp(-0.01)
        expected = (first[:, 1] + weight * second[:, 0]) / (1 + weight)
        np.testing.assert_allclose(ensemble.act(next_obs), expected, rtol=2e-7, atol=1e-6)

        self.assertEqual(policy.rtc_modes, ("off", "blend"))
        rtc = RTCGuidanceOptions(
            mode="blend",
            prefix_actions=first,
            inference_delay=1,
            execution_horizon=2,
            prefix_schedule="linear",
        )
        blended = policy.predict_chunk(next_obs, SamplingOptions(rtc=rtc))
        self.assertEqual(blended.aux["rtc"]["mode"], "blend")
        np.testing.assert_array_equal(blended.actions[:, 0], first[:, 0])
        np.testing.assert_allclose(blended.actions[:, 1], (first[:, 1] + second[:, 1]) / 2)
        np.testing.assert_array_equal(blended.actions[:, 2], second[:, 2])

    def test_artifact_finetuning_checks_explicit_stats(self):
        trained = load_norm_stats(resolve_model_path(self.pointer).norm_stats)
        path = save_norm_stats(self.root / "transfer-stats.json", trained)
        options = [f"model.checkpoint={self.result.checkpoint}", f"data.norm_stats_path={path}"]
        cfg = load_config("act", options, expected_task="train")
        ActConfig.from_config(cfg, mode="train")
        trained["actions"] = replace(trained["actions"], mean=trained["actions"].mean + 1)
        save_norm_stats(path, trained)
        # Quantile normalization only uses q01 and q99.
        ActConfig.from_config(load_config("act", options, expected_task="train"), mode="train")
        trained["actions"] = replace(trained["actions"], q99=trained["actions"].q99 + 1)
        save_norm_stats(path, trained)
        cfg = load_config("act", options, expected_task="train")
        with self.assertRaisesRegex(ValueError, "allow_artifact_codec_override=true"):
            ActModel.from_config(cfg, mode="train")
        resume_cfg = load_config(
            "act",
            [f"train.resume_from={self.result.checkpoint}", f"data.norm_stats_path={path}"],
            expected_task="train",
        )
        resumed = ActConfig.from_config(resume_cfg, mode="train")
        self.assertEqual(resumed.resume_stats_path, resolve_model_path(self.pointer).norm_stats)
        self.assertEqual(resume_cfg.data.norm_stats_path, self.training_config.data.norm_stats_path)
        cfg.model.allow_artifact_codec_override = True
        model = ActModel.from_config(cfg, mode="train")
        np.testing.assert_array_equal(
            model.adapter.pipeline.stats["actions"].q99, trained["actions"].q99
        )

    def test_stock_template_inherits_trained_architecture_and_codec(self):
        cfg = load_config(
            "act", [f"model.checkpoint={self.result.checkpoint}"], expected_task="train"
        )
        resolved = ActConfig.from_config(cfg, mode="train")
        self.assertEqual(
            resolved.core_config(),
            replace(
                TINY,
                pretrained_backbone="imagenet",
                replace_final_stride_with_dilation=True,
                kl_weight=1.5,
            ),
        )
        self.assertEqual(resolved.image_size, (32, 32))
        self.assertEqual(resolved.image_resize_mode, "resize_with_pad")
        self.assertEqual(resolved.image_norm, "none")
        self.assertEqual(cfg.data.field_mapping, self.training_config.data.field_mapping)
        self.assertEqual(cfg.data.normalization, "quantile")
        self.assertEqual(cfg.data.transforms.action, self.training_config.data.transforms.action)
        self.assertEqual(
            Path(cfg.data.norm_stats_path), resolve_model_path(self.pointer).norm_stats
        )

    def test_changing_camera_membership_conflicts_with_the_saved_mapping(self):
        for change in ("add", "remove"):
            with self.subTest(change=change):
                cfg = load_config(
                    "act", [f"model.checkpoint={self.result.checkpoint}"], expected_task="train"
                )
                cameras = cfg.data.field_mapping.images
                if change == "add":
                    cameras["side"] = "observation.images.side"
                else:
                    del cameras["base"]
                with self.assertRaisesRegex(ValueError, r"data\.field_mapping\.images"):
                    ActConfig.from_config(cfg, mode="train")
                cfg.model.allow_artifact_codec_override = True
                resolved = ActConfig.from_config(cfg, mode="train")
                self.assertEqual(resolved.camera_names, tuple(cameras))

    def test_explicit_stock_values_in_recipes_require_transfer_opt_in(self):
        recipe = self.root / "transfer.yaml"
        for path, stock in (
            ("model.replace_final_stride_with_dilation", False),
            ("model.kl_weight", 10.0),
            ("model.dropout", 0.1),
            ("model.image_norm", "imagenet"),
            ("data.normalization", "zscore"),
            ("data.transforms.action.type", "absolute"),
            ("data.field_mapping.state", "observation.state"),
            ("data.field_mapping.action", "action"),
            ("data.field_mapping.images.base", "observation.images.top_camera"),
        ):
            with self.subTest(path=path):
                overlay = stock
                for key in reversed(path.split(".")):
                    overlay = {key: overlay}
                overlay.setdefault("model", {})["checkpoint"] = self.result.checkpoint
                save_config({"extends": str(train_template_path()), **overlay}, recipe)
                cfg = load_config(recipe)
                conflict = "data.field_mapping.images" if path.endswith(".base") else path
                if path == "model.replace_final_stride_with_dilation":
                    for allow in (False, True):
                        cfg.model.allow_artifact_codec_override = allow
                        with self.assertRaisesRegex(ValueError, "architecture mismatch.*" + path):
                            ActConfig.from_config(cfg, mode="train")
                    continue
                with self.assertRaisesRegex(
                    ValueError, rf"{conflict}.*allow_artifact_codec_override"
                ):
                    ActConfig.from_config(cfg, mode="train")
                cfg.model.allow_artifact_codec_override = True
                resolved = ActConfig.from_config(cfg, mode="train")
                if path.startswith("model."):
                    self.assertEqual(getattr(resolved, path.split(".")[1]), stock)
                else:
                    self.assertEqual(cfg.get_path(path), stock)
                if path.endswith(".base"):
                    self.assertEqual(resolved.camera_names, ("base", "left_wrist", "right_wrist"))


if __name__ == "__main__":
    unittest.main()
