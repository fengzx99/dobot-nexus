from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pickle
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from dobot_nexus.core.config import Config
from dobot_nexus.data import ActionTransform, NormStats, load_norm_stats
from dobot_nexus.data.lerobot.dataset import LeRobotSource, LocalLeRobotV21Dataset
from dobot_nexus.data.lerobot.norm_stats import (
    LeRobotNormStatsSpec,
    calculate_lerobot_norm_stats,
    calculate_norm_stats_from_episodes,
    resolve_or_compute_lerobot_norm_stats,
)
from dobot_nexus.models.pi05.data import Pi05Pipeline


def _spec(*, action_transform: str = "delta") -> LeRobotNormStatsSpec:
    return LeRobotNormStatsSpec(
        state_key="observation.state",
        action_key="action",
        state_dim=2,
        action_dim=2,
        action_horizon=2,
        action_transform=ActionTransform.create(
            action_transform,
            [True, False] if action_transform == "delta" else None,
            action_dim=2,
        ),
    )


class LocalLeRobotPaddingTest(unittest.TestCase):
    def test_padding_uses_episode_end_and_preserves_clamped_actions(self):
        reader = LocalLeRobotV21Dataset.__new__(LocalLeRobotV21Dataset)
        reader.action_key = "joint_command"
        reader.action_horizon = 3
        reader.episode_bounds = {0: (0, 1), 1: (1, 4), 2: (4, 5)}
        reader.image_keys = []
        reader.video_keys = []
        reader.hf_dataset = [{"episode_index": ep} for ep in [0, 1, 1, 1, 2]]
        actions = np.arange(5, dtype=np.float32)[:, None]
        reader.action_dataset = mock.MagicMock()
        reader.action_dataset.__getitem__.side_effect = lambda rows: {
            "joint_command": actions[rows]
        }

        last = reader[len(reader) - 1]
        for key in ("joint_command", "joint_command_is_pad"):
            np.testing.assert_array_equal(reader[-1][key], last[key])
        for index in (-len(reader) - 1, len(reader)):
            with self.assertRaises(IndexError):
                reader[index]

        for index, clamped, mask in (
            (1, [1, 2, 3], [False, False, False]),
            (2, [2, 3, 3], [False, False, True]),
            (3, [3, 3, 3], [False, True, True]),
        ):
            with self.subTest(index=index):
                item = reader[index]
                self.assertEqual(item["episode_index"], 1)
                np.testing.assert_array_equal(item["joint_command"], np.array(clamped)[:, None])
                self.assertEqual(item["joint_command"].dtype, np.float32)
                self.assertEqual(item["joint_command_is_pad"].dtype, np.bool_)
                np.testing.assert_array_equal(item["joint_command_is_pad"], mask)


class LeRobotNormStatsTest(unittest.TestCase):
    def test_action_chunks_tail_padding_and_delta_match_training_semantics(self) -> None:
        states = np.asarray([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]])
        actions = np.asarray([[1.0, 100.0], [3.0, 200.0], [6.0, 300.0]])
        stats = calculate_norm_stats_from_episodes(
            iter([(0, states, actions, np.arange(3))]),
            _spec(),
        )

        query = np.minimum(np.arange(3)[:, None] + np.arange(2), 2)
        expected_actions = actions[query].copy()
        expected_actions[..., 0] -= states[:, None, 0]
        flattened = expected_actions.reshape(-1, 2)
        np.testing.assert_allclose(stats["state"].mean, states.mean(axis=0))
        np.testing.assert_allclose(stats["state"].std, states.std(axis=0))
        np.testing.assert_allclose(stats["actions"].mean, flattened.mean(axis=0))
        np.testing.assert_allclose(stats["actions"].std, flattened.std(axis=0))

    def test_absolute_actions_do_not_subtract_state(self) -> None:
        states = np.asarray([[10.0, 20.0], [30.0, 40.0]])
        actions = np.asarray([[1.0, 2.0], [3.0, 4.0]])
        stats = calculate_norm_stats_from_episodes(
            iter([(0, states, actions, np.arange(2))]),
            _spec(action_transform="absolute"),
        )
        expected = actions[np.asarray([[0, 1], [1, 1]])].reshape(-1, 2)
        np.testing.assert_allclose(stats["actions"].mean, expected.mean(axis=0))
        np.testing.assert_allclose(stats["actions"].std, expected.std(axis=0))

    def test_non_contiguous_episode_frames_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "contiguous"):
            calculate_norm_stats_from_episodes(
                iter(
                    [
                        (
                            3,
                            np.zeros((2, 2)),
                            np.zeros((2, 2)),
                            np.asarray([0, 2]),
                        )
                    ]
                ),
                _spec(),
            )

    def test_stats_loader_accepts_wrapped_openpi_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "norm_stats.json"
            payload = {
                "norm_stats": {
                    "state": {"mean": [1.0], "std": [2.0], "q01": [0.0], "q99": [3.0]},
                    "actions": {"mean": [4.0], "std": [5.0]},
                }
            }
            path.write_text(json.dumps(payload), encoding="utf-8")
            stats = load_norm_stats(path)
        self.assertIsInstance(stats["state"], NormStats)
        self.assertEqual(stats["state"].q99.tolist(), [3.0])

    def test_pi05_pipeline_records_automatically_generated_stats(self) -> None:
        class FakeSource(torch.utils.data.Dataset):
            def __init__(self, root: Path) -> None:
                self.dataset_root = root
                self.detected_format_version = "v3.0"
                self.resolved_fps = 10

            def __len__(self) -> int:
                return 2

            def __getitem__(self, index: int) -> dict[str, object]:
                raise AssertionError(
                    f"DataLoader should not read index {index} during construction"
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generated = root / "cache" / "norm_stats.json"
            generated.parent.mkdir()
            generated.write_text(
                json.dumps(
                    {
                        "norm_stats": {
                            "state": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
                            "actions": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
                        }
                    }
                ),
                encoding="utf-8",
            )
            data = Config(
                {
                    "path": str(root / "dataset"),
                    "batch_size": 1,
                    "num_workers": 0,
                    "field_mapping": {
                        "images": {
                            "base": "base_image",
                            "left_wrist": "left_image",
                            "right_wrist": "right_image",
                        },
                        "state": "observation.state",
                        "action": "action",
                        "language": "task",
                    },
                    "transforms": {"action": {"type": "absolute"}},
                }
            )
            config = Config(
                {
                    "task": "train",
                    "data": data,
                    "exp": Config(
                        {
                            "name": "pi05_test",
                            "output_dir": str(root / "runs"),
                            "run_dir": str(root / "runs" / "pi05_test"),
                            "seed": 3,
                        }
                    ),
                    "model": Config({"backend": Config()}),
                }
            )
            model_config = mock.Mock(
                camera_mapping={
                    "base": "base_0_rgb",
                    "left_wrist": "left_wrist_0_rgb",
                    "right_wrist": "right_wrist_0_rgb",
                },
                max_token_len=8,
                state_dim=2,
                action_dim=2,
                action_horizon=2,
                model_action_dim=4,
            )
            with (
                mock.patch(
                    "dobot_nexus.models.pi05.data.pipeline.build_source",
                    return_value=FakeSource(root / "dataset"),
                ),
                mock.patch(
                    "dobot_nexus.models.pi05.data.pipeline.resolve_or_compute_lerobot_norm_stats",
                    return_value=generated,
                ) as resolve_stats,
            ):
                pipeline = Pi05Pipeline(config, model_config)
                _, resolved = pipeline.build_dataloader()

            self.assertEqual(config.data.norm_stats_path, str(generated.resolve()))
            self.assertEqual(resolved.norm_stats_path, str(generated.resolve()))
            self.assertEqual(
                resolve_stats.call_args.kwargs["cache_root"],
                (root / "runs" / "pi05_test" / "data").resolve(),
            )
            self.assertEqual(
                resolve_stats.call_args.kwargs["logger"].name,
                f"dobot_nexus.{config.exp.run_dir}",
            )
            request = resolve_stats.call_args.args[1]
            self.assertEqual(request.action_horizon, 2)
            self.assertEqual(request.action_transform.kind, "absolute")


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow is optional")
class LeRobotParquetNormStatsTest(unittest.TestCase):
    def _dataset(self, root: Path, version: str) -> Path:
        import pyarrow as pa
        import pyarrow.parquet as parquet

        dataset = root / f"lerobot_{version.replace('.', '_')}"
        (dataset / "meta").mkdir(parents=True)
        (dataset / "data" / "chunk-000").mkdir(parents=True)
        (dataset / "meta" / "info.json").write_text(
            json.dumps({"codebase_version": version, "fps": 10}),
            encoding="utf-8",
        )
        # Deliberately wrong raw LeRobot stats: transformed/chunked stats must win.
        (dataset / "meta" / "stats.json").write_text(
            json.dumps(
                {
                    "observation.state": {"mean": [999.0, 999.0], "std": [1.0, 1.0]},
                    "action": {"mean": [999.0, 999.0], "std": [1.0, 1.0]},
                }
            ),
            encoding="utf-8",
        )
        table = pa.table(
            {
                "observation.state": pa.array(
                    [[0.0, 10.0], [1.0, 20.0], [5.0, 50.0]],
                    type=pa.list_(pa.float64(), 2),
                ),
                "action": pa.array(
                    [[1.0, 100.0], [3.0, 200.0], [7.0, 700.0]],
                    type=pa.list_(pa.float64(), 2),
                ),
                "episode_index": pa.array([0, 0, 1], type=pa.int64()),
                "frame_index": pa.array([0, 1, 0], type=pa.int64()),
            }
        )
        parquet.write_table(table, dataset / "data" / "chunk-000" / "file-000.parquet")
        return dataset

    def test_v21_and_v3_parquet_have_identical_transformed_stats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            for version in ("v2.1", "v3.0"):
                with self.subTest(version=version):
                    dataset = self._dataset(Path(directory), version)
                    stats = calculate_lerobot_norm_stats(dataset, _spec())
                    np.testing.assert_allclose(stats["state"].mean, [2.0, 80.0 / 3.0])
                    np.testing.assert_allclose(stats["actions"].mean, [2.0, 350.0])
                    self.assertNotEqual(stats["actions"].mean.tolist(), [999.0, 999.0])

    def test_generated_cache_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = self._dataset(root, "v3.0")
            cache = root / "cache"
            first = resolve_or_compute_lerobot_norm_stats(dataset, _spec(), cache_root=cache)
            self.assertTrue(first.is_file())
            with mock.patch(
                "dobot_nexus.data.lerobot.norm_stats.calculate_lerobot_norm_stats",
                side_effect=AssertionError("cache miss"),
            ):
                second = resolve_or_compute_lerobot_norm_stats(
                    dataset, _spec(), cache_root=cache
                )
            self.assertEqual(first, second)

    def test_cache_key_changes_with_preprocessing_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = self._dataset(root, "v3.0")
            cache = root / "cache"
            absolute = _spec(action_transform="absolute")
            delta = _spec(action_transform="delta")
            absolute_path = resolve_or_compute_lerobot_norm_stats(
                dataset, absolute, cache_root=cache
            )
            delta_path = resolve_or_compute_lerobot_norm_stats(
                dataset, delta, cache_root=cache
            )
            self.assertNotEqual(absolute_path, delta_path)

    def test_meta_stats_is_not_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(Path(directory), "v2.1")
            (dataset / "meta" / "stats.json").unlink()
            stats = calculate_lerobot_norm_stats(dataset, _spec())
            np.testing.assert_allclose(stats["actions"].mean, [2.0, 350.0])


class LeRobotImageSourceTest(unittest.TestCase):
    @staticmethod
    def _hub_receipt(root, path, commit):
        content = path.read_bytes()
        etag = hashlib.sha256(content).hexdigest()
        if path.suffix == ".json":
            header = f"blob {len(content)}\0".encode()
            etag = '"' + hashlib.sha1(header + content).hexdigest() + '"'
        receipt = root / ".cache/huggingface/download" / (str(path.relative_to(root)) + ".metadata")
        receipt.parent.mkdir(exist_ok=True, parents=True)
        receipt.write_text(f"{commit}\n{etag}\n{path.stat().st_mtime}\n")
        return receipt

    def test_pinned_hub_id_takes_precedence_over_existing_relative_directory(self):
        from tests.test_inline_source import dataset

        with tempfile.TemporaryDirectory(dir=".") as tmp, tempfile.TemporaryDirectory() as cache:
            local = Path(tmp) / "robot"
            local.mkdir()
            revision = "a" * 40
            snapshot = Path(cache) / "snapshots" / revision
            snapshot.mkdir(parents=True)
            dataset(snapshot)
            options = dict(revision=revision, action_key="action", language_key=None,
                           action_horizon=1, format_version_name="auto", fps=None, tolerance_s=1e-4)
            with (
                mock.patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot",
                           return_value=snapshot) as resolve,
                mock.patch("huggingface_hub.snapshot_download", return_value=str(snapshot)),
            ):
                source = LeRobotSource(data_path=str(local), **options)
                self.assertEqual(source.dataset_root, snapshot.resolve())
                self.assertFalse(source.is_local)
                for invalid in (str(local.resolve()), "robot"):
                    with self.subTest(invalid=invalid), self.assertRaisesRegex(
                        ValueError, "data.revision.*Hub dataset ID"
                    ):
                        LeRobotSource(data_path=invalid, **options)
                resolve.assert_called_once_with(str(local), "auto", revision)

    def test_metadata_only_hub_snapshot_uses_verified_native_v21_before_upstream(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from PIL import Image

        from dobot_nexus.data.lerobot.hub import probe_native_cache, revision_cache_root
        from tests.test_inline_source import dataset

        with tempfile.TemporaryDirectory() as tmp:
            pin = "c" * 40
            home = Path(tmp) / "native"
            root = home / "org/robot"
            root.mkdir(parents=True)
            rows = dataset(root)
            frame = root / "frame.png"
            Image.new("RGB", (2, 2), (11, 22, 33)).save(frame)
            for row in rows:
                row["image"] = {"bytes": None, "path": frame.name}
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, root / "data/000.parquet")
            for file in list(root.rglob("*")):
                if file.is_file():
                    self._hub_receipt(root, file, pin)
            snapshot = Path(tmp) / "repo/snapshots" / pin
            (snapshot / "meta").mkdir(parents=True)
            shutil.copy(root / "meta/info.json", snapshot / "meta/info.json")
            with (
                mock.patch.dict(os.environ, HF_LEROBOT_HOME=str(home), HF_HUB_OFFLINE="1",
                                NEXUS_CACHE_DIR=str(Path(tmp) / "nexus")),
                mock.patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot",
                           side_effect=[snapshot, None]),
                mock.patch("huggingface_hub.snapshot_download") as download,
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module") as upstream,
            ):
                for requested in (None, pin):
                    source = LeRobotSource(data_path="org/robot", revision=requested,
                                           action_key="action", language_key=None, action_horizon=2,
                                           format_version_name="auto", fps=None, tolerance_s=1e-4)
                    view = revision_cache_root("org/robot", "v2.1", pin)
                    self.assertEqual(source.dataset_root, view)
                    original = frame.read_bytes()
                    Image.new("RGB", (2, 2), (99, 88, 77)).save(frame)
                    np.testing.assert_array_equal(source[0]["image"][0, 0], [11, 22, 33])
                    self.assertEqual(probe_native_cache("org/robot", pin, None), (None, None))
                    frame.write_bytes(original)
                    self.assertEqual(source.resolved_revision, pin)
                    np.testing.assert_array_equal(source[0]["action"][:, 0], [0, 1])
                download.assert_not_called()
                upstream.assert_not_called()
                (root / "alias").symlink_to(frame)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    probe_native_cache("org/robot", pin, None)

    def test_v3_images_use_contained_bytes_before_hf_can_open_paths(self):
        from datasets import Dataset, Features, Image, Value
        from PIL import Image as PILImage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            (root / "meta").mkdir(parents=True)
            (root / "meta/info.json").write_text(json.dumps({
                "codebase_version": "v3.0", "fps": 30, "features": {"plain": {"dtype": "image"}},
            }))
            PILImage.new("RGB", (2, 2), (4, 5, 6)).save(root / "ok.png")
            PILImage.new("RGB", (2, 2)).save(root.parent / "outside.png")
            paths = ("ok.png", "../outside.png", "https://invalid.example/frame.png")
            cells = [{"bytes": None, "path": path} for path in paths]
            table = Dataset.from_dict({"hf": cells, "plain": cells, "index": [0, 1, 2]},
                                      features=Features({"hf": Image(), "index": Value("int32"),
                                                         "plain": {"bytes": Value("binary"),
                                                                   "path": Value("string")}}))
            table.set_transform(lambda batch: {k: [torch.tensor(v) for v in values]
                                               for k, values in batch.items()})

            class Reader:
                hf_dataset = table

                def __getitem__(self, index):
                    return self.hf_dataset[index]

            with mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                            return_value=SimpleNamespace(LeRobotDataset=lambda **kw: Reader())):
                source = LeRobotSource(data_path=str(root), action_key="action", language_key=None,
                                       action_horizon=1, format_version_name="auto", fps=None,
                                       tolerance_s=1e-4)
                self.assertFalse(source.dataset.hf_dataset.features["hf"].decode)
                item = source[0]
                np.testing.assert_array_equal(item["hf"][0, 0], [4, 5, 6])
                np.testing.assert_array_equal(item["plain"], item["hf"])
                self.assertTrue(torch.is_tensor(item["index"]))
                for index in (1, 2):
                    with self.subTest(path=paths[index]), self.assertRaisesRegex(
                        ValueError, "dataset root"
                    ):
                        source[index]

    def test_v3_video_paths_are_checked_before_delegated_read(self):
        from datasets import Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            (root / "meta").mkdir(parents=True)
            (root / "meta/info.json").write_text(json.dumps({
                "codebase_version": "v3.0", "fps": 30, "features": {"rgb": {"dtype": "video"}},
                "video_path": "{file_index}.mp4",
            }))
            outside = root.parent / "outside.mp4"
            outside.write_bytes(b"outside")
            (root / "link.mp4").symlink_to(outside)
            paths = ["../outside.mp4", "link.mp4"]
            reader = mock.MagicMock(root=root)
            reader.hf_dataset = Dataset.from_dict({"episode_index": [0, 1]})
            with (
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           return_value=SimpleNamespace(LeRobotDataset=lambda **kw: reader)),
                mock.patch.dict(os.environ, NEXUS_CACHE_DIR=str(root.parent / "cache")),
            ):
                for metadata in (
                    SimpleNamespace(get_video_file_path=lambda ep, key: paths[ep]),
                    SimpleNamespace(episodes=[{"videos/rgb/file_index": Path(p).with_suffix("")}
                                              for p in paths]),
                ):
                    reader.meta = metadata
                    source = LeRobotSource(data_path=str(root), action_key="action",
                                           language_key=None, action_horizon=1,
                                           format_version_name="auto", fps=None, tolerance_s=1e-4)
                    for index, name in enumerate(paths):
                        with self.subTest(name=name), self.assertRaisesRegex(
                            ValueError, "dataset root"
                        ):
                            source[index]
                reader.__getitem__.assert_not_called()

    def test_v3_decoder_eviction_preserves_active_readers(self):
        from datasets import Dataset

        cache = SimpleNamespace(_cache={}, _lock=Lock())
        opened = {}

        class Decoder:
            def __init__(self, handle):
                self.handle = handle

        class Reader:
            def __init__(self, *, root, **kwargs):
                self.root = Path(root)
                self.meta = SimpleNamespace(get_video_file_path=lambda ep, key: f"videos/{ep}.mp4")
                self.hf_dataset = Dataset.from_dict({"episode_index": list(range(11))})

            def __getitem__(self, shard):
                path = self.root / self.meta.get_video_file_path(shard, "rgb")
                with cache._lock:
                    if path not in cache._cache:
                        opened[shard] = handles.enter_context(path.open("rb"))
                        cache._cache[path] = (Decoder(opened[shard]), opened[shard])
                    decoder = cache._cache[path][0]
                return {"decoder": decoder}

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as handles:
            root = Path(tmp)
            (root / "meta").mkdir()
            (root / "videos").mkdir()
            for shard in range(11):
                (root / f"videos/{shard}.mp4").write_bytes(bytes([shard]))
            (root / "meta/info.json").write_text(json.dumps({
                "codebase_version": "v3.0", "fps": 30, "features": {"rgb": {"dtype": "video"}},
            }))
            video = SimpleNamespace(_default_decoder_cache=cache)
            api = SimpleNamespace(LeRobotDataset=Reader)
            with (
                mock.patch.dict("sys.modules", {"lerobot.datasets.video_utils": video}),
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           return_value=api),
                mock.patch.dict(os.environ, NEXUS_CACHE_DIR=str(root / "cache")),
            ):
                source = LeRobotSource(data_path=tmp, action_key="action", language_key=None,
                                       action_horizon=1, format_version_name="auto", fps=None,
                                       tolerance_s=1e-4)
                held = source[1]["decoder"]
                for shard in [0, *range(2, 8), 0, 8, 9, 10]:
                    self.assertEqual(source[shard]["decoder"].handle.read(0), b"")
                    self.assertLessEqual(len(cache._cache), 8)
                self.assertFalse(opened[0].closed)
                self.assertTrue(all(opened[i].closed for i in (2, 3)))
                self.assertEqual(held.handle.read(), bytes([1]))
                del held
                self.assertTrue(opened[1].closed)

    def test_unsupported_declared_local_version_fails_before_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            "dobot_nexus.data.lerobot.dataset._lerobot_dataset_module"
        ) as upstream:
            meta = Path(tmp) / "meta"
            meta.mkdir()
            for version in ("v2.0", "v3.99"):
                info = {"codebase_version": version, "fps": 30}
                (meta / "info.json").write_text(json.dumps(info))
                with self.subTest(version=version), self.assertRaisesRegex(ValueError, version):
                    LeRobotSource(data_path=tmp, action_key="action", language_key=None,
                                  action_horizon=2, format_version_name="auto", fps=None,
                                  tolerance_s=1e-4)
            upstream.assert_not_called()

    def test_hub_v21_uses_pinned_snapshot_with_local_reader(self):
        from tests.test_inline_source import dataset

        with tempfile.TemporaryDirectory() as tmp:
            revision = "ab" * 20
            snapshot = Path(tmp) / "datasets--org--robot" / "snapshots" / revision
            snapshot.mkdir(parents=True)
            dataset(snapshot)
            info = snapshot / "meta/info.json"

            options = dict(data_path="org/robot", action_key="action", language_key=None,
                           action_horizon=3, format_version_name="auto", tolerance_s=1e-4)
            with (
                mock.patch("huggingface_hub.hf_hub_download", return_value=str(info)) as fetch,
                mock.patch("huggingface_hub.snapshot_download", return_value=str(snapshot))
                as checkout,
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           side_effect=AssertionError("v3 metadata cannot open v2.1")),
            ):
                with self.assertRaisesRegex(ValueError, "native LeRobot fps"):
                    LeRobotSource(**options, fps=30)
                checkout.assert_not_called()
                source = LeRobotSource(**options, fps=None)
                fetch.assert_called_with("org/robot", "meta/info.json", repo_type="dataset",
                                         revision="main")
                checkout.assert_called_once_with(repo_id="org/robot", repo_type="dataset",
                                                 revision=revision)
                self.assertIsInstance(source.dataset, LocalLeRobotV21Dataset)
                self.assertEqual(source.detected_format_version, "v2.1")
                self.assertEqual(source.resolved_fps, 10)
                np.testing.assert_array_equal(source[0]["action"][:, 0], [0, 1, 1])
                np.testing.assert_array_equal(source[0]["action_is_pad"], [False, False, True])

    def test_offline_v21_materializes_tag_only_read_only_hub_cache(self):
        from huggingface_hub import constants, snapshot_download

        from tests.test_inline_source import dataset

        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            repo = cache / "datasets--org--robot"
            revision = "ab" * 20
            snapshot = repo / "snapshots" / revision
            snapshot.mkdir(parents=True)
            (repo / "refs").mkdir()
            (repo / "refs/v2.1").write_text(revision)
            (repo / "blobs").mkdir()
            dataset(snapshot)
            for index, entry in enumerate(sorted(snapshot.rglob("*"))):
                if entry.is_file():
                    blob = repo / "blobs" / f"{index:064x}"
                    entry.rename(blob)
                    entry.symlink_to(os.path.relpath(blob, entry.parent))

            directories = [repo, *(path for path in repo.rglob("*") if path.is_dir())]
            writable = cache / "writable-nexus"
            for directory in directories:
                directory.chmod(0o555)

            def cached_download(**kwargs):
                return snapshot_download(**kwargs, local_files_only=True)

            try:
                with (
                    mock.patch.object(constants, "HF_HUB_CACHE", tmp),
                    mock.patch.dict(os.environ, HF_HUB_OFFLINE="1", NEXUS_CACHE_DIR=str(writable)),
                    mock.patch("huggingface_hub.hf_hub_download", side_effect=OSError("offline")),
                    mock.patch("huggingface_hub.snapshot_download", side_effect=cached_download),
                    mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                               side_effect=AssertionError("v3 metadata attempted")),
                ):
                    source = LeRobotSource(
                        data_path="org/robot", action_key="action", language_key=None,
                        action_horizon=3, format_version_name="auto", fps=None, tolerance_s=1e-4,
                    )
                    self.assertTrue(source.dataset_root.is_relative_to(writable.resolve()))
                    self.assertFalse(any(p.is_symlink() for p in source.dataset_root.rglob("*")))
                    self.assertEqual(source.detected_format_version, "v2.1")
                    np.testing.assert_array_equal(source[0]["action"][:, 0], [0, 1, 1])
                    self.assertEqual(source[0]["image"].shape, (2, 2, 3))
            finally:
                for directory in directories:
                    directory.chmod(0o755)

    def test_v21_publication_uses_the_open_directory_across_rename(self):
        from dobot_nexus.data.lerobot.hub import materialize_hub_snapshot, revision_cache_root

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, NEXUS_CACHE_DIR=str(Path(tmp) / "nexus")
        ):
            repo = Path(tmp) / "datasets--org--robot"
            snapshot = repo / "snapshots" / ("b" * 40)
            (snapshot / "meta").mkdir(parents=True)
            (repo / "blobs").mkdir()
            blob = repo / "blobs" / ("c" * 64)
            blob.write_bytes(b"metadata")
            (snapshot / "meta/info.json").symlink_to(blob)
            view = revision_cache_root("org/robot", "v2.1", snapshot.name)
            publish = os.replace

            def replace_parent(src, dst, *, src_dir_fd, dst_dir_fd):
                (view / "meta").rename(view / "original")
                (view / "meta").mkdir()
                publish(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

            with (
                mock.patch("huggingface_hub.snapshot_download", return_value=str(snapshot)),
                mock.patch("os.replace", side_effect=replace_parent),
                self.assertRaisesRegex(ValueError, "directory changed"),
            ):
                materialize_hub_snapshot("org/robot", snapshot, "v2.1")
            self.assertEqual(list((view / "meta").iterdir()), [])
            self.assertEqual((view / "original/info.json").read_bytes(), b"metadata")

    def test_v3_warm_cache_is_isolated_by_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshots = Path(tmp) / "datasets--org--robot/snapshots"
            revisions = ["a" * 40, "b" * 40, "a" * 40]
            infos = [snapshots / revision / "meta/info.json" for revision in revisions]
            for info in infos:
                info.parent.mkdir(parents=True, exist_ok=True)
                info.write_text(json.dumps({"codebase_version": "v3.0", "fps": 30}))

            class CachedDataset:
                def __init__(self, *, revision, root=Path(tmp) / "shared", **kwargs):
                    self.root = Path(root)
                    self.root.mkdir(parents=True, exist_ok=True)
                    self.sample = self.root / "sample"
                    if not self.sample.exists():
                        self.sample.write_text(revision)

                def __getitem__(self, index):
                    return {"revision": self.sample.read_text()}

            with (
                mock.patch("huggingface_hub.hf_hub_download", side_effect=infos),
                mock.patch("huggingface_hub.snapshot_download",
                           side_effect=[str(info.parents[1]) for info in infos]),
                mock.patch.dict(os.environ, NEXUS_CACHE_DIR=str(Path(tmp) / "nexus")),
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           return_value=SimpleNamespace(LeRobotDataset=CachedDataset)),
            ):
                roots = []
                for revision in revisions:
                    source = LeRobotSource(data_path="org/robot", action_key="action",
                                           language_key=None, action_horizon=2,
                                           format_version_name="auto", fps=None, tolerance_s=1e-4)
                    self.assertEqual(source[0]["revision"], revision)
                    roots.append(source.dataset_root)
                self.assertNotEqual(roots[0], roots[1])
                self.assertEqual(roots[0], roots[2])

    def test_offline_v3_populates_cold_nexus_root_before_opening_reader(self):
        from functools import partial
        from importlib.metadata import PackageNotFoundError, version

        import pyarrow as pa
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download, snapshot_download

        try:
            upstream_available = version("lerobot").split("+")[0] == "0.4.4"
        except PackageNotFoundError:
            upstream_available = False

        repo_id, revision = "org/robot-v3", "c" * 40
        actions = np.array([[2, 3], [4, 5]], dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "hub"
            repo = cache / "datasets--org--robot-v3"
            snapshot = repo / "snapshots" / revision
            nexus = Path(tmp) / "nexus"
            if upstream_available:
                from lerobot.datasets.lerobot_dataset import LeRobotDataset

                writer = LeRobotDataset.create(
                    repo_id=repo_id, root=snapshot, fps=30, use_videos=False,
                    features={"action": {"dtype": "float32", "shape": (2,), "names": ["x", "y"]}},
                )
                for action in actions:
                    writer.add_frame({"action": action, "task": "move"})
                writer.save_episode()
                writer.finalize()
            else:
                (snapshot / "meta").mkdir(parents=True)
                (snapshot / "meta/info.json").write_text(json.dumps({
                    "codebase_version": "v3.0", "fps": 30,
                }))
                data = snapshot / "data/chunk-000/file-000.parquet"
                data.parent.mkdir(parents=True)
                pq.write_table(pa.table({"action": actions.tolist()}), data)

            (repo / "refs").mkdir()
            (repo / "refs/main").write_text(revision)
            (repo / "blobs").mkdir()
            for index, file in enumerate(sorted(snapshot.rglob("*"))):
                if file.is_file():
                    blob = repo / "blobs" / f"{index:064x}"
                    file.rename(blob)
                    file.symlink_to(os.path.relpath(blob, file.parent))

            def open_reader(*, root, **kwargs):
                self.assertTrue(root.is_relative_to(nexus.resolve()))
                self.assertEqual(kwargs["revision"], revision)
                self.assertEqual(kwargs["repo_id"], repo_id)
                self.assertEqual(json.loads((root / "meta/info.json").read_text())["fps"], 30)
                data = next((root / "data").rglob("*.parquet"))
                self.assertFalse(data.is_symlink())
                np.testing.assert_array_equal(pq.read_table(data)["action"].to_pylist(), actions)
                if upstream_available:
                    return LeRobotDataset(root=root, **kwargs)
                return SimpleNamespace(root=root)

            constructor = mock.Mock(side_effect=open_reader)
            offline = {"cache_dir": str(cache), "local_files_only": True}
            with (
                mock.patch.dict(os.environ, HF_HUB_OFFLINE="1", NEXUS_CACHE_DIR=str(nexus)),
                mock.patch("socket.socket.connect", side_effect=AssertionError("unexpected I/O")),
                mock.patch("huggingface_hub.hf_hub_download", partial(hf_hub_download, **offline)),
                mock.patch("huggingface_hub.snapshot_download",
                           partial(snapshot_download, **offline)),
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           return_value=SimpleNamespace(LeRobotDataset=constructor)),
            ):
                self.assertFalse(nexus.exists())
                source = LeRobotSource(data_path=repo_id, action_key="action", language_key=None,
                                       action_horizon=2, format_version_name="auto", fps=None,
                                       tolerance_s=1e-4)
                constructor.assert_called_once()
                if upstream_available:
                    np.testing.assert_array_equal(source[0]["action"], actions)

                # The second open has only the populated native cache available.
                metadata = SimpleNamespace(root=source.dataset_root, revision=revision, fps=30,
                                           info=json.loads((source.dataset_root / "meta/info.json")
                                                           .read_text()))
                fallback = SimpleNamespace(LeRobotDatasetMetadata=lambda **kw: metadata,
                                           LeRobotDataset=constructor)
                with (
                    mock.patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot",
                               return_value=None),
                    mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                               return_value=fallback),
                ):
                    native = LeRobotSource(data_path=repo_id, action_key="action",
                                           language_key=None, action_horizon=2,
                                           format_version_name="auto", fps=None, tolerance_s=1e-4)
                    self.assertEqual(native.dataset_root, source.dataset_root)
                    if upstream_available:
                        np.testing.assert_array_equal(native[0]["action"], actions)

    def test_video_decoder_receives_only_contained_paths(self):
        from tests.test_inline_source import dataset

        decoder = mock.Mock(return_value=torch.zeros(1, 3, 2, 2))
        video_utils = SimpleNamespace(get_safe_default_codec=lambda: "stub",
                                      decode_video_frames=decoder)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "sys.modules", {"lerobot.datasets.video_utils": video_utils}
        ):
            root = Path(tmp) / "dataset"
            root.mkdir()
            dataset(root)
            info = json.loads((root / "meta/info.json").read_text())
            info["features"]["front"] = {"dtype": "video"}
            reader = LocalLeRobotV21Dataset(root=root, info=info, action_key="action",
                                            action_horizon=1, tolerance_s=1e-4)
            outside = Path(tmp) / "outside"
            outside.mkdir()
            (outside / "video.mp4").touch()
            (root / "linked_video").symlink_to(outside / "video.mp4")
            (root / "linked_dir").symlink_to(outside, target_is_directory=True)
            for path in ("../outside/video.mp4", "linked_video", "linked_dir/video.mp4"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "dataset root"):
                    reader.info["video_path"] = path
                    reader[0]
            decoder.assert_not_called()
            video = root / "video.mp4"
            video.write_bytes(b"original frame")
            (root / "alias").symlink_to(video)
            reader.info["video_path"] = "alias"

            def decode(path, timestamps, tolerance, backend):
                video.unlink()
                video.symlink_to(outside / "video.mp4")
                self.assertEqual(Path(path).read_bytes(), b"original frame")
                self.assertEqual((timestamps, tolerance, backend), ([0.0], 1e-4, "stub"))
                return torch.zeros(1, 3, 2, 2)

            decoder.side_effect = decode
            reader[0]
            decoder.assert_called_once()
            pinned = Path(decoder.call_args.args[0])
            self.assertTrue(pinned.exists())

            # Swap the resolved name before the descriptor is acquired.
            video.unlink()
            video.touch()
            validate = reader._video_path

            def swap(name):
                path = validate(name)
                video.unlink()
                video.symlink_to(outside / "video.mp4")
                return path

            with mock.patch.object(reader, "_video_path", side_effect=swap):
                with self.assertRaisesRegex(ValueError, "dataset root"):
                    reader[0]
            decoder.assert_called_once()

            reader.close()
            self.assertFalse(pinned.exists())

    def test_worker_video_lru_reuses_copies_and_releases_evicted_decoders(self):
        from tests.test_inline_source import dataset

        handles, paths = {}, []

        class DecoderCache:
            handle = None

            def clear(self):
                if self.handle:
                    self.handle.close()

        def decode(path, timestamps, tolerance, *, decoder_cache):
            if decoder_cache.handle is None:
                decoder_cache.handle = path.open("rb")
                handles[path] = decoder_cache.handle
            paths.append(path)
            return torch.zeros(1, 3, 2, 2)

        video = SimpleNamespace(get_safe_default_codec=lambda: "torchcodec",
                                VideoDecoderCache=DecoderCache,
                                decode_video_frames_torchcodec=decode)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "sys.modules", {"lerobot.datasets.video_utils": video}
        ):
            root = Path(tmp)
            dataset(root)
            info = json.loads((root / "meta/info.json").read_text())
            info["features"]["wrist"] = {"dtype": "video"}
            reader = LocalLeRobotV21Dataset(root=root, info=info, action_key="action",
                                            action_horizon=1, tolerance_s=1e-4)
            self.addCleanup(reader.close)
            with mock.patch("shutil.copyfileobj", wraps=shutil.copyfileobj) as copy:
                for index in (0, 0, 1, 0, *range(2, 10)):
                    name = f"video-{index}.mp4"
                    if not (root / name).exists():
                        (root / name).touch()
                    reader.info["video_path"] = name
                    reader[0]
                    self.assertLessEqual(len(reader._video_cache.entries), 8)
                    self.assertLessEqual(sum(not h.closed for h in handles.values()), 8)
                self.assertEqual(copy.call_count, 10)
                self.assertEqual(paths[0], paths[1])
                self.assertEqual(paths[0], paths[3])
                self.assertEqual(paths[-1].parent.stat().st_mode & 0o777, 0o700)
                self.assertTrue(handles[paths[2]].closed)
                self.assertTrue(paths[2].exists())
                # Replacing a file under the same name produces a new inode and copy.
                (root / "replacement").write_bytes(b"new")
                (root / "replacement").replace(root / name)
                reader[0]
                self.assertNotEqual(paths[-1], paths[-2])
                self.assertEqual(paths[-1].read_bytes(), b"new")
                self.assertEqual(copy.call_count, 11)
            reader.close()
            self.assertFalse(paths[-1].parent.exists())
            self.assertTrue(all(handle.closed for handle in handles.values()))

    def test_shuffled_workers_copy_each_episode_camera_only_once(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        handles = []

        class DecoderCache:
            handle = None

            def clear(self):
                self.handle.close()

        def decode(path, timestamps, tolerance, *, decoder_cache):
            if decoder_cache.handle is None:
                decoder_cache.handle = path.open("rb")
                handles.append(decoder_cache.handle)
            return torch.zeros(1, 3, 2, 2)

        video = SimpleNamespace(get_safe_default_codec=lambda: "torchcodec",
                                VideoDecoderCache=DecoderCache,
                                decode_video_frames_torchcodec=decode)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "sys.modules", {"lerobot.datasets.video_utils": video}
        ):
            root = Path(tmp)
            (root / "meta").mkdir()
            (root / "data").mkdir()
            (root / "meta/tasks.jsonl").write_text("")
            (root / "meta/episodes.jsonl").write_text("\n".join(
                json.dumps({"episode_index": ep, "length": 1}) for ep in range(4)
            ))
            pq.write_table(pa.table({"episode_index": range(4), "timestamp": [0.] * 4,
                                     "action": [[0.]] * 4}), root / "data/frames.parquet")
            cameras = ("front", "left", "right")
            total = 0
            for ep in range(4):
                for camera in cameras:
                    total += (root / f"{ep}-{camera}.mp4").write_bytes(camera.encode() * (ep + 1))
            info = {"features": {key: {"dtype": "video"} for key in cameras},
                    "video_path": "{episode_index}-{video_key}.mp4"}
            reader = LocalLeRobotV21Dataset(root=root, info=info, action_key="action",
                                            action_horizon=1, tolerance_s=1e-4)
            self.addCleanup(reader.close)
            workers = [pickle.loads(pickle.dumps(reader)) for _ in range(2)]
            for worker in workers:
                self.addCleanup(worker.close)
            copied = []
            copy_stream = shutil.copyfileobj

            def copy(source, out):
                copy_stream(source, out)
                copied.append(out.tell())

            with mock.patch("shutil.copyfileobj", side_effect=copy):
                for worker in workers:
                    for order in ([2, 0, 3, 1], [2, 1, 3, 0]):
                        for ep in order:
                            worker[ep]
                            self.assertLessEqual(sum(not h.closed for h in handles), 8)
                        self.assertEqual(len(copied), 12)
                        self.assertEqual(sum(copied), total)
                    worker.close()
            directory = reader._video_files.directory
            self.assertEqual(len(list(directory.glob("*.mp4"))), 12)
            reader.close()
            self.assertFalse(directory.exists())
            self.assertTrue(all(h.closed for h in handles))

    def test_video_reader_resets_inherited_worker_cache_without_unlinking_parent(self):
        from tests.test_inline_source import dataset

        decoder = mock.Mock(return_value=torch.zeros(1, 3, 2, 2))
        video = SimpleNamespace(get_safe_default_codec=lambda: "pyav", decode_video_frames=decoder)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "sys.modules", {"lerobot.datasets.video_utils": video}
        ):
            root = Path(tmp)
            dataset(root)
            (root / "wrist.mp4").write_bytes(b"video")
            info = json.loads((root / "meta/info.json").read_text())
            info["features"]["wrist"] = {"dtype": "video"}
            reader = LocalLeRobotV21Dataset(root=root, info={**info, "video_path": "wrist.mp4"},
                                            action_key="action", action_horizon=1, tolerance_s=1e-4)
            reader[0]
            parent_path = decoder.call_args.args[0]
            parent_cache = reader._video_cache
            self.addCleanup(parent_cache.close)
            self.assertIsNone(reader.__getstate__()["_video_cache"])
            child_os = SimpleNamespace(**{**vars(os), "getpid": lambda: os.getpid() + 1})
            with (
                mock.patch("dobot_nexus.data.lerobot.dataset.os", child_os),
                mock.patch("dobot_nexus.data.lerobot.video.os", child_os),
            ):
                reader[0]
                child_path = decoder.call_args.args[0]
                self.assertEqual(parent_path, child_path)
                reader.close()
            self.assertTrue(parent_path.is_file())
            parent_cache.close()
            reader.close()
            self.assertFalse(parent_path.exists())

    def test_fallback_v3_uses_metadata_revision_in_isolated_writable_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root / "lerobot/org/robot"
            old.mkdir(parents=True)
            (old / "sample").write_text("old revision")
            upstream = mock.Mock()
            upstream.LeRobotDatasetMetadata.return_value = SimpleNamespace(
                info={"codebase_version": "v3.0"}, fps=30, revision="commit-b"
            )

            def dataset(*, revision, root=old, **kwargs):
                sample = Path(root) / "sample"
                return SimpleNamespace(root=root, value=sample.read_text() if sample.exists()
                                       else revision)

            upstream.LeRobotDataset.side_effect = dataset
            writable = root / "nexus"
            with (
                mock.patch.dict(os.environ, NEXUS_CACHE_DIR=str(writable)),
                mock.patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot",
                           return_value=None),
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           return_value=upstream),
            ):
                roots = []
                for revision in ("commit-a", "commit-b"):
                    upstream.LeRobotDatasetMetadata.return_value.revision = revision
                    source = LeRobotSource(data_path="org/robot", action_key="action",
                                           language_key=None, action_horizon=2, fps=None,
                                           format_version_name="auto", tolerance_s=1e-4)
                    kwargs = upstream.LeRobotDataset.call_args.kwargs
                    self.assertEqual(kwargs["revision"], revision)
                    self.assertTrue(kwargs["root"].is_relative_to(writable))
                    self.assertEqual(source.dataset.value, revision)
                    roots.append(kwargs["root"])
                self.assertNotEqual(*roots)

    def test_offline_fallback_reuses_matching_native_parquet_cache(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "native/org/robot"
            (root / "meta").mkdir(parents=True)
            (root / "data").mkdir()
            info = {"codebase_version": "v3.0", "fps": 30}
            (root / "meta/info.json").write_text(json.dumps(info))
            pq.write_table(pa.table({"action": [[12.]]}), root / "data/file.parquet")
            native = SimpleNamespace(root=root, info=info, fps=30, revision="v3.0")
            api = mock.Mock()
            api.LeRobotDatasetMetadata.return_value = native

            def open_dataset(*, root, **kwargs):
                self.assertEqual(root, native.root.resolve())
                self.assertEqual(pq.read_table(root / "data/file.parquet")["action"][0].as_py(),
                                 [12.])
                return SimpleNamespace(root=root)

            api.LeRobotDataset.side_effect = open_dataset
            with (
                mock.patch.dict(os.environ, HF_HUB_OFFLINE="1"),
                mock.patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot",
                           return_value=None),
                mock.patch("dobot_nexus.data.lerobot.dataset._lerobot_dataset_module",
                           return_value=api),
            ):
                source = LeRobotSource(data_path="org/robot", action_key="action",
                                       language_key=None, action_horizon=1, fps=None,
                                       format_version_name="auto", tolerance_s=1e-4)
                self.assertEqual(source.dataset_root, native.root.resolve())
                self.assertIsNone(source.resolved_revision)
                api.LeRobotDataset.assert_called_once()

    def test_native_cache_must_prove_requested_sample_revision(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        from dobot_nexus.data.lerobot.hub import native_cache, revision_cache_root

        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            os.environ, NEXUS_CACHE_DIR=str(Path(tmp) / "nexus")
        ):
            root = Path(tmp) / "native"
            data = root / "data/chunk-000/file.parquet"
            data.parent.mkdir(parents=True)
            pq.write_table(pa.table({"action": [[1.]]}), data)
            info = root / "meta/info.json"
            info.parent.mkdir()
            info.write_text('{"fps": 30, "codebase_version": "v3.0"}')
            pin = "a" * 40
            metadata = SimpleNamespace(root=root, info=json.loads(info.read_text()), revision=pin)
            info_receipt = self._hub_receipt(root, info, pin)
            receipt = self._hub_receipt(root, data, pin)
            view = revision_cache_root("org/robot", "v3.0", pin)
            # The source bytes can change after their receipt was selected.
            from dobot_nexus.data.cache import publish_file

            original = data.read_bytes()

            def change_during_copy(source, directory, name):
                if name == data.name:
                    data.write_bytes(b"changed")
                publish_file(source, directory, name)

            with mock.patch("dobot_nexus.data.lerobot.hub.publish_file", change_during_copy):
                self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (None, None))
            self.assertFalse(view.exists())
            data.write_bytes(original)
            self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (view, pin))
            data.write_bytes(original + b"changed")
            self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (None, None))
            data.write_bytes(original)
            _, etag, timestamp = receipt.read_text().splitlines()
            for tag, stamp in ((etag, "0"), (etag, "nan"), ("", timestamp), ("bad-etag", timestamp),
                               ("f" * 64, timestamp)):
                with self.subTest(tag=tag, stamp=stamp):
                    receipt.write_text(f"{pin}\n{tag}\n{stamp}\n")
                    self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (None, None))
            self._hub_receipt(root, data, pin)
            frame = root / "frame.png"
            frame.write_bytes(b"unreceipted")
            self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (None, None))
            frame.unlink()
            old = info_receipt.read_text()
            os.utime(info, (float(timestamp) - 60,) * 2)
            self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (view, pin))
            os.utime(info, (float(timestamp) + 60,) * 2)
            self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (None, None))
            self._hub_receipt(root, info, pin)
            self.assertNotEqual(info_receipt.read_text(), old)
            self._hub_receipt(root, data, "b" * 40)
            self.assertEqual(native_cache(metadata, pin, repo_id="org/robot"), (None, None))
            self.assertEqual(native_cache(metadata, None, repo_id="org/robot"),
                             (root.resolve(), None))
            info.write_text('{"fps": 10, "codebase_version": "v3.0"}')
            self.assertEqual(native_cache(metadata, None, repo_id="org/robot"), (None, None))

    def test_explicit_hub_revision_never_probes_floating_refs(self):
        from dobot_nexus.data.lerobot.hub import hub_info_snapshot

        pin = "a" * 40
        with (
            mock.patch("huggingface_hub.hf_hub_download", side_effect=OSError) as fetch,
            mock.patch("huggingface_hub.try_to_load_from_cache", return_value=None) as cached,
        ):
            self.assertIsNone(hub_info_snapshot("org/robot", "v2.1", revision=pin))
            for call in (fetch, cached):
                call.assert_called_once_with("org/robot", "meta/info.json", repo_type="dataset",
                                             revision=pin)

    def test_hub_metadata_resolves_format_before_opening_remote_dataset(self):
        api = mock.Mock()
        api.LeRobotDatasetMetadata.return_value = SimpleNamespace(
            info={"codebase_version": "v3.0"}, fps=30
        )
        api.LeRobotDataset.return_value = SimpleNamespace(root=Path.cwd())
        options = {
            "data_path": "org/remote-test",
            "action_key": "action",
            "language_key": None,
            "action_horizon": 2,
            "fps": None,
            "tolerance_s": 1e-4,
        }
        with (
            mock.patch("huggingface_hub.hf_hub_download", side_effect=FileNotFoundError),
            mock.patch("dobot_nexus.data.lerobot.dataset.import_module", return_value=api),
        ):
            with self.assertRaisesRegex(ValueError, "configured=v2.1, detected=v3.0"):
                LeRobotSource(**options, format_version_name="v2.1")
            api.LeRobotDatasetMetadata.assert_called_once_with(repo_id=options["data_path"])
            api.LeRobotDataset.assert_not_called()
            for native, versions in (
                ("v3.0", ("auto", "AUTO", " auto ", "v3", "3", "v3.0", "3.0")),
                ("v2.1", ("v2.1", "2.1")),
            ):
                api.LeRobotDatasetMetadata.return_value.info["codebase_version"] = native
                for version in versions:
                    with self.subTest(version=version):
                        source = LeRobotSource(**options, format_version_name=version)
                        self.assertEqual(source.detected_format_version, native)
                        self.assertEqual(source.resolved_fps, 30)

    def test_hub_format_validation_preserves_minor_versions(self):
        options = {
            "data_path": "org/remote-test", "action_key": "action", "language_key": None,
            "action_horizon": 2, "fps": None, "tolerance_s": 1e-4,
        }
        with (
            mock.patch("dobot_nexus.data.lerobot.dataset._hub_info_snapshot", return_value=None),
            mock.patch("dobot_nexus.data.lerobot.dataset.import_module") as module,
        ):
            for version in ("v2.0", "2.0", "v3.99"):
                with self.subTest(version=version), self.assertRaisesRegex(
                    ValueError, "data.format_version"
                ):
                    LeRobotSource(**options, format_version_name=version)
            module.assert_not_called()
            api = module.return_value
            for requested, detected in (
                ("v2.1", "v2.0"),
                ("v3", "v3.99"),
                ("v3.0", "v3.99"),
                ("v3", "v3"),
                ("auto", "v3.99"),
            ):
                with self.subTest(requested=requested, detected=detected):
                    api.LeRobotDatasetMetadata.return_value = SimpleNamespace(
                        info={"codebase_version": detected}, fps=30
                    )
                    with self.assertRaisesRegex(ValueError, detected):
                        LeRobotSource(**options, format_version_name=requested)
                    api.LeRobotDataset.assert_not_called()

    def test_existing_relative_path_without_metadata_stays_local(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp).name + "/robot"
            Path(path).mkdir()
            with mock.patch("dobot_nexus.data.lerobot.dataset.import_module") as api:
                with self.assertRaisesRegex(FileNotFoundError, r"robot/meta/info\.json"):
                    LeRobotSource(
                        data_path=path,
                        action_key="action",
                        language_key=None,
                        action_horizon=3,
                        format_version_name="auto",
                        fps=None,
                        tolerance_s=1e-4,
                    )
                api.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "datasets is optional")
    def test_embedded_images_and_actions_remain_inside_episode(self) -> None:
        import io

        from datasets import Dataset, Features, Image, Sequence, Value
        from PIL import Image as PILImage

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "meta").mkdir()
            (root / "data").mkdir()
            info = {"codebase_version": "v2.1", "fps": 10,
                    "features": {"image": {"dtype": "image"}}}
            (root / "meta/info.json").write_text(json.dumps(info))
            (root / "meta/episodes.jsonl").write_text(
                '{"episode_index": 0, "length": 2}\n'
                '{"episode_index": 1, "length": 1}\n')
            (root / "meta/tasks.jsonl").write_text(
                '{"task_index": 0, "task": "insert the peg in the hole"}\n')
            encoded = io.BytesIO()
            PILImage.new("RGB", (4, 3), (19, 23, 47)).save(encoded, format="PNG")
            dataset = Dataset.from_dict({
                "image": [{"bytes": encoded.getvalue(), "path": None}] * 3,
                "action": [[0.1], [0.2], [0.9]],
                "episode_index": [0, 0, 1], "task_index": [0, 0, 0],
            }, features=Features({"image": Image(),
                "action": Sequence(Value("float32")),
                "episode_index": Value("int64"), "task_index": Value("int64")}))
            dataset.to_parquet(str(root / "data/episode.parquet"))
            source = LeRobotSource(data_path=str(root), action_key="action",
                language_key="task", action_horizon=3, format_version_name="v2.1",
                fps=None, tolerance_s=1e-4)
            item = source[0]
            np.testing.assert_allclose(item["action"], [[0.1], [0.2], [0.2]])
            np.testing.assert_allclose(source[1]["action"], [[0.2]] * 3)
            np.testing.assert_allclose(source[2]["action"], [[0.9]] * 3)
            self.assertEqual(item["prompt"], "insert the peg in the hole")
            np.testing.assert_array_equal(np.asarray(item["image"])[0, 0], [19, 23, 47])
            self.assertEqual(source.dataset.action_dataset.column_names, ["action"])
            self.assertEqual(source.detected_format_version, "v2.1")


class _ParquetTable:
    """Minimal datasets indexing surface over real Arrow shards for CPU-only installs."""

    def __init__(self, table):
        self.table = table
        self.column_names = table.column_names

    @classmethod
    def load(cls, format_name, *, data_dir, split):
        import pyarrow as pa
        import pyarrow.parquet as pq

        return cls(
            pa.concat_tables([pq.read_table(p) for p in sorted(Path(data_dir).glob("*.parquet"))])
        )

    def select_columns(self, names):
        return type(self)(self.table.select(names))

    def __len__(self):
        return self.table.num_rows

    def __iter__(self):
        if "image" in self.column_names:
            raise AssertionError("Episode bound verification accessed a camera column")
        return iter(self.table.to_pylist())

    def __getitem__(self, index):
        if isinstance(index, str):
            return self.table[index].to_pylist()
        if isinstance(index, list):
            return self.table.take(index).to_pydict()
        return self.table.slice(index, 1).to_pylist()[0]


@unittest.skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow is optional")
class OfflineParquetEpisodesTest(unittest.TestCase):
    def check_shards(self, directory):
        from dobot_nexus.algorithms.rltoken.lerobot_offline import read_episodes
        from dobot_nexus.data.lerobot.dataset import (
            LeRobotSource,
            LocalLeRobotV21Dataset,
            episode_indices,
        )
        from tests.test_inline_source import dataset

        root = Path(directory)
        dataset(root, reverse_meta=True, split=True)
        source = LeRobotSource(
            data_path=str(root),
            action_key="action",
            language_key=None,
            action_horizon=3,
            format_version_name="auto",
            fps=None,
            tolerance_s=1e-4,
        )
        self.assertIsInstance(source.dataset, LocalLeRobotV21Dataset)
        self.assertEqual(source.dataset.episode_bounds, {0: (0, 2), 1: (2, 4)})
        self.assertEqual(episode_indices(source, [1]), [2, 3])
        np.testing.assert_array_equal(source[1]["action"], [[1]] * 3)
        np.testing.assert_array_equal(source[2]["action"], [[102], [103], [103]])
        labels = {"1": {"origin": "demo", "success": True, "terminated": True},
                  "0": {"origin": "vla", "success": False, "terminated": True}}
        path = root / "labels.json"
        path.write_text(json.dumps(labels))
        episodes = list(
            read_episodes(
                Config(
                    path=str(root),
                    episode_labels=str(path),
                    images={"base": "image"},
                    state_key="state",
                    action_key="action",
                    last_frame_is_final_observation=True,
                )
            )
        )
        self.assertEqual([e.episode_id for e in episodes], list(labels))
        for episode in episodes:
            index = int(episode.episode_id)
            label = labels[episode.episode_id]
            self.assertEqual(
                [obs.state.item() for obs in episode.observations], [2 * index, 2 * index + 1]
            )
            self.assertEqual(episode.commands.tolist(), [[102 * index]])
            self.assertEqual(episode.rewards.tolist(), [float(label["success"])])
            self.assertEqual((episode.origin, episode.success), (label["origin"], label["success"]))
        # Upstream readers without precomputed bounds still expose the true episode column.
        source.dataset.episode_bounds = None
        self.assertEqual(episode_indices(source, [1]), [2, 3])

    def test_reversed_metadata_multi_shard_arrow(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            "sys.modules", datasets=SimpleNamespace(load_dataset=_ParquetTable.load)
        ):
            self.check_shards(tmp)

    def test_fallback_episode_index_scans_each_physical_table_once(self):
        from dobot_nexus.data.lerobot.dataset import episode_indices

        table = mock.MagicMock()
        table.__getitem__.return_value = [1, 0, 1, 0]
        source = SimpleNamespace(dataset=SimpleNamespace(hf_dataset=table))
        self.assertEqual(episode_indices(source, [0]), [1, 3])
        self.assertEqual(episode_indices(source, [1]), [0, 2])
        self.assertEqual(episode_indices(source, [0, 1]), [0, 1, 2, 3])
        table.__getitem__.assert_called_once_with("episode_index")

    def local_dataset(self, root):
        from dobot_nexus.data.lerobot.dataset import LocalLeRobotV21Dataset
        return LocalLeRobotV21Dataset(root=root, info={"features": {"image": {"dtype": "image"}}},
                                      action_key="action", action_horizon=1, tolerance_s=1e-4)

    def test_nested_hf_media_are_disabled_before_arrow_rows_are_indexed(self):
        import pyarrow as pa

        from tests.test_inline_source import dataset

        @dataclass(frozen=True)
        class Image:
            decode: bool = True

        class NestedTable(_ParquetTable):
            def cast_column(self, key, feature):
                result = NestedTable(self.table)
                result.features = dict(self.features, **{key: feature})
                return result

            def __getitem__(self, index):
                if "unused" in self.column_names:
                    frame = self.features["unused"].features["frames"].feature[0]
                    if frame.decode:
                        raise AssertionError("HF attempted to decode an unused nested image")
                return super().__getitem__(index)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            outside = str(root.parent / "external.png")
            cell = {"frames": [{"bytes": None, "path": outside}]}
            rows = [dict(row, unused=cell) for row in dataset(root)]
            table = NestedTable(pa.Table.from_pylist(rows))
            table.features = {
                "unused": SimpleNamespace(features={"frames": SimpleNamespace(feature=[Image()])})
            }
            hf = SimpleNamespace(load_dataset=mock.Mock(return_value=table), Image=Image)
            with mock.patch.dict("sys.modules", datasets=hf):
                reader = self.local_dataset(root)
                self.assertEqual(reader[0]["unused"], cell)
                # A nested decoder without a switch must fail before fetching a row.
                table.features = {
                    "unused": {"frames": [SimpleNamespace(decode_example=lambda value: value)]}
                }
                with self.assertRaisesRegex(ValueError, "Cannot disable HF decoding"):
                    self.local_dataset(root)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "datasets is optional")
    def test_nested_huggingface_image_path_stays_encoded(self):
        import datasets
        import pyarrow.parquet as pq

        from tests.test_inline_source import dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            rows = dataset(root)
            outside = str(root.parent / "external.png")
            cell = {"frames": [{"bytes": None, "path": outside}]}
            features = datasets.Dataset.from_list(rows).features
            features["unused"] = {"frames": datasets.Sequence(datasets.Image())}
            hf = datasets.Dataset.from_list(
                [dict(row, unused=cell) for row in rows], features=features
            )
            # Keep the path-only Arrow storage and its real HF feature metadata.
            pq.write_table(hf.data.table, root / "data/000.parquet")
            with mock.patch.object(datasets.Image, "decode_example",
                                   side_effect=AssertionError("unexpected external image decode")):
                self.assertEqual(self.local_dataset(root)[0]["unused"], cell)

    def test_hf_path_only_images_go_through_contained_reader(self):
        import pyarrow as pa

        from dobot_nexus.algorithms.rltoken.lerobot_offline import read_episodes
        from tests.test_inline_source import dataset

        @dataclass
        class Image:
            decode: bool = True

        class ImageTable(_ParquetTable):
            def __init__(self, table):
                super().__init__(table)
                self.features = {"image": Image()} if "image" in self.column_names else {}

            def cast_column(self, name, feature):
                result = ImageTable(self.table)
                result.features[name] = feature
                return result

            def __getitem__(self, index):
                if "image" in self.features and self.features["image"].decode:
                    raise AssertionError(
                        "HF accessed an image path with automatic decoding enabled"
                    )
                return super().__getitem__(index)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "dataset"
            root.mkdir()
            rows = dataset(root)
            image = root / "frame.png"
            image.write_bytes(rows[0]["image"]["bytes"])
            (root / "linked.png").symlink_to(image)
            labels = root / "labels.json"
            labels.write_text('{"0":{"origin":"demo","success":true,"terminated":true}}')
            cfg = Config(
                path=str(root),
                episode_labels=str(labels),
                images={"base": "image"},
                state_key="state",
                action_key="action",
                last_frame_is_final_observation=True,
            )
            for name in ("frame.png", "linked.png", str(image), "../frame.png"):
                table = ImageTable(pa.Table.from_pylist([
                    dict(row, image={"path": name, "bytes": None}) for row in rows
                ]))
                hf = SimpleNamespace(load_dataset=mock.Mock(return_value=table), Image=Image)
                with self.subTest(path=name), mock.patch.dict("sys.modules", datasets=hf):
                    if name == "frame.png":
                        episode, = read_episodes(cfg)
                        self.assertEqual(episode.observations[0].images["base"].shape, (1, 2, 2, 3))
                    else:
                        with self.assertRaisesRegex(ValueError, "dataset root"):
                            list(read_episodes(cfg))

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "datasets is optional")
    def test_reversed_metadata_multi_shard_huggingface(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.check_shards(tmp)

    def test_rejects_inconsistent_episode_and_frame_indices(self):
        import pyarrow as pa

        from dobot_nexus.data.lerobot.dataset import LocalLeRobotV21Dataset
        from tests.test_inline_source import dataset

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = dataset(root)
            for episodes, frames in (([0, 1, 0, 1], [0, 0, 1, 1]),
                                     ([0, 0, 1, 1], [0, 0, 0, 1]),
                                     ([0, 0, 0, 1], [0, 1, 2, 0]),
                                     ([0, 0, 2, 2], [0, 1, 0, 1])):
                table = pa.Table.from_pylist(
                    [
                        dict(row, episode_index=e, frame_index=f)
                        for row, e, f in zip(rows, episodes, frames, strict=True)
                    ]
                )
                with (
                    self.subTest(episodes=episodes, frames=frames),
                    mock.patch.dict(
                        "sys.modules",
                        datasets=SimpleNamespace(
                            load_dataset=mock.Mock(return_value=_ParquetTable(table))
                        ),
                    ),
                    self.assertRaises(ValueError),
                ):
                    LocalLeRobotV21Dataset(
                        root=root,
                        info={"features": {"image": {"dtype": "image"}}},
                        action_key="action",
                        action_horizon=1,
                        tolerance_s=1e-4,
                    )


class DatasetImageTest(unittest.TestCase):
    def test_image_uint8_converts_bf16_chw_with_width_four(self):
        from dobot_nexus.data.images import image_uint8
        rgb = torch.zeros(3, 8, 4, dtype=torch.bfloat16)
        rgb[1] = 1
        result = image_uint8(rgb)
        self.assertEqual(result.shape, (8, 4, 3))
        np.testing.assert_array_equal(result[3, 1], [0, 255, 0])

    def test_image_paths_must_be_local_dataset_files(self):
        from PIL import Image

        from dobot_nexus.data.images import image_uint8
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            root.mkdir()
            inside = root / "inside.png"
            Image.new("RGB", (3, 2)).save(inside)
            self.assertEqual(image_uint8({"path": inside.name}, root=root).shape, (2, 3, 3))
            outside = root.parent / "outside.png"
            outside.write_bytes(inside.read_bytes())
            (root / "escape").symlink_to(outside)
            (root / "dir-link").symlink_to(root, target_is_directory=True)
            for name in (str(inside), str(outside), "../outside.png", "escape",
                         "dir-link/inside.png", ".", "missing"):
                with self.subTest(path=name), self.assertRaisesRegex(ValueError, "dataset root"):
                    image_uint8({"path": name}, root=root)


if __name__ == "__main__":
    unittest.main()
