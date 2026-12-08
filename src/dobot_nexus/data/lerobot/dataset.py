from __future__ import annotations

import json
import os
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, is_dataclass, replace
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

from dobot_nexus.data.images import image_uint8, open_contained_file
from dobot_nexus.data.lerobot.metadata import format_version, load_info, load_jsonl

from .hub import (
    has_parquet_data,
    is_commit_sha,
    is_local_dataset,
    materialize_hub_snapshot,
    native_cache,
    open_snapshot_file,
    probe_native_cache,
    revision_cache_root,
)
from .hub import hub_info_snapshot as _hub_info_snapshot
from .video import (
    ContainedVideoMetadata,
    DatasetVideoFiles,
    WorkerVideoCache,
    bound_default_video_decoders,
)


def _lerobot_dataset_module():
    try:
        return import_module("lerobot.datasets.lerobot_dataset")
    except ModuleNotFoundError:
        try:
            return import_module("lerobot.common.datasets.lerobot_dataset")
        except ModuleNotFoundError as exc:
            raise ImportError("Install lerobot to read this LeRobot dataset.") from exc


class LeRobotSource(torch.utils.data.Dataset):
    """Version-aware LeRobot source that returns raw frames and action chunks."""

    def __init__(
        self,
        *,
        data_path: str,
        action_key: str,
        language_key: str | None,
        action_horizon: int,
        format_version_name: str,
        fps: int | None,
        tolerance_s: float,
        revision: str | None = None,
    ) -> None:
        requested = format_version(format_version_name)
        if requested not in {"auto", "v2.1", "v3.0"}:
            raise ValueError(
                f"Unsupported data.format_version {format_version_name!r}. "
                "Expected auto, 2.1, 3, or 3.0 (optionally prefixed with v)."
            )
        path = Path(data_path).expanduser()
        local = is_local_dataset(data_path, revision)
        self.is_local = local
        hub_snapshot = None if local else _hub_info_snapshot(data_path, requested, revision)
        root = path.resolve() if local else hub_snapshot
        self.resolved_revision = hub_snapshot.name if hub_snapshot is not None else None
        info = None
        if hub_snapshot is not None:
            with open_snapshot_file(hub_snapshot, hub_snapshot / "meta/info.json") as stream:
                info = json.load(stream)
            if not isinstance(info, dict):
                raise ValueError(f"Expected dataset metadata in {hub_snapshot}/meta/info.json")
        if not local and (hub_snapshot is None or not has_parquet_data(hub_snapshot)):
            native, pin = probe_native_cache(data_path, self.resolved_revision or revision, info)
            if native is not None:
                root, self.resolved_revision, hub_snapshot = native, pin, None
        if root is not None:
            if info is None:
                info = load_info(root)
            native_fps = info.get("fps")
        else:
            factory = _lerobot_dataset_module().LeRobotDatasetMetadata
            options = {"revision": revision} if revision is not None else {}
            metadata = factory(repo_id=data_path, **options)
            root, self.resolved_revision = native_cache(metadata, revision, repo_id=data_path)
            if revision is not None and root is None:
                # An unversioned native root cannot establish which samples produced this pin.
                version = format_version(metadata.info.get("codebase_version"))
                if version not in {"v2.1", "v3.0"}:
                    raise ValueError(f"Unsupported LeRobot dataset format {version!r}.")
                root = revision_cache_root(data_path, version, revision)
                metadata = factory(repo_id=data_path, revision=revision, root=root)
                if getattr(metadata, "revision", revision) != revision:
                    raise ValueError(f"LeRobot could not open dataset revision {revision!r}")
                if is_commit_sha(revision):
                    self.resolved_revision = revision
            info = metadata.info
            native_fps = metadata.fps
            revision = self.resolved_revision or revision or getattr(metadata, "revision", None)
            if root is None and is_commit_sha(revision):
                self.resolved_revision = revision
        declared = info.get("codebase_version", info.get("version"))
        detected = format_version(declared, allow_v3_alias=local)
        if (not local or detected != "unknown") and requested not in {"auto", detected}:
            raise ValueError(
                f"LeRobot format mismatch: configured={requested}, detected={detected}."
            )
        if (declared is not None or not local) and detected not in {"v2.1", "v3.0"}:
            raise ValueError(f"Unsupported LeRobot dataset format {detected!r}.")
        if type(native_fps) is not int or native_fps <= 0:
            raise ValueError("LeRobot metadata must declare a positive integer fps.")
        if fps is not None and (type(fps) is not int or fps != native_fps):
            raise ValueError(f"data.fps={fps!r} must match the native LeRobot fps={native_fps}.")
        if hub_snapshot is not None:
            root = materialize_hub_snapshot(data_path, hub_snapshot, detected)
        if root is not None and detected == "v2.1":
            self.dataset = LocalLeRobotV21Dataset(
                root=root,
                info=info,
                action_key=action_key,
                action_horizon=action_horizon,
                tolerance_s=tolerance_s,
            )
        else:
            kwargs: dict[str, Any] = {"repo_id": data_path}
            if local:
                kwargs.update(repo_id=root.name, root=str(root))
            else:
                revision = self.resolved_revision or revision or detected
                kwargs.update(
                    revision=revision,
                    root=root or revision_cache_root(data_path, detected, revision),
                )
            kwargs.update(
                delta_timestamps={
                    action_key: [index / float(native_fps) for index in range(action_horizon)]
                },
                tolerance_s=tolerance_s,
            )
            self.dataset = _lerobot_dataset_module().LeRobotDataset(**kwargs)
        self.dataset_root = Path(getattr(self.dataset, "root", path)).resolve()
        self.resolved_fps = native_fps
        self.detected_format_version = detected
        self.language_key = language_key
        self._image_keys = []
        self._video_keys = ()
        if detected == "v3.0":
            self._prepare_v3_media(info)

    def _prepare_v3_media(self, info):
        dataset = self.dataset
        features = info.get("features", {})
        self._image_keys = [k for k, v in features.items() if v.get("dtype") == "image"]
        metadata = getattr(dataset, "meta", None)
        videos = getattr(metadata, "video_keys", ())
        declared = [k for k, v in features.items() if v.get("dtype") == "video"]
        self._video_keys = tuple(dict.fromkeys(
            declared + (list(videos) if isinstance(videos, (tuple, list)) else [])
        ))
        if getattr(dataset, "_lazy_loading", False) is True or (
            hasattr(dataset, "hf_dataset") and dataset.hf_dataset is None
        ):
            dataset._ensure_hf_dataset_loaded()
        table = getattr(dataset, "hf_dataset", None)
        if isinstance(getattr(table, "features", None), Mapping):
            table = _encoded_hf_table(table, self._image_keys)
            # LeRobot's Torch transform expects decoded PIL images. Keep image structs
            # encoded until __getitem__, while preserving its tensor conversion for actions.
            fmt = getattr(table, "format", {})
            if self._image_keys and fmt.get("type") == "custom":
                transform = partial(_transform_except_images, fmt["format_kwargs"]["transform"],
                                    tuple(self._image_keys))
                table = table.with_transform(transform, columns=fmt["columns"],
                                             output_all_columns=fmt["output_all_columns"])
            dataset.hf_dataset = table
        if self._video_keys:
            if table is None or "episode_index" not in table.column_names:
                raise ValueError("LeRobot v3 video lookup requires the frame's episode_index")
            self._episode_table = table.select_columns(["episode_index"]).with_format(None)
            dataset.meta = ContainedVideoMetadata(
                metadata, self.dataset_root, info.get("video_path")
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self._video_keys:
            episode = int(self._episode_table[index]["episode_index"])
            for key in self._video_keys:
                self.dataset.meta.get_video_file_path(episode, key)
            bound_default_video_decoders()
        item = self.dataset[index]
        for key in self._image_keys:
            item[key] = image_uint8(item[key], root=self.dataset_root)
        if "prompt" in item:
            return item
        if self.language_key is not None and item.get(self.language_key) is not None:
            item["prompt"] = item[self.language_key]
            return item
        if item.get("task") is not None:
            item["prompt"] = item["task"]
            return item
        task_index = item.get("task_index")
        tasks = getattr(getattr(self.dataset, "meta", None), "tasks", None)
        if task_index is not None and tasks is not None:
            task_index = int(task_index.item() if hasattr(task_index, "item") else task_index)
            item["prompt"] = (
                tasks.get(task_index, tasks.get(str(task_index)))
                if isinstance(tasks, dict)
                else tasks[task_index]
            )
        return item


@dataclass(frozen=True)
class _LocalV21Metadata:
    tasks: dict[int, str]


def _encoded_hf_feature(feature):
    """Keep the HF schema and container types, replacing active media decoders."""
    if isinstance(feature, Mapping):
        children = {key: _encoded_hf_feature(value) for key, value in feature.items()}
        if any(child is not feature[key] for key, child in children.items()):
            return type(feature)(children)
    elif isinstance(feature, (list, tuple)):
        children = [_encoded_hf_feature(value) for value in feature]
        if any(a is not b for a, b in zip(children, feature, strict=True)):
            return type(feature)(children)
    else:
        changes = {}
        for key in ("feature", "features"):
            child = getattr(feature, key, None)
            encoded = _encoded_hf_feature(child) if child is not None else None
            if encoded is not child:
                changes[key] = encoded
        if hasattr(feature, "decode") or hasattr(feature, "decode_example"):
            if not hasattr(feature, "decode"):
                raise ValueError(f"Cannot disable HF decoding for {type(feature).__name__}.")
            if feature.decode is not False:
                changes["decode"] = False
        if changes:
            try:
                if is_dataclass(feature):
                    return replace(feature, **changes)
                result = copy(feature)
                for key, value in changes.items():
                    setattr(result, key, value)
                return result
            except (TypeError, AttributeError, ValueError) as exc:
                raise ValueError(
                    f"Cannot disable HF decoding for {type(feature).__name__}."
                ) from exc
    return feature


def _transform_except_images(transform, image_keys, batch):
    images = {key: batch.pop(key) for key in image_keys if key in batch}
    return {**(transform(batch) if batch else {}), **images}


def _encoded_hf_table(table, image_keys):
    features = getattr(table, "features", {})
    if not features:
        return table
    from datasets import Image

    for key, feature in features.items():
        encoded = _encoded_hf_feature(feature)
        if encoded is not feature:
            table = table.cast_column(key, encoded)
        if isinstance(feature, Image) and key not in image_keys:
            image_keys.append(key)
    for key, feature in getattr(table, "features", {}).items():
        if _encoded_hf_feature(feature) is not feature:
            raise ValueError(f"HF column {key!r} still enables media decoding.")
    return table


class LocalLeRobotV21Dataset(torch.utils.data.Dataset):
    """Read immutable local LeRobot v2.1 data with current dependencies."""

    def __init__(
        self,
        *,
        root: Path,
        info: Mapping[str, Any],
        action_key: str,
        action_horizon: int,
        tolerance_s: float,
    ) -> None:
        try:
            from datasets import load_dataset
        except ModuleNotFoundError as exc:
            raise ImportError(
                "Local LeRobot v2.1 training requires `datasets`."
            ) from exc

        self.root = root
        self.info = dict(info)
        self.action_key = action_key
        self.action_horizon = action_horizon
        self.tolerance_s = tolerance_s
        self._video_cache = None
        self.video_keys = [
            str(key)
            for key, feature in self.info.get("features", {}).items()
            if feature.get("dtype") == "video"
        ]
        self.image_keys = [
            str(key)
            for key, feature in self.info.get("features", {}).items()
            if feature.get("dtype") == "image"
        ]
        if self.video_keys:
            try:
                from lerobot.datasets.video_utils import get_safe_default_codec
            except ModuleNotFoundError as exc:
                raise ImportError("LeRobot v2.1 video cameras require `lerobot`.") from exc
            self.video_backend = get_safe_default_codec()

        data_root = self.root / "data"
        if not data_root.is_dir():
            raise FileNotFoundError(f"LeRobot v2.1 data directory not found: {data_root}.")
        self.hf_dataset = load_dataset("parquet", data_dir=str(data_root), split="train")
        # HF Image normally opens path-backed cells while materializing a row.
        # Take ownership of that decode so every image path passes the dataset-root check.
        self.hf_dataset = _encoded_hf_table(self.hf_dataset, self.image_keys)
        if not self.video_keys and not self.image_keys:
            raise ValueError(
                "The local LeRobot v2.1 reader requires image or video camera features."
            )
        # Selecting columns before indexing avoids decoding future camera frames
        # when assembling an action chunk from image-backed datasets.
        self.action_dataset = self.hf_dataset.select_columns([self.action_key])

        episodes = load_jsonl(self.root / "meta" / "episodes.jsonl")
        lengths = {e["episode_index"]: e["length"] for e in episodes}
        if len(lengths) != len(episodes):
            raise ValueError("Duplicate episode_index in episodes.jsonl.")
        columns = ["episode_index"]
        if "frame_index" in self.hf_dataset.column_names:
            columns.append("frame_index")
        indices = self.hf_dataset.select_columns(columns)
        self.episode_bounds = {}
        # Iterate only scalar index columns, in the physical order used by __getitem__.
        for row, entry in enumerate(indices):
            episode = entry["episode_index"]
            start, end = self.episode_bounds.get(episode, (row, row))
            if end != row:
                raise ValueError(f"Split Parquet episode {episode}.")
            if "frame_index" in entry and entry["frame_index"] != row - start:
                raise ValueError(f"Non-contiguous frame_index in episode {episode}.")
            self.episode_bounds[episode] = (start, row + 1)
        if {e: end - start for e, (start, end) in self.episode_bounds.items()} != lengths:
            raise ValueError("Parquet episodes and lengths must exactly match episodes.jsonl.")

        tasks = {
            int(item["task_index"]): str(item["task"])
            for item in load_jsonl(self.root / "meta" / "tasks.jsonl")
        }
        self.meta = _LocalV21Metadata(tasks=tasks)
        self._video_files = DatasetVideoFiles(self.root) if self.video_keys else None

    def close(self):
        if self._video_cache is not None:
            self._video_cache.close()
            self._video_cache = None
        if self._video_files is not None:
            self._video_files.close()

    def __getstate__(self):
        return {**vars(self), "_video_cache": None}

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        idx = int(index)
        if idx < 0:
            idx += len(self)
        if not 0 <= idx < len(self):
            raise IndexError(index)
        item = dict(self.hf_dataset[idx])
        for key in self.image_keys:
            item[key] = image_uint8(item[key], root=self.root)
        episode_index = int(item["episode_index"])
        try:
            episode_start, episode_end = self.episode_bounds[episode_index]
        except KeyError as exc:
            raise KeyError(f"Unknown LeRobot episode_index={episode_index}.") from exc

        requested = idx + np.arange(self.action_horizon)
        action_indices = np.clip(requested, episode_start, episode_end - 1).tolist()
        action_rows = self.action_dataset[action_indices][self.action_key]
        item[self.action_key] = np.asarray(action_rows, dtype=np.float32)
        item[f"{self.action_key}_is_pad"] = requested >= episode_end

        if not self.video_keys:
            return item
        timestamp = float(item["timestamp"])
        episode_chunk = episode_index // int(self.info.get("chunks_size", 1000))
        video_template = str(self.info["video_path"])

        for video_key in self.video_keys:
            relative = video_template.format(
                episode_chunk=episode_chunk,
                video_key=video_key,
                episode_index=episode_index,
            )
            path = self._video_path(relative)
            with open_contained_file(self.root, path.relative_to(self.root.resolve())) as source:
                if self._video_cache is None or self._video_cache.pid != os.getpid():
                    if self._video_cache is not None:
                        self._video_cache.close()
                    self._video_cache = WorkerVideoCache()
                frames = self._video_cache.decode(
                    self._video_files, source, Path(relative), timestamp, self.tolerance_s,
                    self.video_backend,
                )
            item[video_key] = frames.squeeze(0)
        return item

    def _video_path(self, name: str) -> Path:
        relative = Path(name)
        root = self.root.resolve()
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"LeRobot video path must stay inside the dataset root: {name}")
        path = root
        for part in relative.parts:
            path = path / part
            if path.is_symlink():
                path = path.resolve()
                if not path.is_relative_to(root):
                    raise ValueError(f"LeRobot video path escapes the dataset root: {name}")
        if not path.is_file():
            raise FileNotFoundError(f"LeRobot video not found: {path}.")
        return path


def episode_indices(source, episode_ids):
    """Resolve a whole-episode subset without decoding images or action windows."""
    wanted = {int(value) for value in episode_ids}
    if not wanted:
        raise ValueError("episode_ids must be nonempty.")
    dataset = getattr(source, "dataset", source)
    bounds = getattr(dataset, "episode_bounds", None)
    metadata = Path(getattr(source, "dataset_root", ".")) / "meta/episodes.jsonl"
    table = getattr(dataset, "hf_dataset", None)
    if bounds is None and table is None and metadata.is_file():
        bounds, cursor = {}, 0
        for episode in load_jsonl(metadata):
            length = int(episode["length"])
            bounds[int(episode["episode_index"])] = (cursor, cursor + length)
            cursor += length
        if cursor != len(source):
            raise ValueError("Episode metadata does not describe the full source.")
    if bounds is not None:
        missing = wanted - set(bounds)
        indices = [i for episode in sorted(wanted & set(bounds)) for i in range(*bounds[episode])]
    else:
        if table is None:
            raise ValueError("Dataset must expose episode bounds or an episode_index column.")
        cached = getattr(dataset, "_episode_rows_by_id", None)
        if cached is None or cached[0] is not table:
            rows = {}
            for index, episode in enumerate(table["episode_index"]):
                rows.setdefault(int(episode), []).append(index)
            dataset._episode_rows_by_id = table, rows
        else:
            rows = cached[1]
        missing = [episode for episode in wanted if episode not in rows]
        indices = sorted(index for episode in wanted for index in rows.get(episode, ()))
    if missing:
        raise ValueError(f"Unknown episode IDs: {sorted(missing)}")
    return indices
