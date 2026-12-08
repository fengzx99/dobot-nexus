"""Dataset-owned immutable video files and worker-owned decoder handles."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import weakref
from collections import OrderedDict
from importlib import import_module
from multiprocessing.util import Finalize
from pathlib import Path
from uuid import uuid4

from dobot_nexus.data.cache import directory_fd, nexus_cache_root, publish_file
from dobot_nexus.data.images import open_contained_file


def _file_identity(source):
    st = os.fstat(source.fileno())
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


class DatasetVideoFiles:
    """One private copy per source identity, shared by all workers for this dataset."""

    def __init__(self, root):
        root_id = hashlib.sha256(os.fsencode(root.resolve())).hexdigest()
        parent = nexus_cache_root() / "lerobot/videos"
        self.directory = parent / f"{root_id}-{uuid4().hex}"
        with directory_fd(parent) as fd:
            os.mkdir(self.directory.name, 0o700, dir_fd=fd)
        self.owner_pid = os.getpid()
        self._cleanup = Finalize(self, shutil.rmtree, args=(self.directory,), exitpriority=5)

    def __getstate__(self):
        # Spawned workers receive the path. Only the creating process owns its lifetime.
        return {**vars(self), "_cleanup": None}

    def close(self):
        if self._cleanup is not None and self.owner_pid == os.getpid():
            self._cleanup()

    def path_for(self, source, relative, identity):
        key = json.dumps([str(relative), *identity]).encode()
        name = hashlib.sha256(key).hexdigest() + relative.suffix
        with directory_fd(self.directory, create=False) as fd:
            lock = os.open(name + ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
                           0o600, dir_fd=fd)
            with os.fdopen(lock, "rb") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                publish_file(source, fd, name)
                if _file_identity(source) != identity:
                    os.unlink(name, dir_fd=fd)
                    raise ValueError(f"Dataset video changed while opening {relative}")
        return self.directory / name


def _clear_decoders(entries):
    while entries:
        _, decoder = entries.popitem()[1]
        if decoder is not None:
            decoder.clear()


class WorkerVideoCache:
    """Bound live decoders independently of the shared dataset files."""

    capacity = 8

    def __init__(self):
        self.pid = os.getpid()
        self.entries = OrderedDict()
        self._finalizer = Finalize(self, _clear_decoders, args=(self.entries,), exitpriority=10)

    def close(self):
        if self.pid == os.getpid():
            self._finalizer()
        else:
            _clear_decoders(self.entries)

    def decode(self, files, source, relative, timestamp, tolerance, backend):
        video = import_module("lerobot.datasets.video_utils")
        identity = _file_identity(source)
        key = (relative, identity)
        if key in self.entries:
            self.entries.move_to_end(key)
        else:
            if len(self.entries) == self.capacity:
                _, decoder = self.entries.popitem(last=False)[1]
                if decoder is not None:
                    decoder.clear()
            path = files.path_for(source, relative, identity)
            decoder = None
            if backend == "torchcodec" and hasattr(video, "VideoDecoderCache"):
                decoder = video.VideoDecoderCache()
            self.entries[key] = path, decoder

        path, decoder = self.entries[key]
        if decoder is not None:
            return video.decode_video_frames_torchcodec(
                path, [timestamp], tolerance, decoder_cache=decoder
            )
        return video.decode_video_frames(path, [timestamp], tolerance, backend)


class _BoundedDecoderEntries(OrderedDict):
    """LeRobot holds its cache lock around both lookup and insertion."""

    def __getitem__(self, key):
        entry = super().__getitem__(key)
        self.move_to_end(key)
        return entry

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        if len(self) > WorkerVideoCache.capacity:
            _, (decoder, handle) = self.popitem(last=False)
            # TorchCodec returns the decoder to the caller outside the cache lock.
            try:
                weakref.finalize(decoder, handle.close)
            except TypeError:
                # For non-weakrefable types, only release the cache's references.
                pass


class ContainedVideoMetadata:
    """Give the delegated reader stable paths to files opened inside its dataset."""

    def __init__(self, metadata, root, template):
        self.metadata = metadata
        self.root = root
        self.template = template
        self.files = DatasetVideoFiles(root)

    def __getattr__(self, key):
        return getattr(object.__getattribute__(self, "metadata"), key)

    def get_video_file_path(self, episode, key):
        resolver = getattr(self.metadata, "get_video_file_path", None)
        if resolver is not None:
            path = Path(resolver(episode, key))
        else:
            template = self.template or getattr(self.metadata, "video_path", None)
            if not template:
                raise ValueError("Missing LeRobot v3 video path")
            fields = {"video_key": key, "episode_index": episode}
            episodes = getattr(self.metadata, "episodes", None)
            if episodes is not None:
                row = episodes[episode]
                fields.update({name: row[f"videos/{key}/{name}"]
                               for name in ("chunk_index", "file_index")
                               if f"videos/{key}/{name}" in row})
            try:
                path = Path(template.format(**fields))
            except KeyError as exc:
                raise ValueError(f"Missing LeRobot v3 video shard field {exc}") from exc
        if ".." in path.parts:
            raise ValueError("Video path must stay inside the dataset root")
        resolved = (self.root / path).resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("Video path escapes the dataset root")
        path = resolved.relative_to(self.root)
        with open_contained_file(self.root, path) as source:
            return self.files.path_for(source, path, _file_identity(source))


def bound_default_video_decoders():
    """Keep the delegated v3 reader's process-local TorchCodec cache bounded."""
    video = import_module("lerobot.datasets.video_utils")
    cache = getattr(video, "_default_decoder_cache", None)
    if cache is not None and not isinstance(cache._cache, _BoundedDecoderEntries):
        with cache._lock:
            if not isinstance(cache._cache, _BoundedDecoderEntries):
                cache._cache = _BoundedDecoderEntries(cache._cache)
