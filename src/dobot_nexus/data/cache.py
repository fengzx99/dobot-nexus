from __future__ import annotations

import fcntl
import os
import shutil
import stat
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def file_lock(
    path: str | Path,
    *,
    timeout_s: float = 3600.0,
    poll_interval_s: float = 0.2,
) -> Iterator[None]:
    """Acquire a process-safe advisory lock without leaving partial cache files."""
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Timed out waiting for data cache lock: {lock_path}."
                    ) from None
                time.sleep(poll_interval_s)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def nexus_cache_root():
    default = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "dobot_nexus"
    configured = Path(os.environ.get("NEXUS_CACHE_DIR") or default).expanduser().absolute()
    # The caller selects the cache location. Resolve platform aliases in its parent,
    # then open the cache directory itself and all descendants without following links.
    return configured.parent.resolve() / configured.name


@contextmanager
def directory_fd(path, *, parent_fd=None, create=True):
    """Open each directory without following links, optionally creating missing components."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    if parent_fd is None:
        directory = os.open(path.anchor, flags)
        parts = path.parts[1:]
    else:
        directory = os.dup(parent_fd)
        parts = path.parts
    try:
        for part in parts:
            try:
                child = os.open(part, flags, dir_fd=directory)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(part, 0o700, dir_fd=directory)
                except FileExistsError:
                    pass  # Another worker created it. Check its type when opening.
                child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory
    finally:
        os.close(directory)


def publish_file(source, directory, name):
    try:
        mode = os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(mode):
            raise ValueError(f"Invalid file in the local dataset cache: {name}")
        return
    tmp = f".nexus-{uuid4().hex}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                 dir_fd=directory)
    try:
        with os.fdopen(fd, "wb") as output:
            shutil.copyfileobj(source, output)
        os.replace(tmp, name, src_dir_fd=directory, dst_dir_fd=directory)
    finally:
        try:
            os.unlink(tmp, dir_fd=directory)
        except FileNotFoundError:
            pass
