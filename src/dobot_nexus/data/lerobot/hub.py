"""Resolve Hub datasets and materialize revision-specific, contained local views."""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

from dobot_nexus.data.cache import directory_fd, nexus_cache_root, publish_file
from dobot_nexus.data.images import open_contained_file
from dobot_nexus.data.lerobot.metadata import format_version


def is_commit_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def is_local_dataset(data_path, revision):
    path = Path(data_path).expanduser()
    if revision is None:
        return path.is_absolute() or path.exists()
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("data.revision must be a nonempty Hub commit or ref")
    parts = str(data_path).split("/")
    if path.is_absolute() or len(parts) != 2 or any(p in {"", ".", ".."} for p in parts):
        raise ValueError("data.revision requires a Hub dataset ID of the form owner/repo")
    return False


def hub_info_snapshot(repo_id: str, requested_version: str, revision: str | None = None):
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        from huggingface_hub.utils import HfHubHTTPError
    except ImportError:
        return None
    if revision is not None:
        refs = (revision,)
    elif requested_version == "auto":
        refs = ("main", "v3.0", "v2.1")
    else:
        refs = (requested_version, "main")
    for ref in refs:
        kwargs = {"repo_type": "dataset", "revision": ref}
        try:
            info = hf_hub_download(repo_id, "meta/info.json", **kwargs)
        except (OSError, HfHubHTTPError):
            info = try_to_load_from_cache(repo_id, "meta/info.json", **kwargs)
        if isinstance(info, (str, Path)):
            # Resolving info.json itself would follow a blob symlink and lose the commit.
            snapshot = Path(info).parents[1].resolve()
            if snapshot.parent.name != "snapshots" or not is_commit_sha(snapshot.name):
                raise ValueError(f"Hub metadata did not resolve to a commit snapshot: {snapshot}")
            if is_commit_sha(revision) and snapshot.name != revision:
                raise ValueError(f"Hub snapshot {snapshot.name} disagrees with revision {revision}")
            return snapshot
    return None


def _receipt(root, relative):
    path = Path(".cache/huggingface/download") / (str(relative) + ".metadata")
    with open_contained_file(root, path) as stream:
        commit, etag, timestamp = stream.read().decode().splitlines()
    when = float(timestamp)
    if not is_commit_sha(commit) or not math.isfinite(when) or when <= 0:
        raise ValueError(f"Invalid Hub receipt for {relative}")
    if etag.startswith('"') and etag.endswith('"'):
        etag = etag[1:-1]
    if not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", etag):
        raise ValueError(f"Invalid Hub ETag for {relative}")
    return commit, etag, when


def _verify_digest(stream, etag):
    if len(etag) == 40:
        size = os.fstat(stream.fileno()).st_size
        digest = hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    else:
        digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    if digest.hexdigest() != etag:
        raise ValueError("File content disagrees with its Hub receipt")


def _native_info(root):
    with open_contained_file(root, "meta/info.json") as stream:
        return json.load(stream)


def has_parquet_data(root):
    return any(path.is_file() for path in (root / "data").rglob("*.parquet"))


def _native_files(root):
    files = set()
    def raise_error(error):
        raise error

    for directory, dirs, names in os.walk(root, onerror=raise_error):
        parent = Path(directory)
        for name in (*dirs, *names):
            if (parent / name).is_symlink():
                raise ValueError(f"Unexpected symlink in native dataset: {parent / name}")
        if not parent.is_relative_to(root / ".cache"):
            files.update((parent / name).relative_to(root) for name in names)
    return files


def _verify_native_view(root, view, files, commit, *, publish):
    if not publish and _native_files(view) != files:
        raise ValueError("Native dataset files disagree with the commit-specific view")
    with directory_fd(view, create=False) as view_fd:
        for relative in files:
            revision, etag, when = _receipt(root, relative)
            if revision != commit:
                raise ValueError(f"Mixed native dataset revisions at {relative}")
            with open_contained_file(root, relative) as source:
                if len(etag) == 40 and os.fstat(source.fileno()).st_mtime > when + 1:
                    raise ValueError(f"Stale Hub receipt for {relative}")
                if publish:
                    with directory_fd(relative.parent, parent_fd=view_fd) as target:
                        publish_file(source, target, relative.name)
                else:
                    _verify_digest(source, etag)
            # Verify the exact bytes that will be consumed, including on a cache hit.
            with open_contained_file(view, relative) as stored:
                _verify_digest(stored, etag)
                if publish:
                    os.fchmod(stored.fileno(), 0o400)


def _native_cache(repo_id, configured, requested_revision, expected_info):
    if not isinstance(configured, (str, Path)):
        return None, None
    root = Path(configured).expanduser().resolve()
    info = Path("meta/info.json")
    if not (root / info).is_file() or not has_parquet_data(root):
        return None, None
    files = _native_files(root)
    try:
        actual = _native_info(root)
        if not isinstance(actual, dict) or (
            expected_info is not None and actual != json.loads(json.dumps(expected_info))
        ):
            return None, None
    except (OSError, UnicodeError, ValueError):
        return None, None

    try:
        commit, _, _ = _receipt(root, info)
        if requested_revision is not None and requested_revision != commit:
            return None, None
        version = format_version(actual.get("codebase_version"), allow_v3_alias=False)
        if version not in {"v2.1", "v3.0"}:
            return None, None
        view = revision_cache_root(repo_id, version, commit)
        with directory_fd(view.parent) as parent:
            if not view.exists():
                # Publish the whole verified tree together. A failed check never exposes
                # a partial dataset to a reader or another rank.
                with TemporaryDirectory(dir=view.parent, prefix=".native-") as tmp:
                    stage = Path(tmp)
                    _verify_native_view(root, stage, files, commit, publish=True)
                    if _native_info(stage) != actual:
                        raise ValueError("Native metadata changed during verification")
                    try:
                        os.rename(stage.name, view.name, src_dir_fd=parent, dst_dir_fd=parent)
                        return view, commit
                    except OSError as exc:
                        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                            raise
            _verify_native_view(root, view, files, commit, publish=False)
            if _native_info(view) != actual:
                raise ValueError("Native metadata differs from the commit-specific view")
        return view, commit
    except (UnicodeError, ValueError):
        # A floating single-process run can use unversioned native data.
        return (root, None) if requested_revision is None else (None, None)


def native_cache(metadata, requested_revision, *, repo_id=None):
    root = getattr(metadata, "root", None)
    if repo_id is None:
        repo_id = metadata.repo_id
    return _native_cache(repo_id, root, requested_revision, metadata.info)


def _native_root(repo_id):
    from huggingface_hub.constants import HF_HOME
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    home = Path(os.environ.get("HF_LEROBOT_HOME", Path(HF_HOME) / "lerobot")).expanduser()
    return home / repo_id


def probe_native_cache(repo_id, revision, expected_info):
    """Inspect the native cache without constructing a version-specific reader."""
    try:
        root = _native_root(repo_id)
    except ImportError:
        return None, None
    return _native_cache(repo_id, root, revision, expected_info)


def hub_metadata_commit(repo_id, version, revision):
    """Select a commit before workers validate or index any samples."""
    snapshot = hub_info_snapshot(repo_id, format_version(version), revision)
    if snapshot is not None:
        return snapshot.name
    # A receipt for info.json identifies a candidate. Every rank must still open and
    # verify the complete dataset for this exact commit before training.
    if revision is None:
        try:
            root, relative = _native_root(repo_id), Path("meta/info.json")
            commit, etag, _ = _receipt(root, relative)
            with open_contained_file(root, relative) as stream:
                _verify_digest(stream, etag)
            return commit
        except (ImportError, OSError, ValueError):
            pass
    raise ValueError("Distributed Hub training requires a pinned data.revision commit")


def open_snapshot_file(snapshot, entry):
    repo = snapshot.parents[1]
    source = entry
    if entry.is_symlink():
        source = entry.resolve(strict=True)
        if snapshot.parent.name != "snapshots" or source.parent != repo / "blobs":
            raise ValueError(f"Invalid Hub snapshot blob link: {entry}")
    return open_contained_file(repo, source.relative_to(repo))


def revision_cache_root(repo_id, version, revision):
    base = nexus_cache_root()
    return base / "lerobot" / version / ("repo-" + quote(repo_id, safe="")) / (
        "rev-" + quote(revision, safe="")
    )


def materialize_hub_snapshot(repo_id, metadata_snapshot, version):
    """Prepare a complete local reader root from the snapshot pinned by its metadata."""
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        repo_id=repo_id, repo_type="dataset", revision=metadata_snapshot.name
    )).resolve()
    if snapshot != metadata_snapshot.resolve():
        raise ValueError("Hub dataset snapshot disagrees with its metadata revision")
    if version == "v2.1" and not any(path.is_symlink() for path in snapshot.rglob("*")):
        return snapshot

    view = revision_cache_root(repo_id, version, snapshot.name)
    with directory_fd(view) as view_fd:
        for entry in snapshot.rglob("*"):
            if not entry.is_symlink() and entry.is_dir():
                continue
            relative = entry.relative_to(snapshot)
            with (
                open_snapshot_file(snapshot, entry) as source,
                directory_fd(relative.parent, parent_fd=view_fd) as directory,
            ):
                publish_file(source, directory, relative.name)
                if not os.path.samestat(os.fstat(directory), (view / relative.parent).stat()):
                    raise ValueError("Local Hub dataset copy directory changed during publish")
    return view
