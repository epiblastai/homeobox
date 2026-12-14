"""Publish LanceDB reference tables to a Hugging Face dataset repo.

Each build app owns one dataset repo. LanceDB reads ``hf://`` but does not write
it, so a build:

1. checks the snapshot the repo already holds by reading it over ``hf://``;
2. downloads the repo, so the new build is written as a new version of each
   table and the old versions (and their tags) stay readable;
3. writes the tables locally and uploads the folder, data files first and the
   table manifests last, then tags the last commit on the Hub with the snapshot
   name.

Unchanged files are not uploaded again: the Hub stores files by content.

Reads and writes use the ``HF_TOKEN`` environment variable.
"""

from __future__ import annotations

import fnmatch
from pathlib import Path

import lancedb
from huggingface_hub import (
    CommitOperationAdd,
    CommitOperationDelete,
    HfApi,
    snapshot_download,
)


def hf_uri(repo_id: str) -> str:
    return f"hf://datasets/{repo_id}"


def repo_exists(repo_id: str) -> bool:
    return HfApi().repo_exists(repo_id, repo_type="dataset")


def remote_db(repo_id: str) -> lancedb.DBConnection | None:
    """The repo's tables, read over ``hf://``, or None if the repo does not exist."""
    if not repo_exists(repo_id):
        return None
    return lancedb.connect(hf_uri(repo_id))


def download(repo_id: str, local_dir: Path) -> lancedb.DBConnection:
    """Download the repo into ``local_dir`` (if it exists) and open it as a LanceDB."""
    local_dir.mkdir(parents=True, exist_ok=True)
    if repo_exists(repo_id):
        snapshot_download(repo_id, repo_type="dataset", local_dir=local_dir)
    return lancedb.connect(str(local_dir))


# What makes a table version visible: its manifest, and the tags naming versions.
# Uploaded after everything else, so no reader finds a version whose files are
# not on the Hub yet.
_POINTERS = ["*.lance/_versions/**", "*.lance/_refs/**", "README.md"]
# snapshot_download's own bookkeeping, not part of the dataset.
_BOOKKEEPING = [".cache/**"]


def publish(
    local_dir: Path,
    repo_id: str,
    tag: str,
    *,
    card: str | None = None,
    private: bool = False,
    prune: bool = False,
) -> str:
    """Upload ``local_dir`` to the repo, tag the result ``tag``, and return its commit URL.

    A large folder is uploaded as several commits, so the data files go first and
    the manifests and tags last, in a commit of their own. With ``prune``, table
    files deleted locally (old versions cleaned up) leave the repo in that last
    commit too.
    """
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    if card is not None:
        (local_dir / "README.md").write_text(card)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=local_dir,
        commit_message=f"Build {tag}: data",
        ignore_patterns=_BOOKKEEPING + _POINTERS,
    )
    # One commit, so the new versions and the deletions land together.
    operations: list = [
        CommitOperationAdd(path.relative_to(local_dir).as_posix(), path)
        for path in _files(local_dir)
        if _matches(path.relative_to(local_dir).as_posix(), _POINTERS)
    ]
    if prune:
        local = {path.relative_to(local_dir).as_posix() for path in _files(local_dir)}
        operations += [
            CommitOperationDelete(name)
            for name in api.list_repo_files(repo_id, repo_type="dataset")
            if _matches(name, ["*.lance/**"]) and name not in local
        ]
    commit = api.create_commit(
        repo_id, operations, repo_type="dataset", commit_message=f"Build {tag}"
    )
    # A rebuild of the same snapshot (``force``) moves the tag to the new commit.
    if tag in _tags(api, repo_id):
        api.delete_tag(repo_id, tag=tag, repo_type="dataset")
    api.create_tag(repo_id, tag=tag, revision=commit.oid, repo_type="dataset")
    return commit.commit_url


def _files(local_dir: Path) -> list[Path]:
    return [
        path
        for path in sorted(local_dir.rglob("*"))
        if path.is_file() and not _matches(path.relative_to(local_dir).as_posix(), _BOOKKEEPING)
    ]


def _matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _tags(api: HfApi, repo_id: str) -> set[str]:
    refs = api.list_repo_refs(repo_id, repo_type="dataset")
    return {t.name for t in refs.tags}
