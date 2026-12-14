"""Publish LanceDB reference tables to a Hugging Face dataset repo.

Each build app owns one dataset repo. LanceDB reads ``hf://`` but does not write
it, so a build:

1. checks the snapshot the repo already holds by reading it over ``hf://``;
2. downloads the repo, so the new build is written as a new version of each
   table and the old versions (and their tags) stay readable;
3. writes the tables locally and uploads the folder as one commit, tagged on
   the Hub with the snapshot name.

Unchanged files are not uploaded again: the Hub stores files by content.

Reads and writes use the ``HF_TOKEN`` environment variable.
"""

from __future__ import annotations

from pathlib import Path

import lancedb
from huggingface_hub import HfApi, snapshot_download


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


def publish(
    local_dir: Path, repo_id: str, tag: str, *, card: str | None = None, private: bool = False
) -> str:
    """Upload ``local_dir`` to the repo as one commit tagged ``tag``; return the commit URL."""
    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    if card is not None:
        (local_dir / "README.md").write_text(card)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=local_dir,
        commit_message=f"Build {tag}",
        # snapshot_download's own bookkeeping, not part of the dataset.
        ignore_patterns=[".cache/**"],
    )
    # A rebuild of the same snapshot (``force``) moves the tag to the new commit.
    if tag in _tags(api, repo_id):
        api.delete_tag(repo_id, tag=tag, repo_type="dataset")
    api.create_tag(repo_id, tag=tag, revision=commit.oid, repo_type="dataset")
    return commit.commit_url


def _tags(api: HfApi, repo_id: str) -> set[str]:
    refs = api.list_repo_refs(repo_id, repo_type="dataset")
    return {t.name for t in refs.tags}
