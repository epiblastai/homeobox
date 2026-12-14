from build_apps import hf


class FakeApi:
    """Records the calls hf.publish makes."""

    def __init__(self, remote_files=(), tags=()):
        self.remote_files = list(remote_files)
        self.tags = set(tags)
        self.calls = []

    def create_repo(self, *args, **kwargs):
        pass

    def upload_folder(self, **kwargs):
        self.calls.append(("upload_folder", kwargs))

    def list_repo_files(self, repo_id, repo_type):
        return self.remote_files

    def create_commit(self, repo_id, operations, **kwargs):
        self.calls.append(("create_commit", operations))

        class Commit:
            oid = "abc123"
            commit_url = "https://hf.co/commit/abc123"

        return Commit()

    def list_repo_refs(self, repo_id, repo_type):
        class Tag:
            def __init__(self, name):
                self.name = name

        class Refs:
            tags = [Tag(t) for t in self.tags]

        return Refs()

    def delete_tag(self, repo_id, tag, repo_type):
        self.calls.append(("delete_tag", tag))

    def create_tag(self, repo_id, tag, revision, repo_type):
        self.calls.append(("create_tag", tag, revision))


def make_repo(root):
    files = [
        ".cache/huggingface/download/x.metadata",
        "t.lance/data/new.lance",
        "t.lance/_indices/i/page.lance",
        "t.lance/_versions/2.manifest",
        "t.lance/_refs/tags/snap-2.json",
    ]
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


def test_publish_uploads_data_before_manifests(tmp_path, monkeypatch):
    make_repo(tmp_path)
    api = FakeApi(
        remote_files=["README.md", "t.lance/data/old.lance", "t.lance/_versions/2.manifest"],
        tags={"snap-2"},
    )
    monkeypatch.setattr(hf, "HfApi", lambda: api)

    url = hf.publish(tmp_path, "org/repo", "snap-2", card="card", prune=True)

    assert url == "https://hf.co/commit/abc123"
    (_, data), (_, operations), *tagging = api.calls
    # Data first, with neither the manifests and tags nor download bookkeeping.
    assert set(data["ignore_patterns"]) >= {".cache/**", "*.lance/_versions/**"}
    # Then one commit: manifests, tags and card added, the dropped file deleted.
    added = sorted(op.path_in_repo for op in operations if hasattr(op, "path_or_fileobj"))
    deleted = sorted(op.path_in_repo for op in operations if not hasattr(op, "path_or_fileobj"))
    assert added == ["README.md", "t.lance/_refs/tags/snap-2.json", "t.lance/_versions/2.manifest"]
    assert deleted == ["t.lance/data/old.lance"]
    # The rebuilt snapshot's tag moves to the new commit.
    assert tagging == [("delete_tag", "snap-2"), ("create_tag", "snap-2", "abc123")]


def test_publish_without_prune_deletes_nothing(tmp_path, monkeypatch):
    make_repo(tmp_path)
    api = FakeApi(remote_files=["t.lance/data/old.lance"])
    monkeypatch.setattr(hf, "HfApi", lambda: api)

    hf.publish(tmp_path, "org/repo", "snap-2")

    (_, operations) = api.calls[1]
    assert all(hasattr(op, "path_or_fileobj") for op in operations)
