import json
import stat
import sys
from types import SimpleNamespace

import pytest

from polycomb import cli, ensembl_tables, references
from polycomb.genes import resolve_genes


@pytest.fixture
def no_env(monkeypatch):
    """No reference is set in the environment (conftest sets them all)."""
    for ref in references.REFERENCES.values():
        monkeypatch.delenv(ref.uri_var, raising=False)
        monkeypatch.delenv(ref.storage_options_var, raising=False)


def test_default_is_the_hugging_face_dataset(no_env):
    where = references.location("pubchem")
    assert where == references.Location(
        "hf://datasets/epiblastai/polycomb-pubchem", None, "default"
    )


def test_config_overrides_default_and_env_overrides_config(no_env, monkeypatch, tmp_path):
    references.set_location("cellosaurus", "s3://bucket/cellosaurus", {"region": "us-east-1"})

    where = references.location("cellosaurus")
    assert where.uri == "s3://bucket/cellosaurus"
    assert json.loads(where.storage_options) == {"region": "us-east-1"}
    assert where.source == "config"
    assert references.location("ensembl").source == "default"  # other entries untouched

    monkeypatch.setenv("POLYCOMB_CELLOSAURUS_DB", str(tmp_path / "from_env"))
    assert references.location("cellosaurus") == references.Location(
        str(tmp_path / "from_env"), None, "env"
    )


def test_config_file_is_owner_only_and_keeps_other_keys(no_env):
    path = references.CONFIG_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"something_else": 1}))

    references.set_location("ensembl", "/data/ensembl")

    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text()) == {
        "something_else": 1,
        "references": {"ensembl": {"uri": "/data/ensembl"}},
    }


def test_relative_paths_are_stored_absolute(no_env, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    references.set_location("ensembl", "copies/ensembl")
    assert references.location("ensembl").uri == str(tmp_path / "copies" / "ensembl")


def test_unset_goes_back_to_the_default(no_env):
    references.set_location("ensembl", "/data/ensembl")

    assert references.unset_location("ensembl") is True
    assert references.location("ensembl").source == "default"
    assert references.unset_location("ensembl") is False


def test_unknown_reference_is_rejected(no_env):
    with pytest.raises(ValueError, match="Unknown reference"):
        references.set_location("chembl", "/data/chembl")


def test_resolvers_read_the_configured_location(ensembl_db, no_env):
    references.set_location("ensembl", ensembl_db)

    report = resolve_genes(["TP53"])

    assert report.results[0].resolved_value == "ENSG00000141510"
    assert references.location(ensembl_tables.REFERENCE).source == "config"


def test_cli_set_show_unset(no_env, capsys):
    assert (
        cli.main(
            [
                "references",
                "set",
                "pubchem",
                "s3://bucket/pubchem",
                "--storage-options-json",
                '{"region": "auto"}',
            ]
        )
        == 0
    )
    capsys.readouterr()  # drop the output of set
    assert cli.main(["references", "show", "--json"]) == 0
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)}
    assert rows["pubchem"] == {
        "name": "pubchem",
        "uri": "s3://bucket/pubchem",
        "source": "config",
        "storage_options": {"region": "auto"},
    }
    assert rows["ensembl"]["source"] == "default"

    assert cli.main(["references", "unset", "pubchem"]) == 0
    assert references.location("pubchem").source == "default"


def test_cli_set_notes_a_shadowing_env_var(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("POLYCOMB_ENSEMBL_DB", str(tmp_path / "env"))

    cli.main(["references", "set", "ensembl", "/data/ensembl"])

    assert "POLYCOMB_ENSEMBL_DB is set and takes precedence" in capsys.readouterr().out


def test_cli_download_fetches_the_dataset_and_sets_the_config(no_env, monkeypatch, tmp_path):
    calls = []

    def fake_snapshot_download(repo_id, **kwargs):
        calls.append((repo_id, kwargs))

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_snapshot_download)
    )

    assert cli.main(["references", "download", "cellosaurus", str(tmp_path / "cello")]) == 0

    assert calls == [
        (
            "epiblastai/polycomb-cellosaurus",
            {"repo_type": "dataset", "local_dir": tmp_path / "cello"},
        )
    ]
    assert references.location("cellosaurus").uri == str(tmp_path / "cello")


def test_cli_download_no_set_leaves_the_config_alone(no_env, monkeypatch, tmp_path):
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=lambda *a, **k: None)
    )

    cli.main(["references", "download", "pubchem", str(tmp_path / "pc"), "--no-set"])

    assert references.location("pubchem").source == "default"
