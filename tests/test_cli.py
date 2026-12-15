"""Tests for the read-only ``hox`` CLI."""

import importlib.util
import json
import os
import stat
import warnings

import lancedb
import obstore
import pyarrow as pa
import pytest
import tomllib

from homeobox.atlas import RaggedAtlas
from homeobox.cli import main, split_positionals
from homeobox.cli._config import AtlasEntry, dump_config, load_config
from homeobox.cli._errors import HoxError
from homeobox.cli._render import format_cell, json_cell
from homeobox.schema import DatasetSchema
from homeobox.schema.codegen import emit_to_file
from homeobox.schema.ir import load_yaml

SCHEMA_YAML = """
schema:
  name: cli_test
enums:
  Kind:
    values:
      A: a
      B: b
      C: c
obs_tables:
  - name: CellSchema
    fields:
      - name: kind
        type: Kind | None
        default: null
      - name: tags
        type: list[str] | None
        default: null
      - name: note
        type: str | None
        default: null
      - name: publication_uid
        type: str | None
        default: null
        registry_key: { target_schema: PublicationSchema }
      - name: gene_expression
        type: SparseZarrPointer | None
        default: null
        pointer:
          feature_space: gene_expression
          feature_registry_schema: GeneSchema
feature_registry_tables:
  - name: GeneSchema
    fields:
      - name: gene_name
        type: str
fk_registry_tables:
  - name: PublicationSchema
    fields:
      - name: doi
        type: str
"""


def _cells(table, n: int, start: int = 0) -> pa.Table:
    rows = [
        {
            "uid": f"c{i}",
            "dataset_uid": "d1",
            "kind": "a" if i % 3 else "b",
            "tags": [f"t{j}" for j in range(i % 6)],
            "note": "x" * 100 if i == 0 else f"note {i}",
            "publication_uid": "p1",
            "gene_expression": {
                "zarr_group": "g1",
                "start": i * 10,
                "end": i * 10 + 5,
                "zarr_row": i,
            },
        }
        for i in range(start, start + n)
    ]
    return pa.Table.from_pylist(rows, schema=table.schema)


@pytest.fixture
def atlas_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("HOX_CONFIG_DIR", str(tmp_path / "hox"))
    monkeypatch.delenv("HOX_ATLAS", raising=False)
    model = load_yaml(SCHEMA_YAML)
    path = tmp_path / "cli_schema.py"
    emit_to_file(model, str(path))
    spec = importlib.util.spec_from_file_location("cli_schema", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    root = str(tmp_path / "atlas")
    os.makedirs(root + "/zarr_store")
    atlas = RaggedAtlas.create(
        db_uri=root,
        obs_schemas={"cells": module.CellSchema},
        dataset_table_name="datasets",
        dataset_schema=DatasetSchema,
        store=obstore.store.LocalStore(prefix=root + "/zarr_store"),
        registry_schemas={"gene_expression": module.GeneSchema},
        schema=model,
    )
    atlas.db.create_table("PublicationSchema", data=pa.table({"uid": ["p1"], "doi": ["10.1/x"]}))
    atlas.obs_table.add(_cells(atlas.obs_table, 20))
    atlas.refresh()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atlas.snapshot()
    return root


def run(capsys, *argv: str) -> tuple[int, str, str]:
    code = main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def run_json(capsys, *argv: str):
    code, out, err = run(capsys, *argv, "--format", "json")
    assert code == 0, err
    return json.loads(out)


def _append_cells(root: str, n: int) -> None:
    table = lancedb.connect(root + "/lance_db").open_table("cells")
    table.add(_cells(table, n, start=1000))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_format_cell_truncates():
    assert format_cell("y" * 100) == "y" * 59 + "…"
    assert format_cell("y" * 100, truncate=False) == "y" * 100
    assert format_cell(["a", "b", "c", "d", "e"]) == "[a, b, c, …(+2)]"
    assert format_cell("a\nb") == "a\\nb"
    assert format_cell(None) == "null"
    ptr = {"zarr_group": "g", "start": 1, "end": 9, "zarr_row": 0}
    assert format_cell(ptr) == "<g [1:9]>"
    assert format_cell({"zarr_group": "g", "position": 4}) == "<g @4>"
    assert format_cell({"zarr_group": None, "position": None}) == "null"


def test_json_cell_truncates():
    assert json_cell(list(range(5))) == [0, 1, 2, "…(+2)"]
    assert json_cell("y" * 100) == "y" * 59 + "…"
    assert json_cell(float("nan")) is None


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_add_list_remove(capsys, atlas_dir, tmp_path, monkeypatch):
    code, _, err = run(
        capsys,
        "add",
        "mine",
        atlas_dir,
        "--option",
        "account_key=hunter2",
        "--option",
        "region=us-east-2",
        "--secret-from-env",
        "token=MY_TOKEN",
    )
    assert code == 1  # MY_TOKEN is unset, so the connection test cannot run
    assert "MY_TOKEN" in err
    monkeypatch.setenv("MY_TOKEN", "t0k3n")
    code, _, err = run(
        capsys,
        "add",
        "mine",
        atlas_dir,
        "--option",
        "account_key=hunter2",
        "--option",
        "region=us-east-2",
        "--secret-from-env",
        "token=MY_TOKEN",
    )
    assert code == 0, err

    config = tmp_path / "hox" / "config"
    assert stat.S_IMODE(config.stat().st_mode) == 0o600
    assert "t0k3n" not in config.read_text()
    entry = load_config()["mine"]
    assert entry.env == {"token": "MY_TOKEN"}
    assert entry.storage_options()["token"] == "t0k3n"

    code, out, _ = run(capsys, "atlases")
    assert "account_key=***" in out and "hunter2" not in out
    assert "token=$MY_TOKEN" in out and "region=us-east-2" in out

    assert run(capsys, "add", "mine", atlas_dir, "--no-verify")[0] == 1
    assert run(capsys, "add", "mine", atlas_dir, "--force")[0] == 0
    assert run(capsys, "remove", "mine")[0] == 0
    assert run(capsys, "remove", "mine")[0] == 1
    assert load_config() == {}


def test_add_verifies_connection(capsys, atlas_dir, tmp_path):
    empty = tmp_path / "empty"
    (empty / "lance_db").mkdir(parents=True)
    code, _, err = run(capsys, "add", "bad", str(empty))
    assert code == 1 and "atlas_versions" in err
    assert run(capsys, "add", "bad", str(empty), "--no-verify")[0] == 0


def test_config_roundtrip_quotes_keys():
    entries = {"a": AtlasEntry("a", 'uri "q"', options={"weird key": "v\n"}, secrets={"k": "s"})}
    parsed = tomllib.loads(dump_config(entries))
    assert parsed["atlas"]["a"]["options"] == {"weird key": "v\n"}
    assert parsed["atlas"]["a"]["uri"] == 'uri "q"'


# ---------------------------------------------------------------------------
# Atlas argument
# ---------------------------------------------------------------------------


def test_split_positionals(monkeypatch, atlas_dir):
    assert split_positionals("show", ["A", "t"]) == ("A", {"table": "t"})
    with pytest.raises(HoxError, match="HOX_ATLAS"):
        split_positionals("show", ["t"])
    monkeypatch.setenv("HOX_ATLAS", "env_atlas")
    assert split_positionals("show", ["t"]) == ("env_atlas", {"table": "t"})
    assert split_positionals("info", []) == ("env_atlas", {})
    # One value for [ATLAS] [PATTERN]: a path is the atlas, anything else the pattern.
    assert split_positionals("tables", ["cells*"]) == ("env_atlas", {"pattern": "cells*"})
    assert split_positionals("tables", [atlas_dir]) == (atlas_dir, {"pattern": None})
    with pytest.raises(HoxError, match="Too many"):
        split_positionals("info", ["a", "b"])


def test_unknown_atlas_and_table(capsys, atlas_dir):
    code, _, err = run(capsys, "info", "nope")
    assert code == 1 and "not a configured name" in err
    code, _, err = run(capsys, "show", atlas_dir, "cels")
    assert code == 1 and "Did you mean: cells" in err


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------


def test_info(capsys, atlas_dir):
    doc = run_json(capsys, "info", atlas_dir)
    assert doc["snapshot"]["version"] == 0
    assert doc["uncommitted_changes"] == []
    assert doc["obs_tables"] == [
        {"table": "cells", "rows": 20, "feature_spaces": ["gene_expression"]}
    ]
    assert doc["feature_spaces"][0]["table"] == "gene_schema_registry"
    assert doc["other_tables"] == 1
    code, out, _ = run(capsys, "info", atlas_dir)
    assert code == 0 and "changes   none" in out


def test_versions_limit(capsys, atlas_dir):
    doc = run_json(capsys, "versions", atlas_dir, "-n", "0")
    assert doc["rows"] == [] and doc["truncated"]["versions_total"] == 1
    assert run(capsys, "versions", atlas_dir, "--live")[0] == 1


def test_diff_snapshot_membership(capsys, atlas_dir, monkeypatch):
    # Historical pins may refer to tables that do not exist on the live atlas.
    versions = lancedb.connect(atlas_dir + "/lance_db").open_table("atlas_versions")
    row = versions.to_arrow().to_pylist()[0]
    old = json.loads(row["obs_table_versions"])["cells"]
    row.update(version=1, obs_table_versions=json.dumps({"spots": 1, "annotations": 2}))
    versions.add([row])
    monkeypatch.setenv("HOX_ATLAS", atlas_dir)
    doc = run_json(capsys, "diff", "--from", "0", "--to", "1")
    assert doc["rows"] == [
        {"table": "annotations", "change": "added", "before": None, "after": 2},
        {"table": "cells", "change": "removed", "before": old, "after": None},
        {"table": "spots", "change": "added", "before": None, "after": 1},
    ]
    code, out, _ = run(capsys, "diff", "--from", "1", "--to", "0", "--format", "tsv")
    assert code == 0 and f"cells\tadded\tnull\t{old}" in out


def test_diff_same_snapshot_and_errors(capsys, atlas_dir):
    args = ("diff", atlas_dir, "--from", "0", "--to", "0")
    assert run_json(capsys, *args)["rows"] == []
    assert "No table version changes" in run(capsys, *args)[1]
    for flag in (("--version", "0"), ("--live",)):
        code, _, err = run(capsys, *args, *flag)
        assert code == 1 and "hox diff" in err
    for start, end in (("0", "9"), ("9", "0")):
        code, out, err = run(capsys, "diff", atlas_dir, "--from", start, "--to", end)
        assert code == 1 and out == "" and "Snapshot 9 not found" in err


def test_tables(capsys, atlas_dir):
    doc = run_json(capsys, "tables", atlas_dir)
    roles = {r["table"]: (r["role"], r["read_at"]) for r in doc["rows"]}
    assert roles["cells"] == ("obs", "snapshot 0")
    assert roles["PublicationSchema"] == ("other", "live, not snapshotted")
    assert roles["atlas_versions"] == ("internal", "live")
    code, out, _ = run(capsys, "tables", atlas_dir, "*registry", "--names-only")
    assert out.split() == ["gene_schema_registry"]


def test_show_defaults_and_truncation(capsys, atlas_dir):
    code, out, _ = run(capsys, "show", atlas_dir, "cells")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "cells · snapshot 0"
    assert len(lines) == 1 + 2 + 5 + 1
    assert lines[-1].startswith("rows 1–5 of 20")
    assert "…" in out  # the long note is cut
    assert "<g1 [0:5]>" in out

    doc = run_json(capsys, "show", atlas_dir, "cells", "--tail", "3", "--columns", "uid,tags")
    assert [r["uid"] for r in doc["rows"]] == ["c17", "c18", "c19"]
    assert doc["rows"][0]["tags"] == ["t0", "t1", "t2", "…(+2)"]
    assert doc["truncated"]["first_row"] == 18
    assert "columns_shown" not in doc["truncated"]  # explicit --columns is not a cut

    doc = run_json(capsys, "show", atlas_dir, "cells", "--where", "kind = 'b'", "--head", "100")
    assert len(doc["rows"]) == 7 and doc["truncated"] is None

    doc = run_json(capsys, "show", atlas_dir, "cells", "--columns", "note", "--no-truncate")
    assert doc["rows"][0]["note"] == "x" * 100


def test_show_narrows_wide_tables(capsys, atlas_dir):
    table = lancedb.connect(atlas_dir + "/lance_db").open_table("PublicationSchema")
    table.add_columns({f"col{i:02d}": str(i) for i in range(15)})
    doc = run_json(capsys, "show", atlas_dir, "PublicationSchema")
    assert len(doc["columns"]) == 12
    assert doc["truncated"]["columns_total"] == 17
    assert (
        len(run_json(capsys, "show", atlas_dir, "PublicationSchema", "--all-columns")["columns"])
        == 17
    )


def test_show_tsv_footer_on_stderr(capsys, atlas_dir):
    code, out, err = run(capsys, "show", atlas_dir, "cells", "--columns", "uid", "--format", "tsv")
    assert out.splitlines() == ["uid", "c0", "c1", "c2", "c3", "c4"]
    assert "rows 1–5 of 20" in err


def test_bad_filter_is_user_error(capsys, atlas_dir):
    code, _, err = run(capsys, "show", atlas_dir, "cells", "--where", "bogus = 1")
    assert code == 1 and len(err) < 500


def test_count_and_uncommitted(capsys, atlas_dir):
    assert run_json(capsys, "count", atlas_dir, "cells")["rows"] == 20
    _append_cells(atlas_dir, 4)
    code, out, err = run(capsys, "count", atlas_dir, "cells")
    assert out.strip() == "cells: 20 rows (snapshot 0)"
    assert "uncommitted changes since snapshot 0: cells (+4 rows)" in err
    assert run_json(capsys, "count", atlas_dir, "cells", "--live")["rows"] == 24
    assert run_json(capsys, "count", atlas_dir, "cells", "--where", "kind = 'b'")["rows"] == 7
    doc = run_json(capsys, "info", atlas_dir)
    assert doc["uncommitted_changes"] == [{"table": "cells", "row_delta": 4}]
    # Older snapshots and live reads do not report changes.
    assert "uncommitted" not in run(capsys, "count", atlas_dir, "cells", "--live")[2]


def test_version_pinning(capsys, atlas_dir):
    before = lancedb.connect(atlas_dir + "/lance_db").open_table("cells").version
    _append_cells(atlas_dir, 4)
    opened = RaggedAtlas.open(
        atlas_dir,
        obs_table_names=["cells"],
        dataset_table_name="datasets",
        store=obstore.store.LocalStore(prefix=atlas_dir + "/zarr_store"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert opened.snapshot() == 1
    assert run_json(capsys, "count", atlas_dir, "cells")["rows"] == 24
    assert run_json(capsys, "count", atlas_dir, "cells", "--version", "0")["rows"] == 20
    after = opened.obs_table.version
    _append_cells(atlas_dir, 2)
    diff = run_json(capsys, "diff", atlas_dir, "--from", "0", "--to", "1")
    assert diff["rows"] == [
        {"table": "cells", "change": "changed", "before": before, "after": after}
    ]
    code, _, err = run(capsys, "count", atlas_dir, "cells", "--version", "9")
    assert code == 1 and "latest is 1" in err


def test_values(capsys, atlas_dir):
    doc = run_json(capsys, "values", atlas_dir, "cells", "kind")
    assert doc["rows"] == [{"value": "a", "count": 13}, {"value": "b", "count": 7}]
    assert doc["enum"] == "Kind" and doc["unused_enum_values"] == ["c"]

    doc = run_json(capsys, "values", atlas_dir, "cells", "tags", "-n", "2")
    assert doc["rows"][0] == {"value": "t0", "count": 16}
    assert doc["truncated"] == {"values_shown": 2, "values_total": 5, "hint": "use -n N"}
    assert "items are counted" in doc["notes"][0]

    code, _, err = run(capsys, "values", atlas_dir, "cells", "gene_expression")
    assert code == 1 and "struct" in err


def test_schema(capsys, atlas_dir):
    code, out, _ = run(capsys, "schema", atlas_dir)
    assert "CellSchema" in out and "cells" in out and "1 enums: Kind" in out
    code, out, _ = run(capsys, "schema", atlas_dir, "-t", "cells")
    assert out.startswith("schema:\n  name: cli_test\nenums:\n  Kind:")
    assert "GeneSchema" in out  # pointer target is named, but its table is not included
    assert "feature_registry_tables" not in out
    assert load_yaml(out).obs_tables[0].name == "CellSchema"
    code, out, _ = run(capsys, "schema", atlas_dir, "--enum", "Kind")
    assert "C: c" in out
    code, out, _ = run(capsys, "schema", atlas_dir, "--full")
    assert load_yaml(out) == RaggedAtlas.checkout_latest(atlas_dir).schema_ir
    code, out, _ = run(capsys, "schema", atlas_dir, "--arrow", "-t", "cells")
    assert "gene_expression: struct<" in out and "homeobox.feature_space=gene_expression" in out
    code, _, err = run(capsys, "schema", atlas_dir, "--enum", "Knd")
    assert code == 1 and "Did you mean: Kind" in err


def test_relations(capsys, atlas_dir):
    doc = run_json(capsys, "relations", atlas_dir)
    kinds = {(r["source"], r["field"], r["target"], r["kind"]) for r in doc["rows"]}
    assert kinds == {
        ("cells", "gene_expression", "gene_schema_registry", "pointer"),
        ("cells", "publication_uid", "PublicationSchema", "registry_key"),
    }
    assert run_json(capsys, "relations", atlas_dir, "PublicationSchema", "--out")["rows"] == []
    assert len(run_json(capsys, "relations", atlas_dir, "PublicationSchema", "--in")["rows"]) == 1
    assert run(capsys, "relations", atlas_dir, "--in")[0] == 1


def test_atlas_without_snapshot(capsys, tmp_path, atlas_dir):
    lancedb.connect(atlas_dir + "/lance_db").open_table("atlas_versions").delete("true")
    for argv in (["info"], ["tables"], ["show", "cells"], ["schema"], ["count", "cells"]):
        code, out, err = run(capsys, argv[0], atlas_dir, *argv[1:])
        assert code == 1 and out == ""
        assert "has no snapshots" in err and "--live" in err
    code, _, err = run(capsys, "count", atlas_dir, "cells", "--version", "0")
    assert code == 1 and "has no snapshots" in err

    code, out, _ = run(capsys, "versions", atlas_dir)
    assert code == 0 and "The atlas has no snapshots." in out
    code, out, err = run(capsys, "diff", atlas_dir, "--from", "0", "--to", "1")
    assert code == 1 and out == "" and "has no snapshots" in err and "--live" not in err

    assert run_json(capsys, "count", atlas_dir, "cells", "--live")["rows"] == 20
    doc = run_json(capsys, "tables", atlas_dir, "--live")
    roles = {r["table"]: r["role"] for r in doc["rows"]}
    # Roles are inferred from table contents when no snapshot records them.
    assert roles["cells"] == "obs" and roles["datasets"] == "dataset"
    assert roles["gene_schema_registry"] == "registry"
    code, _, err = run(capsys, "schema", atlas_dir, "--full", "--live")
    assert code == 1 and "--arrow" in err
    assert [r["kind"] for r in run_json(capsys, "relations", atlas_dir, "--live")["rows"]] == [
        "pointer"
    ]


def test_not_an_atlas(capsys, tmp_path):
    (tmp_path / "empty" / "lance_db").mkdir(parents=True)
    code, _, err = run(capsys, "info", str(tmp_path / "empty"), "--live")
    assert code == 1 and "No homeobox atlas" in err
    code, _, err = run(capsys, "info", str(tmp_path / "missing"))
    assert code == 1 and "No atlas found" in err


def test_indexes(capsys, atlas_dir):
    doc = run_json(capsys, "indexes", atlas_dir)
    found = {(r["table"], r["name"], r["type"], r["columns"]) for r in doc["rows"]}
    assert ("_feature_layouts", "layout_uid_idx", "FTS", "layout_uid") in found
    assert "details" not in doc["columns"]

    doc = run_json(capsys, "indexes", atlas_dir, "_feature_layouts", "--details")
    assert {r["table"] for r in doc["rows"]} == {"_feature_layouts"}
    assert isinstance(doc["rows"][0]["details"], dict)

    code, out, _ = run(capsys, "indexes", atlas_dir, "cells")
    assert code == 0 and "No indexes on cells." in out
    assert run(capsys, "indexes", atlas_dir, "nope")[0] == 1


def test_indexes_report_unindexed_rows(capsys, atlas_dir):
    table = lancedb.connect(atlas_dir + "/lance_db").open_table("cells")
    table.create_scalar_index("uid")
    _append_cells(atlas_dir, 3)
    doc = run_json(capsys, "indexes", atlas_dir, "cells", "--live")
    assert doc["rows"][0]["name"] == "uid_idx" and doc["rows"][0]["type"] == "BTree"
    assert (doc["rows"][0]["indexed_rows"], doc["rows"][0]["unindexed_rows"]) == (20, 3)
    assert "Unindexed rows in: cells.uid_idx" in doc["notes"][0]
    # The snapshot predates the index.
    assert run_json(capsys, "indexes", atlas_dir, "cells")["rows"] == []
