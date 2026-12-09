"""Tests for storing a schema IR in atlas snapshots and reconciling it with Lance."""

import importlib.util
import json
import os
import warnings

import lancedb
import obstore
import pyarrow as pa
import pytest

from homeobox.atlas import RaggedAtlas
from homeobox.schema import POINTER_FEATURE_SPACE_METADATA_KEY, STABLE_UID_METADATA_KEY
from homeobox.schema.codegen import emit_to_file
from homeobox.schema.ir import dump_yaml, load_yaml
from homeobox.schema.reconcile import (
    SchemaReconciliationWarning,
    StoredSchema,
    enum_value_errors,
    infer_table_names,
    reconcile_schema,
)

SCHEMA_YAML = """
schema:
  name: reconcile_test
enums:
  Kind:
    doc: "Kinds of thing."
    values:
      A: a
      B: b
obs_tables:
  - name: CellSchema
    presence_flags: true
    constraints:
      - equal_length: [tags, kinds]
    fields:
      - name: organism
        type: str
        ontology_aligned: NCBITaxon
        doc: "Organism."
      - name: kind
        type: Kind | None
        default: null
      - name: tags
        type: list[str] | None
        default: null
      - name: kinds
        type: list[Kind] | None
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
      - name: protein_abundance
        type: DenseZarrPointer | None
        default: null
        pointer:
          feature_space: protein_abundance
      - name: tag_string
        type: str
        default: ""
        computed: { op: join_list, source: tags, separator: " " }
dataset_table:
  name: MyDatasetSchema
  fields:
    - name: n_rows
      type: int
      default: 0
      summary: { target_schema: CellSchema, target_field: uid, op: count }
feature_registry_tables:
  - name: GeneSchema
    fields:
      - name: gene_id
        type: str
        stable_uid: true
        cross_reference: ENSEMBL
fk_registry_tables:
  - name: PublicationSchema
    fields:
      - name: doi
        type: str
        doc: "DOI."
        cross_reference: DOI
      - name: published
        type: datetime | None
        default: null
  - name: DonorSchema
    fields:
      - name: age_years
        type: float | None
        default: null
"""


@pytest.fixture
def model():
    return load_yaml(SCHEMA_YAML)


def _ptr_field(name: str, feature_space: str, sparse: bool = True) -> pa.Field:
    if sparse:
        struct = pa.struct(
            [
                ("zarr_group", pa.string()),
                ("start", pa.int64()),
                ("end", pa.int64()),
                ("zarr_row", pa.int64()),
            ]
        )
    else:
        struct = pa.struct([("zarr_group", pa.string()), ("position", pa.int64())])
    return pa.field(
        name, struct, nullable=True, metadata={POINTER_FEATURE_SPACE_METADATA_KEY: feature_space}
    )


def _dict_str() -> pa.DataType:
    return pa.dictionary(pa.int32(), pa.string())


def _arrow_schemas() -> dict[str, pa.Schema]:
    """Arrow schemas as the atlas would store the YAML above (plus some drift)."""
    cells = pa.schema(
        [
            pa.field("uid", pa.string(), nullable=False),
            pa.field("dataset_uid", pa.string(), nullable=False),
            pa.field("organism", pa.string(), nullable=False),
            pa.field("kind", _dict_str()),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("kinds", pa.list_(_dict_str())),
            pa.field("publication_uid", pa.string()),
            _ptr_field("gene_expression", "gene_expression"),
            _ptr_field("protein_abundance", "protein_abundance", sparse=False),
            pa.field("tag_string", pa.string(), nullable=False),
            pa.field("has_gene_expression", pa.bool_(), nullable=False),
            pa.field("has_protein_abundance", pa.bool_(), nullable=False),
        ]
    )
    datasets = pa.schema(
        [
            pa.field("dataset_uid", pa.string(), nullable=False),
            pa.field("zarr_group", pa.string(), nullable=False),
            pa.field("feature_space", pa.string(), nullable=False),
            pa.field("layout_uid", pa.string(), nullable=False),
            pa.field("created_at", pa.string(), nullable=False),
            pa.field("n_rows", pa.int64(), nullable=False),
        ]
    )
    genes = pa.schema(
        [
            pa.field("uid", pa.string(), nullable=False),
            pa.field("global_index", pa.int64()),
            pa.field(
                "gene_id",
                pa.string(),
                nullable=False,
                metadata={STABLE_UID_METADATA_KEY: b"true"},
            ),
        ]
    )
    # Written from pandas: reordered, everything nullable, datetime as string.
    publications = pa.schema(
        [
            pa.field("published", pa.large_string()),
            pa.field("doi", pa.large_string()),
            pa.field("uid", pa.string()),
        ]
    )
    return {
        "cells": cells,
        "datasets": datasets,
        "gene_schema_registry": genes,
        "PublicationSchema": publications,
    }


def _stored(model) -> StoredSchema:
    return StoredSchema(
        model=model,
        table_names={
            "CellSchema": "cells",
            "MyDatasetSchema": "datasets",
            "GeneSchema": "gene_schema_registry",
        },
    )


def _reconcile(model, schemas=None, **kwargs):
    return reconcile_schema(
        _stored(model),
        schemas if schemas is not None else _arrow_schemas(),
        registry_table_names={"gene_expression": "gene_schema_registry"},
        **kwargs,
    )


def _table(model, name):
    return next(t for t in model.emit_order() if t.name == name)


def _field(table, name):
    return next(f for f in table.fields if f.name == name)


# ---------------------------------------------------------------------------
# reconcile_schema
# ---------------------------------------------------------------------------


def test_matching_tables_roundtrip_unchanged(model):
    result = _reconcile(model)
    assert result.errors == ()
    reconciled = result.schema.model
    for name in ("CellSchema", "MyDatasetSchema", "GeneSchema"):
        assert _table(reconciled, name) == _table(model, name)
    assert reconciled.enums == model.enums


def test_pandas_written_table_takes_stored_structure(model):
    result = _reconcile(model)
    pubs = _table(result.schema.model, "PublicationSchema")
    assert [f.name for f in pubs.fields] == ["published", "doi"]
    assert _field(pubs, "doi").type == "str | None"
    assert _field(pubs, "doi").markers == {"cross_reference": {"database_name": "DOI"}}
    assert _field(pubs, "published").type == "str | None"
    assert any("PublicationSchema.doi: stored type" in w for w in result.warnings)
    assert any("PublicationSchema.published: stored type" in w for w in result.warnings)


def test_missing_table_keeps_declared_definition(model):
    result = _reconcile(model)
    assert _table(result.schema.model, "DonorSchema") == _table(model, "DonorSchema")
    assert any("DonorSchema: table 'DonorSchema' does not exist" in w for w in result.warnings)


def test_new_column_is_added_unannotated(model):
    schemas = _arrow_schemas()
    schemas["cells"] = schemas["cells"].append(pa.field("batch", pa.string()))
    result = _reconcile(model, schemas)
    assert result.errors == ()
    batch = _field(_table(result.schema.model, "CellSchema"), "batch")
    assert batch.type == "str | None"
    assert batch.markers == {}
    assert batch.required


def test_dropped_field_drops_annotations_constraints_and_computed(model):
    schemas = _arrow_schemas()
    cells = schemas["cells"]
    schemas["cells"] = cells.remove(cells.get_field_index("tags"))
    result = _reconcile(model, schemas)
    assert result.errors == ()
    cell = _table(result.schema.model, "CellSchema")
    assert "tags" not in {f.name for f in cell.fields}
    assert cell.constraints == ()
    assert _field(cell, "tag_string").computed is None
    joined = "\n".join(result.warnings)
    assert "CellSchema.tags: declared field is not in the stored table" in joined
    assert "dropping equal_length constraint" in joined
    assert "computed source 'tags' is missing" in joined


def test_pointer_registry_comes_from_snapshot_mapping(model):
    result = reconcile_schema(_stored(model), _arrow_schemas(), registry_table_names={})
    pointer = _field(_table(result.schema.model, "CellSchema"), "gene_expression").markers[
        "pointer"
    ]
    assert pointer == {"feature_space": "gene_expression"}


def test_enum_on_non_string_column_is_an_error(model):
    schemas = _arrow_schemas()
    cells = schemas["cells"]
    schemas["cells"] = cells.set(cells.get_field_index("kind"), pa.field("kind", pa.int64()))
    result = _reconcile(model, schemas)
    assert any("CellSchema.kind: declared as enum 'Kind'" in e for e in result.errors)


def test_dangling_summary_target_is_an_error(model):
    broken = load_yaml(
        SCHEMA_YAML.replace("target_field: uid, op: count", "target_field: missing, op: count")
    )
    result = _reconcile(broken)
    assert any("summary target field CellSchema.missing unknown" in e for e in result.errors)


def test_undescribed_managed_tables_warn_unless_base_only(model):
    schemas = _arrow_schemas()
    schemas["other_cells"] = schemas["cells"]
    schemas["plain_datasets"] = schemas["datasets"].remove(
        schemas["datasets"].get_field_index("n_rows")
    )
    result = _reconcile(
        model,
        schemas,
        managed_tables={"cells": "obs", "other_cells": "obs", "plain_datasets": "dataset"},
    )
    assert any("obs table 'other_cells' is not described" in w for w in result.warnings)
    assert not any("plain_datasets" in w for w in result.warnings)


def test_stored_schema_json_roundtrip(model):
    stored = _stored(model)
    restored = StoredSchema.from_json(stored.to_json())
    assert restored == stored
    assert dump_yaml(restored.model) == dump_yaml(model)


def test_stored_schema_rejects_unknown_format(model):
    payload = json.loads(_stored(model).to_json())
    payload["format"] = 999
    with pytest.raises(ValueError, match="Unsupported stored schema IR format"):
        StoredSchema.from_json(json.dumps(payload))


def test_infer_table_names(model):
    mapping = infer_table_names(
        model,
        obs_tables=["cells"],
        dataset_table="datasets",
        registry_tables={"gene_expression": "gene_schema_registry"},
        overrides={"DonorSchema": "donors"},
    )
    assert mapping == {
        "CellSchema": "cells",
        "MyDatasetSchema": "datasets",
        "GeneSchema": "gene_schema_registry",
        "DonorSchema": "donors",
    }


def test_enum_value_errors(tmp_path, model):
    db = lancedb.connect(str(tmp_path / "db"))
    cells = db.create_table(
        "cells",
        pa.table(
            {
                "kind": pa.array(["a", None, "z"]).dictionary_encode(),
                "kinds": pa.array([["a", "b"], ["y"], None]),
            }
        ),
    )
    errors = enum_value_errors(_stored(model), {"cells": cells})
    assert len(errors) == 2
    assert "CellSchema.kind: value(s) ['z']" in errors[0]
    assert "CellSchema.kinds: value(s) ['y']" in errors[1]


# ---------------------------------------------------------------------------
# RaggedAtlas integration
# ---------------------------------------------------------------------------


ATLAS_YAML = """
schema:
  name: atlas_test
enums:
  Kind:
    values:
      A: a
      B: b
obs_tables:
  - name: CellSchema
    fields:
      - name: kind
        type: Kind | None
        default: null
        doc: "What kind of cell."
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
        cross_reference: HGNC
"""


@pytest.fixture
def atlas_schema(tmp_path):
    model = load_yaml(ATLAS_YAML)
    path = tmp_path / "atlas_schema.py"
    emit_to_file(model, str(path))
    spec = importlib.util.spec_from_file_location("atlas_schema", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return model, module


def _create(tmp_path, model, module, **kwargs) -> tuple[RaggedAtlas, str]:
    from homeobox.schema import DatasetSchema

    atlas_dir = str(tmp_path / "atlas")
    os.makedirs(atlas_dir + "/zarr_store", exist_ok=True)
    atlas = RaggedAtlas.create(
        db_uri=atlas_dir,
        obs_schemas={"cells": module.CellSchema},
        dataset_table_name="datasets",
        dataset_schema=DatasetSchema,
        store=obstore.store.LocalStore(prefix=atlas_dir + "/zarr_store"),
        registry_schemas={"gene_expression": module.GeneSchema},
        schema=model,
        **kwargs,
    )
    return atlas, atlas_dir


def test_atlas_stores_schema_on_snapshot(tmp_path, atlas_schema):
    model, module = atlas_schema
    atlas, atlas_dir = _create(tmp_path, model, module)
    assert atlas.schema_table_names == {
        "CellSchema": "cells",
        "GeneSchema": "gene_schema_registry",
    }
    assert atlas.snapshot() == 0

    versions = RaggedAtlas.list_versions(atlas_dir)
    stored = StoredSchema.from_json(versions["schema_ir"][0])
    assert stored.model == model

    reopened = RaggedAtlas.open(
        atlas_dir, obs_table_names=["cells"], dataset_table_name="datasets", store=atlas.store
    )
    assert reopened.schema_ir == model
    assert RaggedAtlas.checkout(atlas_dir, 0, store=atlas.store).schema_ir == model


def test_atlas_schema_carries_forward_and_tracks_new_columns(tmp_path, atlas_schema):
    model, module = atlas_schema
    atlas, atlas_dir = _create(tmp_path, model, module)
    atlas.snapshot()

    reopened = RaggedAtlas.open(
        atlas_dir, obs_table_names=["cells"], dataset_table_name="datasets", store=atlas.store
    )
    reopened.obs_table.add_columns(pa.field("batch", pa.string()))
    reopened.refresh()
    assert reopened.snapshot() == 1

    latest = RaggedAtlas.checkout_latest(atlas_dir, store=atlas.store).schema_ir
    cell = _table(latest, "CellSchema")
    assert [f.name for f in cell.fields] == ["kind", "gene_expression", "batch"]
    assert _field(cell, "kind").doc == "What kind of cell."
    # Version 0 still holds the IR as it was.
    assert RaggedAtlas.checkout(atlas_dir, 0, store=atlas.store).schema_ir == model


def test_atlas_snapshot_refuses_values_outside_enum(tmp_path, atlas_schema):
    model, module = atlas_schema
    atlas, _ = _create(tmp_path, model, module)
    atlas.obs_table.add(
        pa.table(
            {"uid": ["c1"], "dataset_uid": ["d1"], "kind": ["nope"]},
        ).cast(
            pa.schema(
                [
                    pa.field("uid", pa.string(), nullable=False),
                    pa.field("dataset_uid", pa.string(), nullable=False),
                    pa.field("kind", atlas.obs_table.schema.field("kind").type),
                ]
            )
        ),
        mode="append",
    )
    atlas.refresh()
    with pytest.raises(ValueError, match="not in enum Kind"):
        atlas.snapshot()
    assert RaggedAtlas.list_versions(atlas._db_uri).is_empty()


def test_atlas_without_schema_stores_null(tmp_path, atlas_schema):
    model, module = atlas_schema
    atlas, atlas_dir = _create(tmp_path, model, module)
    atlas.set_schema(None)
    atlas.snapshot()
    assert RaggedAtlas.list_versions(atlas_dir)["schema_ir"][0] is None
    assert RaggedAtlas.checkout(atlas_dir, 0, store=atlas.store).schema_ir is None


def test_snapshot_warns_on_drift(tmp_path, atlas_schema):
    model, module = atlas_schema
    atlas, _ = _create(tmp_path, model, module)
    atlas.set_schema(load_yaml(ATLAS_YAML.replace("type: str\n", "type: int\n")))
    with pytest.warns(SchemaReconciliationWarning, match="GeneSchema.gene_name: stored type"):
        atlas.snapshot()
    assert _field(_table(atlas.schema_ir, "GeneSchema"), "gene_name").type == "str"


def test_old_version_table_gains_schema_column(tmp_path, atlas_schema):
    model, module = atlas_schema
    atlas, atlas_dir = _create(tmp_path, model, module)
    # Recreate atlas_versions with the pre-schema_ir layout.
    old = atlas._version_table.schema
    old = old.remove(old.get_field_index("schema_ir"))
    atlas.db.drop_table("atlas_versions")
    atlas._version_table = atlas.db.create_table("atlas_versions", schema=old)

    with warnings.catch_warnings():
        warnings.simplefilter("error", SchemaReconciliationWarning)
        atlas.snapshot()
    versions = RaggedAtlas.list_versions(atlas_dir)
    assert StoredSchema.from_json(versions["schema_ir"][0]).model == model
