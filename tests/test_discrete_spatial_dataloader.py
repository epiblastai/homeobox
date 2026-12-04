"""Tests for UnimodalHoxDataset / MultimodalHoxDataset with DiscreteSpatialPointer."""

import os
import pickle

import anndata as ad
import numpy as np
import obstore
import polars as pl
import pyarrow as pa
import pytest
import scipy.sparse as sp
import zarr

from homeobox.atlas import RaggedAtlas
from homeobox.batch_types import MultimodalBatch, SparseBatch, SpatialTileBatch
from homeobox.feature_layouts import reindex_registry
from homeobox.group_specs import (
    ArraySpec,
    FeatureSpaceSpec,
    LayersSpec,
    ZarrGroupSpec,
    register_spec,
    registered_feature_spaces,
)
from homeobox.ingestion import add_from_anndata
from homeobox.obs_alignment import align_obs_to_schema
from homeobox.pointer_types import DiscreteSpatialPointer, SparseZarrPointer
from homeobox.reconstruction import SpatialReconstructor
from homeobox.schema import (
    DatasetSchema,
    FeatureBaseSchema,
    HoxBaseSchema,
    PointerField,
    make_uid,
)

# ---------------------------------------------------------------------------
# Test feature space registration
# ---------------------------------------------------------------------------

# Register a discrete-spatial spec for tests. Pointer-type dispatch in the
# dataloader requires the feature space to resolve to a registered spec, and
# read_arrays_by_group dispatches on the reconstructor's read_method.
if "image_crops" not in registered_feature_spaces():
    register_spec(
        FeatureSpaceSpec(
            feature_space="image_crops",
            pointer_type=DiscreteSpatialPointer,
            has_var_df=False,
            reconstructor=SpatialReconstructor(),
            zarr_group_spec=ZarrGroupSpec(
                layers=LayersSpec(
                    required=[
                        ArraySpec(
                            array_name="raw",
                            ndim=2,
                            allowed_dtypes=[np.uint16, np.float32, np.uint8],
                        ),
                    ],
                    allowed=[
                        ArraySpec(
                            array_name="raw",
                            ndim=2,
                            allowed_dtypes=[np.uint16, np.float32, np.uint8],
                        ),
                    ],
                ),
            ),
        )
    )


# ---------------------------------------------------------------------------
# Test schemas
# ---------------------------------------------------------------------------


class CropCellSchema(HoxBaseSchema):
    image_crops: DiscreteSpatialPointer | None = PointerField.declare(feature_space="image_crops")
    cell_type: str | None = None


class GeneFeatureSchema(FeatureBaseSchema):
    gene_name: str


class CropAndGeneCellSchema(HoxBaseSchema):
    image_crops: DiscreteSpatialPointer | None = PointerField.declare(feature_space="image_crops")
    gene_expression: SparseZarrPointer | None = PointerField.declare(
        feature_space="gene_expression"
    )
    cell_type: str | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_image_zarr(group: zarr.Group, image: np.ndarray) -> None:
    """Write a 2-D image into the discrete-spatial 'layers/raw' zarr array.

    Picks a chunk shape that divides the array shape so the sharding codec
    can wrap the whole array in a single shard.
    """
    h, w = image.shape

    def _largest_div(target: int, axis_len: int) -> int:
        for d in range(min(target, axis_len), 0, -1):
            if axis_len % d == 0:
                return d
        return 1

    chunk_shape = (_largest_div(8, h), _largest_div(8, w))
    shard_shape = (h, w)
    layers = group.require_group("layers")
    layers.create_array("raw", data=image, chunks=chunk_shape, shards=shard_shape)


def _make_crop_atlas(
    tmp_path,
    images: list[np.ndarray],
    boxes_per_group: list[list[tuple[int, int, int, int]]],
    cell_types: list[list[str]] | None = None,
):
    """Create an atlas with image_crops pointers across multiple zarr groups.

    ``boxes_per_group[g]`` is a list of ``(y0, x0, y1, x1)`` boxes for the rows
    that belong to group ``g``. Each box becomes one ``DiscreteSpatialPointer``
    row in obs, pointing at ``images[g][y0:y1, x0:x1]``.
    """
    atlas_dir = str(tmp_path / "atlas")
    os.makedirs(atlas_dir + "/zarr_store", exist_ok=True)
    store = obstore.store.LocalStore(prefix=atlas_dir + "/zarr_store")

    atlas = RaggedAtlas.create(
        db_uri=atlas_dir,
        obs_schemas={"cells": CropCellSchema},
        store=store,
        registry_schemas={},
        dataset_table_name="datasets",
        dataset_schema=DatasetSchema,
    )

    arrow_schema = CropCellSchema.to_arrow_schema()

    for group_idx, (image, boxes) in enumerate(zip(images, boxes_per_group, strict=True)):
        group_uid = f"ds{group_idx}/image_crops"
        n_cells = len(boxes)

        crop_group = atlas._root.create_group(group_uid)
        _write_image_zarr(crop_group, image)

        ds_uid = make_uid()
        ds = DatasetSchema(
            zarr_group=group_uid,
            feature_space="image_crops",
        )
        ds_arrow = pa.Table.from_pylist([ds.model_dump()], schema=DatasetSchema.to_arrow_schema())
        atlas._dataset_table.add(ds_arrow)

        crop_pointer = pa.StructArray.from_arrays(
            [
                pa.array(["image_crops"] * n_cells, type=pa.string()),
                pa.array([group_uid] * n_cells, type=pa.string()),
                pa.array(
                    [[int(y0), int(x0)] for (y0, x0, _y1, _x1) in boxes],
                    type=pa.list_(pa.int64()),
                ),
                pa.array(
                    [[int(y1), int(x1)] for (_y0, _x0, y1, x1) in boxes],
                    type=pa.list_(pa.int64()),
                ),
            ],
            names=["feature_space", "zarr_group", "min_corner", "max_corner"],
        )

        types = (
            cell_types[group_idx]
            if cell_types is not None
            else [f"type_{i % 3}" for i in range(n_cells)]
        )
        columns = {
            "uid": pa.array([make_uid() for _ in range(n_cells)], type=pa.string()),
            "dataset_uid": pa.array([ds_uid] * n_cells, type=pa.string()),
            "image_crops": crop_pointer,
            "cell_type": pa.array(types, type=pa.string()),
        }

        atlas.add_obs_records(pa.table(columns, schema=arrow_schema))

    atlas.snapshot()
    return (
        RaggedAtlas.checkout_latest(atlas_dir, obs_schemas={"cells": CropCellSchema}, store=store),
        images,
        boxes_per_group,
    )


# ---------------------------------------------------------------------------
# Fixtures: unimodal
# ---------------------------------------------------------------------------


@pytest.fixture
def uniform_crop_atlas(tmp_path):
    """One zarr group, 8 cells, all crops are uniform 4x4 patches of a 32x32 image."""
    rng = np.random.default_rng(7)
    image = rng.integers(0, 65535, size=(32, 32), dtype=np.uint16)
    boxes = [
        (y, x, y + 4, x + 4)
        for y, x in [(0, 0), (0, 8), (8, 0), (8, 8), (16, 0), (16, 8), (24, 0), (24, 8)]
    ]
    return _make_crop_atlas(tmp_path, [image], [boxes])


@pytest.fixture
def two_group_uniform_crop_atlas(tmp_path):
    """Two zarr groups; 5 + 4 cells; uniform 4x4 crops."""
    rng = np.random.default_rng(11)
    images = [
        rng.integers(0, 65535, size=(32, 32), dtype=np.uint16),
        rng.integers(0, 65535, size=(20, 24), dtype=np.uint16),
    ]
    boxes_g0 = [(y, x, y + 4, x + 4) for y, x in [(0, 0), (0, 8), (8, 0), (8, 16), (16, 0)]]
    boxes_g1 = [(y, x, y + 4, x + 4) for y, x in [(0, 0), (4, 8), (8, 12), (12, 16)]]
    return _make_crop_atlas(tmp_path, images, [boxes_g0, boxes_g1])


@pytest.fixture
def ragged_crop_atlas(tmp_path):
    """One zarr group, 6 cells, varying crop shapes."""
    rng = np.random.default_rng(17)
    image = rng.integers(0, 65535, size=(40, 40), dtype=np.uint16)
    boxes = [
        (0, 0, 4, 4),
        (0, 8, 6, 12),
        (8, 0, 12, 8),
        (8, 16, 16, 22),
        (20, 0, 28, 6),
        (20, 16, 23, 21),
    ]
    return _make_crop_atlas(tmp_path, [image], [boxes])


# ---------------------------------------------------------------------------
# Unimodal tests
# ---------------------------------------------------------------------------


def _crops_from(image: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
    return [image[y0:y1, x0:x1] for (y0, x0, y1, x1) in boxes]


def test_unimodal_uniform_shapes(uniform_crop_atlas):
    atlas, _images, _boxes = uniform_crop_atlas

    ds = atlas.query().to_unimodal_dataset("image_crops")
    assert ds.n_rows == 8

    batch = ds.__getitems__(list(range(8)))
    assert isinstance(batch, SpatialTileBatch)
    assert len(batch.layers["raw"]) == 8
    assert all(crop.shape == (4, 4) for crop in batch.layers["raw"])
    assert all(crop.dtype == np.float32 for crop in batch.layers["raw"])


def test_unimodal_uniform_round_trip(uniform_crop_atlas):
    atlas, images, boxes_per_group = uniform_crop_atlas
    image = images[0]
    boxes = boxes_per_group[0]

    ds = atlas.query().to_unimodal_dataset("image_crops", metadata_columns=["uid"])
    batch = ds.__getitems__(list(range(len(boxes))))

    expected = _crops_from(image, boxes)
    # Lance ordering may differ from insertion order; compare as sets of pixel signatures.
    got_set = {tuple(crop.ravel()) for crop in batch.layers["raw"]}
    expected_set = {tuple(c.ravel()) for c in expected}
    assert got_set == expected_set


def test_unimodal_uniform_two_groups(two_group_uniform_crop_atlas):
    atlas, images, boxes_per_group = two_group_uniform_crop_atlas

    ds = atlas.query().to_unimodal_dataset("image_crops")
    assert ds.n_rows == 9

    batch = ds.__getitems__(list(range(9)))
    assert isinstance(batch, SpatialTileBatch)
    assert len(batch.layers["raw"]) == 9
    assert all(crop.shape == (4, 4) for crop in batch.layers["raw"])

    expected_set: set[tuple[int, ...]] = set()
    for image, boxes in zip(images, boxes_per_group, strict=True):
        for crop in _crops_from(image, boxes):
            expected_set.add(tuple(crop.ravel()))
    got_set = {tuple(crop.ravel()) for crop in batch.layers["raw"]}
    assert got_set == expected_set


def test_unimodal_ragged_shapes(ragged_crop_atlas):
    atlas, _images, _boxes = ragged_crop_atlas

    ds = atlas.query().to_unimodal_dataset("image_crops")
    batch = ds.__getitems__(list(range(6)))

    assert isinstance(batch, SpatialTileBatch)
    assert len(batch.layers["raw"]) == 6
    expected_shapes = {(4, 4), (6, 4), (4, 8), (8, 6), (8, 6), (3, 5)}
    assert {crop.shape for crop in batch.layers["raw"]} == expected_shapes


def test_unimodal_ragged_round_trip(ragged_crop_atlas):
    atlas, images, boxes_per_group = ragged_crop_atlas
    image = images[0]
    boxes = boxes_per_group[0]

    ds = atlas.query().to_unimodal_dataset("image_crops")
    batch = ds.__getitems__(list(range(len(boxes))))

    expected = _crops_from(image, boxes)
    got_sigs = {(crop.shape, tuple(crop.ravel())) for crop in batch.layers["raw"]}
    expected_sigs = {(crop.shape, tuple(crop.ravel())) for crop in expected}
    assert got_sigs == expected_sigs


def test_unimodal_ragged_default_list_mode(ragged_crop_atlas):
    """Default spatial batches are list-backed, so ragged crops work."""
    atlas, _images, _boxes = ragged_crop_atlas

    ds = atlas.query().to_unimodal_dataset("image_crops")
    batch = ds.__getitems__(list(range(6)))
    assert isinstance(batch, SpatialTileBatch)
    expected_shapes = {(4, 4), (6, 4), (4, 8), (8, 6), (8, 6), (3, 5)}
    assert {crop.shape for crop in batch.layers["raw"]} == expected_shapes


def test_unimodal_metadata_passthrough(uniform_crop_atlas):
    atlas, _images, _boxes = uniform_crop_atlas

    ds = atlas.query().to_unimodal_dataset("image_crops", metadata_columns=["cell_type"])
    batch = ds.__getitems__(list(range(4)))

    assert batch.metadata is not None
    assert "cell_type" in batch.metadata
    assert len(batch.metadata["cell_type"]) == 4


# ---------------------------------------------------------------------------
# Multimodal tests
# ---------------------------------------------------------------------------


@pytest.fixture
def multimodal_crops_and_genes_atlas(tmp_path):
    """Atlas with image_crops (discrete-spatial) and gene_expression (sparse).

    4 cells, partitioned: rows 0-1 have only genes, rows 2-3 have only crops.
    Uniform 4x4 crops; 5 genes.
    """
    atlas_dir = str(tmp_path / "atlas")
    os.makedirs(atlas_dir + "/zarr_store", exist_ok=True)
    store = obstore.store.LocalStore(prefix=atlas_dir + "/zarr_store")

    atlas = RaggedAtlas.create(
        db_uri=atlas_dir,
        obs_schemas={"cells": CropAndGeneCellSchema},
        store=store,
        registry_schemas={"gene_expression": GeneFeatureSchema},
        dataset_table_name="datasets",
        dataset_schema=DatasetSchema,
    )

    gene_uids = [f"gene_{i}" for i in range(5)]
    gene_records = [
        GeneFeatureSchema(uid=uid, gene_name=f"GENE{i}") for i, uid in enumerate(gene_uids)
    ]
    atlas.register_features("gene_expression", gene_records)
    reindex_registry(atlas._registry_tables["gene_expression"])

    rng = np.random.default_rng(31)
    X = sp.random(2, 5, density=0.6, format="csr", dtype=np.uint32, random_state=rng)
    X.data[:] = rng.integers(1, 100, size=X.nnz).astype(np.uint32)
    obs = {"cell_type": ["A", "B"]}
    var = pl.DataFrame(
        {"uid": gene_uids, "gene_name": [f"GENE_{u}" for u in gene_uids]}
    ).to_pandas()
    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata = align_obs_to_schema(adata, CropAndGeneCellSchema)
    add_from_anndata(
        atlas,
        adata,
        field_name="gene_expression",
        zarr_layer="counts",
        dataset_record=DatasetSchema(
            zarr_group="ds_genes/gene_expression",
            feature_space="gene_expression",
        ),
    )

    image = rng.integers(0, 65535, size=(20, 20), dtype=np.uint16).astype(np.uint16)
    crop_group_uid = "ds_crops/image_crops"
    crop_group = atlas._root.create_group(crop_group_uid)
    _write_image_zarr(crop_group, image)
    crop_ds_uid = make_uid()
    crop_ds = DatasetSchema(zarr_group=crop_group_uid, feature_space="image_crops")
    atlas._dataset_table.add(
        pa.Table.from_pylist([crop_ds.model_dump()], schema=DatasetSchema.to_arrow_schema())
    )

    crop_only_boxes = [(0, 0, 4, 4), (8, 4, 12, 8)]
    arrow_schema = CropAndGeneCellSchema.to_arrow_schema()
    n = len(crop_only_boxes)
    crop_pointer = pa.StructArray.from_arrays(
        [
            pa.array(["image_crops"] * n, type=pa.string()),
            pa.array([crop_group_uid] * n, type=pa.string()),
            pa.array(
                [[int(y0), int(x0)] for (y0, x0, _, _) in crop_only_boxes],
                type=pa.list_(pa.int64()),
            ),
            pa.array(
                [[int(y1), int(x1)] for (_, _, y1, x1) in crop_only_boxes],
                type=pa.list_(pa.int64()),
            ),
        ],
        names=["feature_space", "zarr_group", "min_corner", "max_corner"],
    )
    null_sparse = pa.StructArray.from_arrays(
        [
            pa.array(["gene_expression"] * n, type=pa.string()),
            pa.nulls(n, type=pa.string()),
            pa.nulls(n, type=pa.int64()),
            pa.nulls(n, type=pa.int64()),
            pa.nulls(n, type=pa.int64()),
        ],
        names=["feature_space", "zarr_group", "start", "end", "zarr_row"],
    )
    cols = {
        "uid": pa.array([make_uid() for _ in range(n)], type=pa.string()),
        "dataset_uid": pa.array([crop_ds_uid] * n, type=pa.string()),
        "image_crops": crop_pointer,
        "gene_expression": null_sparse,
        "cell_type": pa.array(["C", "D"], type=pa.string()),
    }
    atlas.add_obs_records(pa.table(cols, schema=arrow_schema))

    atlas.snapshot()
    return (
        RaggedAtlas.checkout_latest(
            atlas_dir, obs_schemas={"cells": CropAndGeneCellSchema}, store=store
        ),
        image,
        crop_only_boxes,
    )


def test_multimodal_crops_and_sparse_present_masks(multimodal_crops_and_genes_atlas):
    atlas, image, crop_only_boxes = multimodal_crops_and_genes_atlas

    ds = atlas.query().to_multimodal_dataset(["image_crops", "gene_expression"])
    assert ds.n_rows == 4

    batch = ds.__getitems__(list(range(4)))
    assert isinstance(batch, MultimodalBatch)
    assert batch.n_rows == 4

    assert int(batch.present["gene_expression"].sum()) == 2
    assert int(batch.present["image_crops"].sum()) == 2
    overlap = batch.present["gene_expression"] & batch.present["image_crops"]
    assert int(overlap.sum()) == 0

    crops = batch.modalities["image_crops"]
    genes = batch.modalities["gene_expression"]
    assert isinstance(crops, SpatialTileBatch)
    assert isinstance(genes, SparseBatch)
    assert len(crops.layers["raw"]) == 2
    assert all(crop.shape == (4, 4) for crop in crops.layers["raw"])
    expected = {tuple(image[y0:y1, x0:x1].ravel()) for (y0, x0, y1, x1) in crop_only_boxes}
    got = {tuple(crop.ravel()) for crop in crops.layers["raw"]}
    assert got == expected


def test_multimodal_dataset_pickle_round_trip_after_initialization(
    multimodal_crops_and_genes_atlas,
):
    """MultimodalHoxDataset remains usable after pickle round-trip."""
    atlas, _image, _crop_only_boxes = multimodal_crops_and_genes_atlas
    ds = atlas.query().to_multimodal_dataset(
        ["image_crops", "gene_expression"],
        metadata_columns=["cell_type"],
    )

    initialized_batch = ds.__getitems__([0, 1, 2, 3])
    assert isinstance(initialized_batch, MultimodalBatch)

    loaded = pickle.loads(pickle.dumps(ds))
    batch = loaded.__getitems__([0, 1, 2, 3])

    assert isinstance(batch, MultimodalBatch)
    assert batch.n_rows == 4
    assert batch.metadata is not None
    assert batch.metadata["cell_type"].to_list() == ["A", "B", "C", "D"]
    assert int(batch.present["gene_expression"].sum()) == 2
    assert int(batch.present["image_crops"].sum()) == 2
    assert isinstance(batch.modalities["gene_expression"], SparseBatch)
    assert isinstance(batch.modalities["image_crops"], SpatialTileBatch)


def test_multimodal_dataset_unsorted_indices_align(multimodal_crops_and_genes_atlas):
    """Unsorted / repeated indices keep metadata, presence and data in request order.

    Rows 0-1 are gene-only (cell_type A, B); rows 2-3 are crop-only (C, D).
    ``[2, 0, 3, 1]`` is not its own inverse as a permutation, and index 0
    repeats.
    """
    atlas, image, crop_only_boxes = multimodal_crops_and_genes_atlas
    ds = atlas.query().to_multimodal_dataset(
        ["image_crops", "gene_expression"],
        metadata_columns=["cell_type"],
    )
    indices = [2, 0, 3, 1, 0]
    batch = ds.__getitems__(indices)

    assert batch.n_rows == len(indices)
    assert batch.metadata["cell_type"].to_list() == ["C", "A", "D", "B", "A"]
    np.testing.assert_array_equal(
        batch.present["gene_expression"], [False, True, False, True, True]
    )
    np.testing.assert_array_equal(batch.present["image_crops"], [True, False, True, False, False])

    # Crop sub-batch rows are in request order: row 2 then row 3.
    expected_crops = [image[y0:y1, x0:x1] for (y0, x0, y1, x1) in crop_only_boxes]
    got_crops = batch.modalities["image_crops"].layers["raw"]
    assert len(got_crops) == 2
    for got, expected in zip(got_crops, expected_crops, strict=True):
        np.testing.assert_array_equal(got, expected)

    # Gene sub-batch rows are in request order: rows 0, 1, 0.
    def gene_rows(b: MultimodalBatch) -> list[dict[int, int]]:
        genes = b.modalities["gene_expression"]
        return [
            dict(
                zip(
                    genes.indices[s:e].tolist(),
                    genes.layers["counts"][s:e].tolist(),
                    strict=True,
                )
            )
            for s, e in zip(genes.offsets[:-1], genes.offsets[1:], strict=True)
        ]

    row0, row1 = gene_rows(ds.__getitems__([0, 1]))
    assert row0 != row1
    assert gene_rows(batch) == [row0, row1, row0]


# ---------------------------------------------------------------------------
# SpatialReconstructor.as_spatial_batch
# ---------------------------------------------------------------------------


def test_spatial_reconstructor_as_spatial_batch_uniform(two_group_uniform_crop_atlas):
    """Uniform crops can be stacked from the per-row layer list."""
    atlas, images, boxes_per_group = two_group_uniform_crop_atlas

    obs_pl = atlas.query()._materialize_rows()
    pf = atlas.pointer_fields["image_crops"]

    batch = SpatialReconstructor().as_spatial_batch(atlas, obs_pl, pf)

    total = sum(len(b) for b in boxes_per_group)
    assert list(batch.layers.keys()) == ["raw"]
    rows = batch.layers["raw"]
    assert len(rows) == total
    assert all(r.shape == (4, 4) and r.dtype == np.float32 for r in rows)

    stacked = np.stack(rows, axis=0)
    assert stacked.shape == (total, 4, 4)

    expected_sigs: set[tuple] = set()
    for image, boxes in zip(images, boxes_per_group, strict=True):
        for crop in _crops_from(image, boxes):
            expected_sigs.add(tuple(crop.ravel()))
    got_sigs = {tuple(r.ravel()) for r in rows}
    assert got_sigs == expected_sigs


def test_spatial_reconstructor_as_spatial_batch_ragged(ragged_crop_atlas):
    """Ragged crops keep their native shapes inside the layer list."""
    atlas, images, boxes_per_group = ragged_crop_atlas
    image = images[0]
    boxes = boxes_per_group[0]

    obs_pl = atlas.query()._materialize_rows()
    pf = atlas.pointer_fields["image_crops"]

    batch = SpatialReconstructor().as_spatial_batch(atlas, obs_pl, pf)

    rows = batch.layers["raw"]
    assert isinstance(rows, list)
    assert len(rows) == len(boxes)
    assert all(isinstance(a, np.ndarray) for a in rows)
    assert all(a.dtype == np.float32 for a in rows)

    expected = _crops_from(image, boxes)
    expected_sigs = {(c.shape, tuple(c.ravel())) for c in expected}
    got_sigs = {(a.shape, tuple(a.ravel())) for a in rows}
    assert got_sigs == expected_sigs


def test_spatial_reconstructor_as_spatial_batch_two_groups(two_group_uniform_crop_atlas):
    """Results from multiple zarr groups are concatenated into one flat layer list."""
    atlas, images, boxes_per_group = two_group_uniform_crop_atlas

    obs_pl = atlas.query()._materialize_rows()
    pf = atlas.pointer_fields["image_crops"]

    batch = SpatialReconstructor().as_spatial_batch(atlas, obs_pl, pf)

    rows = batch.layers["raw"]
    total = sum(len(b) for b in boxes_per_group)
    assert len(rows) == total
    assert all(a.shape == (4, 4) for a in rows)

    expected_sigs: set[tuple] = set()
    for image, boxes in zip(images, boxes_per_group, strict=True):
        for crop in _crops_from(image, boxes):
            expected_sigs.add((crop.shape, tuple(crop.ravel())))
    got_sigs = {(a.shape, tuple(a.ravel())) for a in rows}
    assert got_sigs == expected_sigs


def test_spatial_reconstructor_as_spatial_batch_empty(ragged_crop_atlas):
    """Empty obs_pl returns an empty batch (no group reads attempted)."""
    atlas, _images, _boxes = ragged_crop_atlas

    obs_pl = atlas.query()._materialize_rows().head(0)
    pf = atlas.pointer_fields["image_crops"]

    batch = SpatialReconstructor().as_spatial_batch(atlas, obs_pl, pf)
    assert batch.layers["raw"] == []
