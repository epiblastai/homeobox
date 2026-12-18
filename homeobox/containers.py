"""Data containers: the rows a query matched plus how to build an output from them.

A container starts out as a description of the output you want. Passing it to
:meth:`AtlasQuery.to_container` runs the search and returns a filled copy that
holds the matching obs rows. :meth:`DataContainer.build` then reads the arrays
those rows point at. A filled container is plain data and can be pickled.
"""

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Literal, Self, TypeVar

import anndata as ad
import numpy as np
import polars as pl

from homeobox.group_specs import get_spec
from homeobox.reconstruction import _build_obs_only_anndata
from homeobox.schema import PointerField

if TYPE_CHECKING:
    from homeobox.atlas import RaggedAtlas
    from homeobox.batch_types import SpatialTileBatch
    from homeobox.fragments.reconstruction import FragmentResult
    from homeobox.multimodal import MultimodalResult
    from homeobox.query import AtlasQuery

T = TypeVar("T")


@dataclass(kw_only=True)
class DataContainer(ABC, Generic[T]):
    """Base class for the outputs a query can produce.

    Subclasses declare their options as dataclass fields, and implement
    :meth:`resolve`, :attr:`required_fields` and :meth:`_build`.

    The three fields below are set by :meth:`AtlasQuery.to_container`.
    """

    rows: pl.DataFrame | None = None
    """Obs rows matched by the query, including their pointer columns."""
    obs_table_name: str | None = None
    """Obs table the rows came from."""
    atlas_version: int | None = None
    """Atlas version the rows are valid against."""

    @abstractmethod
    def resolve(self, query: "AtlasQuery") -> Self:
        """Return a copy with every unset option filled in from *query*.

        Options set on the container win over the query's fluent settings
        (``select_fields``, ``feature_spaces``, ``layers``, ``features``,
        ``feature_join``). After this the container no longer depends on the
        query.
        """

    @property
    @abstractmethod
    def required_fields(self) -> list[str]:
        """Pointer fields a row must have for it to be part of the output."""

    @abstractmethod
    def _build(self, atlas: "RaggedAtlas", rows: pl.DataFrame) -> T:
        """Read the arrays *rows* point at."""

    @property
    def is_filled(self) -> bool:
        return self.rows is not None

    def filled(self, rows: pl.DataFrame, *, obs_table_name: str, atlas_version: int | None) -> Self:
        """Return a copy that holds *rows*."""
        return dataclasses.replace(
            self, rows=rows, obs_table_name=obs_table_name, atlas_version=atlas_version
        )

    def build(self, atlas: "RaggedAtlas") -> T:
        """Read the arrays the rows point at and return the output.

        *atlas* must be checked out at the version the rows were matched at.
        """
        if self.rows is None:
            raise ValueError(
                f"{type(self).__name__} has no rows. Fill it with "
                "AtlasQuery.to_container(...) before calling build()."
            )
        if atlas._checked_out_version != self.atlas_version:
            raise ValueError(
                f"{type(self).__name__} rows were matched at atlas version "
                f"{self.atlas_version}, but the atlas is checked out at version "
                f"{atlas._checked_out_version}."
            )
        return self._build(atlas, self.rows)

    def _pointer_field(self, atlas: "RaggedAtlas", field_name: str) -> PointerField:
        pfs = atlas.pointer_fields_for(self.obs_table_name)
        if field_name not in pfs:
            raise ValueError(
                f"Unknown pointer field '{field_name}' for obs table "
                f"'{self.obs_table_name}'. Available: {sorted(pfs)}"
            )
        return pfs[field_name]

    def _require_columns(self, rows: pl.DataFrame, columns: list[str]) -> None:
        missing = [name for name in columns if name not in rows.columns]
        if missing:
            raise ValueError(f"{type(self).__name__} rows are missing column(s) {missing}.")


@dataclass(kw_only=True)
class AnnDataContainer(DataContainer[ad.AnnData]):
    """One pointer field reconstructed as an AnnData.

    Every option is optional. Anything left as ``None`` is taken from the
    query the container is passed to.
    """

    field: str | None = None
    """Pointer field to read. Stays ``None`` when the query has no pointer
    fields selected, in which case the output has ``obs`` only."""
    layers: list[str] | None = None
    """Layers to read. Defaults to the feature space's default layers."""
    features: list[str] | None = None
    """Global feature UIDs to keep. Defaults to all features."""
    feature_join: Literal["union", "intersection"] | None = None
    """How features are joined across zarr groups. Defaults to ``"union"``."""

    def resolve(self, query: "AtlasQuery") -> Self:
        if self.field is None:
            pf = query._resolve_single_anndata_field()
        else:
            if self.field not in query._pointer_fields:
                raise ValueError(
                    f"Unknown pointer field '{self.field}'. "
                    f"Available: {sorted(query._pointer_fields)}"
                )
            pf = query._resolve_endpoint_field(self.field, "anndata")
        if pf is None:
            return dataclasses.replace(self)

        def pick(own, from_query):
            return own if own is not None else from_query

        return dataclasses.replace(
            self,
            field=pf.field_name,
            layers=pick(self.layers, query._layer_overrides.get(pf.feature_space)),
            features=pick(self.features, query._feature_filter.get(pf.feature_space)),
            feature_join=pick(self.feature_join, query._feature_join),
        )

    @property
    def required_fields(self) -> list[str]:
        return [] if self.field is None else [self.field]

    def _build(self, atlas: "RaggedAtlas", rows: pl.DataFrame) -> ad.AnnData:
        if self.field is None or rows.is_empty():
            return _build_obs_only_anndata(rows)
        self._require_columns(rows, [self.field])
        return anndata_for_field(
            atlas,
            rows,
            self._pointer_field(atlas, self.field),
            layers=self.layers,
            features=self.features,
            feature_join=self.feature_join or "union",
        )


@dataclass(kw_only=True)
class FragmentsContainer(DataContainer["FragmentResult"]):
    """One fragment-based pointer field reconstructed as a ``FragmentResult``."""

    field: str = "chromatin_accessibility"
    """Pointer field to read. Its feature space must support ``as_fragments``."""

    def resolve(self, query: "AtlasQuery") -> Self:
        pf = query._resolve_endpoint_field(self.field, "fragments")
        return dataclasses.replace(self, field=pf.field_name)

    @property
    def required_fields(self) -> list[str]:
        return [self.field]

    def _build(self, atlas: "RaggedAtlas", rows: pl.DataFrame) -> "FragmentResult":
        self._require_columns(rows, [self.field])
        pf = self._pointer_field(atlas, self.field)
        return get_spec(pf.feature_space).reconstructor.as_fragments(atlas, rows, pf)


@dataclass(kw_only=True)
class SpatialBatchContainer(DataContainer["SpatialTileBatch"]):
    """One spatial pointer field reconstructed as a ``SpatialTileBatch``."""

    field: str
    """Pointer field to read. Its feature space must support ``as_spatial_batch``."""
    layers: list[str] | None = None
    """Layers to read. Defaults to the query's, then the feature space's defaults."""

    def resolve(self, query: "AtlasQuery") -> Self:
        pf = query._resolve_endpoint_field(self.field, "spatial_batch")
        layers = self.layers
        if layers is None:
            layers = query._layer_overrides.get(pf.feature_space)
        return dataclasses.replace(self, field=pf.field_name, layers=layers)

    @property
    def required_fields(self) -> list[str]:
        return [self.field]

    def _build(self, atlas: "RaggedAtlas", rows: pl.DataFrame) -> "SpatialTileBatch":
        self._require_columns(rows, [self.field])
        pf = self._pointer_field(atlas, self.field)
        return get_spec(pf.feature_space).reconstructor.as_spatial_batch(
            atlas, rows, pf, layer_overrides=self.layers
        )


@dataclass(kw_only=True)
class MultimodalContainer(DataContainer["MultimodalResult"]):
    """Several pointer fields, each reconstructed in its native format.

    Rows are kept whether or not a given modality is present for them. Call
    ``.to_mudata()`` on the built result for a MuData.
    """

    fields: list[str] | None = None
    """Pointer fields to read. Defaults to the query's selected fields."""
    layers: dict[str, list[str]] | None = None
    """Layers to read, keyed by feature space."""
    features: dict[str, list[str]] | None = None
    """Global feature UIDs to keep, keyed by feature space."""
    feature_join: Literal["union", "intersection"] | None = None
    """How features are joined across zarr groups. Defaults to ``"union"``."""

    def resolve(self, query: "AtlasQuery") -> Self:
        if self.fields is None:
            pfs = query._active_pointer_fields()
        else:
            unknown = sorted(set(self.fields) - set(query._pointer_fields))
            if unknown:
                raise ValueError(
                    f"Unknown pointer field(s): {unknown}. "
                    f"Available: {sorted(query._pointer_fields)}"
                )
            pfs = {name: query._pointer_fields[name] for name in self.fields}
        query._validate_feature_filters_for_fields(pfs, context="to_multimodal")

        spaces = {pf.feature_space for pf in pfs.values()}

        def pick(own, from_query):
            chosen = own if own is not None else from_query
            return {fs: list(v) for fs, v in chosen.items() if fs in spaces}

        return dataclasses.replace(
            self,
            fields=list(pfs),
            layers=pick(self.layers, query._layer_overrides),
            features=pick(self.features, query._feature_filter),
            feature_join=self.feature_join or query._feature_join,
        )

    @property
    def required_fields(self) -> list[str]:
        return []

    def _build(self, atlas: "RaggedAtlas", rows: pl.DataFrame) -> "MultimodalResult":
        from homeobox.multimodal import MultimodalResult
        from homeobox.reconstruction import _build_obs_df

        if self.fields is None:
            raise ValueError("MultimodalContainer has no fields; it was never resolved.")

        obs = _build_obs_df(rows)
        if rows.is_empty():
            return MultimodalResult(obs=obs)
        self._require_columns(rows, self.fields)

        layers = self.layers or {}
        features = self.features or {}
        mod: dict = {}
        present: dict[str, np.ndarray] = {}

        for field_name in self.fields:
            pf = self._pointer_field(atlas, field_name)
            spec = get_spec(pf.feature_space)
            reconstructor = spec.reconstructor
            endpoints = spec.valid_endpoints()

            mask = rows[field_name].struct.field("zarr_group").is_not_null().to_numpy()
            if not mask.any():
                continue

            # TODO: Might make sense to not just have `endpoint` but `default_endpoint`
            # instead. That specifies what the natural preferred type is. This isn't perfect
            # when there are cases where a reconstructor isn't oriented toward 1 specific feature
            # space (i.e., SpatialReconstructor can be for image tiles or image crops).
            # Dispatch to the appropriate endpoint:
            # fragments first (modality-native), then a SpatialTileBatch for
            # var-less spatial feature spaces, otherwise an AnnData.
            if "as_fragments" in endpoints:
                result = reconstructor.as_fragments(atlas, rows, pf)
            elif "as_spatial_batch" in endpoints and not spec.has_var_df:
                result = reconstructor.as_spatial_batch(
                    atlas, rows, pf, layer_overrides=layers.get(pf.feature_space)
                )
            else:
                result = anndata_for_field(
                    atlas,
                    rows,
                    pf,
                    layers=layers.get(pf.feature_space),
                    features=features.get(pf.feature_space),
                    feature_join=self.feature_join or "union",
                )

            mod[field_name] = result
            present[field_name] = mask

        return MultimodalResult(obs=obs, mod=mod, present=present)


def anndata_for_field(
    atlas: "RaggedAtlas",
    rows: pl.DataFrame,
    pf: PointerField,
    *,
    layers: list[str] | None,
    features: list[str] | None,
    feature_join: Literal["union", "intersection"],
) -> ad.AnnData:
    """Reconstruct the AnnData for one pointer field of *rows*."""
    spec = get_spec(pf.feature_space)
    endpoints = spec.valid_endpoints()
    if "as_anndata" not in endpoints:
        raise TypeError(
            f"Feature space '{pf.feature_space}' does not support as_anndata. "
            f"Valid endpoints: {endpoints}"
        )

    wanted_globals = None
    if features is not None:
        from homeobox.feature_layouts import resolve_feature_uids_to_global_indices

        wanted_globals = resolve_feature_uids_to_global_indices(
            atlas.registry_tables[pf.feature_space], features
        )

    return spec.reconstructor.as_anndata(
        atlas,
        rows,
        pf,
        layer_overrides=layers,
        feature_join=feature_join,
        wanted_globals=wanted_globals,
    )
