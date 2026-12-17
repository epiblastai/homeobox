"""AtlasQuery: fluent query builder for reading rows from a RaggedAtlas."""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import mudata as mu
    from lancedb.query import LanceQueryBuilder

    from homeobox.batch_types import SpatialTileBatch
    from homeobox.dataloader import (
        MultimodalHoxDataset,
        UnimodalHoxDataset,
        UnimodalHoxIterableDataset,
    )
    from homeobox.fragments.reconstruction import FragmentResult
    from homeobox.multimodal import MultimodalResult

import anndata as ad
import numpy as np
import polars as pl

from homeobox.atlas import RaggedAtlas
from homeobox.group_specs import get_spec
from homeobox.reconstruction import _build_obs_only_anndata, _pointer_field_names_from_obs
from homeobox.schema import PointerField
from homeobox.util import sql_escape


class AtlasQuery:
    """Fluent query builder for reading rows from a RaggedAtlas."""

    def __init__(self, atlas: RaggedAtlas, obs_table_name: str | None = None) -> None:
        self._atlas = atlas
        name, table = atlas._resolve_obs_table(obs_table_name=obs_table_name)
        self._obs_table_name = name
        self._obs_table = table
        self._pointer_fields = atlas.pointer_fields_for(name)
        self._search_query: np.ndarray | list[float] | str | None = None
        self._search_kwargs: dict = {}
        self._where_clause: str | None = None
        self._offset_n: int | None = None
        self._limit_n: int | None = None
        self._select_columns: list[str] | None = None
        self._feature_spaces: list[str] | None = None
        self._field_names: list[str] | None = None
        self._layer_overrides: dict[str, list[str]] = {}
        self._feature_join: Literal["union", "intersection"] = "union"
        self._feature_filter: dict[str, list[str]] = {}
        self._balanced_limit_n: int | None = None
        self._balanced_limit_column: str | None = None

    @property
    def pointer_field_names(self) -> list[str]:
        return list(self._pointer_fields.keys())

    @property
    def obs_table_name(self) -> str:
        """Name of the obs table this query targets."""
        return self._obs_table_name

    def search(
        self,
        query: "np.ndarray | list[float] | str | None" = None,
        *,
        vector_column_name: str | None = None,
        query_type: str = "auto",
        fts_columns: str | list[str] | None = None,
    ) -> "AtlasQuery":
        """Add a vector or full-text search to the query.

        Parameters are forwarded to ``lancedb.Table.search()``.

        Parameters
        ----------
        query:
            A vector (ndarray / list), full-text search string, or ``None``
            for a full scan.
        vector_column_name:
            Which vector column to search against.
        query_type:
            One of ``"auto"``, ``"vector"``, ``"fts"``, or ``"hybrid"``.
        fts_columns:
            Column(s) to search for full-text queries.
        """
        self._search_query = query
        self._search_kwargs = {
            "vector_column_name": vector_column_name,
            "query_type": query_type,
            "fts_columns": fts_columns,
        }
        return self

    def select(self, columns: list[str]) -> "AtlasQuery":
        """Select specific metadata columns to return.

        Pointer columns required for AnnData reconstruction are always
        loaded internally, even if not listed here.

        Parameters
        ----------
        columns:
            Column names to include in the results.
        """
        if not isinstance(columns, list):
            raise ValueError("Columns must be a list")
        self._select_columns = columns
        return self

    def where(self, condition: str) -> "AtlasQuery":
        """Add a SQL WHERE filter (LanceDB syntax)."""
        self._where_clause = condition
        return self

    def offset(self, n: int) -> "AtlasQuery":
        """Skip the first *n* rows before returning results."""
        self._offset_n = n
        return self

    def limit(self, n: int) -> "AtlasQuery":
        """Limit the number of rows returned."""
        if self._balanced_limit_n is not None:
            raise ValueError("Cannot use both limit() and balanced_limit() on the same query")
        self._limit_n = n
        return self

    def balanced_limit(self, n: int, column: str) -> "AtlasQuery":
        """Limit rows, drawing equally from each unique value of *column*.

        The result contains at most *n* rows, split evenly across each
        unique value of *column* that passes any ``.where()`` filter.

        Cannot be combined with ``.limit()``.
        """
        if self._limit_n is not None:
            raise ValueError("Cannot use both limit() and balanced_limit() on the same query")
        self._balanced_limit_n = n
        self._balanced_limit_column = column
        return self

    def feature_spaces(self, *spaces: str) -> "AtlasQuery":
        """Restrict reconstruction to pointer fields in the listed feature spaces.

        Acts as a modality-level filter: every pointer field whose
        ``feature_space`` matches is included. Use :meth:`select_fields` for
        exact-field selection when multiple fields share a feature space.
        """
        known = {pf.feature_space for pf in self._pointer_fields.values()}
        unknown = set(spaces) - known
        if unknown:
            raise ValueError(
                f"Unknown feature space(s): {sorted(unknown)}. Available: {sorted(known)}"
            )
        self._feature_spaces = list(spaces)
        return self

    def select_fields(self, *field_names: str) -> "AtlasQuery":
        """Restrict reconstruction to specific pointer-field attribute names.

        Unlike :meth:`feature_spaces` (which selects by modality), this
        selects exact pointer columns — useful when a schema declares
        multiple columns in the same feature space (e.g. ``cycle1_image_tiles``
        and ``cycle2_image_tiles``).
        """
        known = set(self._pointer_fields.keys())
        unknown = set(field_names) - known
        if unknown:
            raise ValueError(
                f"Unknown pointer field(s): {sorted(unknown)}. Available: {sorted(known)}"
            )
        self._field_names = list(field_names)
        return self

    def layers(self, feature_space: str, names: list[str]) -> "AtlasQuery":
        """Specify which layers to read for a given feature space."""
        self._layer_overrides[feature_space] = names
        return self

    def features(self, uids: list[str], feature_space: str) -> "AtlasQuery":
        """Filter output to specific features by global UID.

        When set, reconstruction for this feature space returns only the
        requested features. The ``feature_join`` setting is ignored for
        filtered feature spaces; intersection semantics are used.
        """
        if feature_space not in self._atlas.registry_tables:
            known = sorted(self._atlas.registry_tables.keys())
            raise ValueError(f"No registry for feature space '{feature_space}'. Available: {known}")
        self._feature_filter[feature_space] = list(uids)
        return self

    def feature_join(self, join: Literal["union", "intersection"]) -> "AtlasQuery":
        """Set how features are joined across zarr groups.

        ``"union"`` (default) includes all features from any group.
        ``"intersection"`` includes only features present in every group.
        """
        self._feature_join = join
        return self

    # -- Execution ----------------------------------------------------------

    @staticmethod
    def _combine_where_clauses(*clauses: str | None) -> str | None:
        parts = [clause for clause in clauses if clause]
        if not parts:
            return None
        return " AND ".join(f"({part})" for part in parts)

    @staticmethod
    def _pointer_presence_filter(field_names: list[str] | tuple[str, ...]) -> str | None:
        if not field_names:
            return None
        # Have to check `zarr_group` because top level structs are not recognized
        # as being null, i.e., `f"{field} IS NOT NULL"` doesn't work
        return " AND ".join(f"{field}.zarr_group IS NOT NULL" for field in field_names)

    def _build_base_query(self, extra_where: str | None = None) -> "LanceQueryBuilder":
        """Build a query with search, where, and limit applied (no column selection)."""
        q = self._obs_table.search(self._search_query, **self._search_kwargs)
        where_clause = self._combine_where_clauses(self._where_clause, extra_where)
        if where_clause is not None:
            q = q.where(where_clause)
        if self._offset_n is not None:
            q = q.offset(self._offset_n)
        if self._limit_n is not None:
            q = q.limit(self._limit_n)
        elif self._search_query is not None:
            # lancedb search() defaults to 10 rows when no limit is set.
            # For FTS MatchQuery this is safe: it only returns actual matches.
            q = q.limit(1_000_000)
        return q

    def _build_scanner(self, extra_where: str | None = None) -> "LanceQueryBuilder":
        """Build a LanceDB query from the current state."""
        q = self._build_base_query(extra_where=extra_where)
        if self._select_columns is not None:
            pointer_cols = list(self._pointer_fields.keys())
            columns = list(dict.fromkeys(self._select_columns + pointer_cols))
            q = q.select(columns)
        return q

    @staticmethod
    def _drop_score(df: pl.DataFrame) -> pl.DataFrame:
        """Drop the ``_score`` column injected by lancedb search, if present."""
        if "_score" in df.columns:
            return df.drop("_score")
        return df

    def _materialize_rows(self, require_present_fields: list[str] | None = None) -> pl.DataFrame:
        """Materialise the obs DataFrame, respecting balanced_limit if set."""
        presence_filter = self._pointer_presence_filter(require_present_fields or [])
        if self._balanced_limit_n is not None:
            return self._drop_score(self._materialize_balanced(extra_where=presence_filter))
        return self._drop_score(self._build_scanner(extra_where=presence_filter).to_polars())

    def _materialize_rows_for_dataset(
        self, require_present_fields: list[str] | None = None
    ) -> pl.DataFrame:
        """Materialise a lightweight obs DataFrame with row IDs for UnimodalHoxDataset.

        Returns only pointer columns + ``_rowid`` (lance's built-in row ID).
        Metadata is loaded lazily per batch via ``take_row_ids``.
        """
        presence_filter = self._pointer_presence_filter(require_present_fields or [])
        if self._balanced_limit_n is not None:
            return self._drop_score(
                self._materialize_balanced_for_dataset(extra_where=presence_filter)
            )

        q = self._build_base_query(extra_where=presence_filter).with_row_id(True)
        pointer_cols = list(self._pointer_fields.keys())
        q = q.select(pointer_cols)
        return self._drop_score(q.to_polars())

    def _discover_balanced_groups(self, column: str, extra_where: str | None = None) -> list:
        """Discover unique values of *column* across all matching rows."""
        q = self._obs_table.search(self._search_query, **self._search_kwargs)
        where_clause = self._combine_where_clauses(self._where_clause, extra_where)
        if where_clause is not None:
            q = q.where(where_clause)
        if self._search_query is not None:
            # lancedb search() defaults to 10 rows; override so discovery
            # sees all matching rows (MatchQuery returns only real matches).
            q = q.limit(1_000_000)
        return q.select([column]).to_polars()[column].unique().to_list()

    def _materialize_balanced_for_dataset(self, extra_where: str | None = None) -> pl.DataFrame:
        """Two-phase balanced materialisation returning only pointers + _rowid."""
        column = self._balanced_limit_column
        assert column is not None

        unique_values = self._discover_balanced_groups(column, extra_where=extra_where)
        n_groups = len(unique_values)
        if n_groups == 0:
            pointer_cols = list(self._pointer_fields.keys())
            q = (
                self._build_base_query(extra_where=extra_where)
                .with_row_id(True)
                .select(pointer_cols)
            )
            return q.to_polars().head(0)

        per_group = self._balanced_limit_n // n_groups
        pointer_cols = list(self._pointer_fields.keys())

        frames: list[pl.DataFrame] = []
        for val in unique_values:
            escaped = sql_escape(str(val))
            group_filter = f"{column} = '{escaped}'"
            combined = self._combine_where_clauses(self._where_clause, extra_where, group_filter)

            q = self._obs_table.search(self._search_query, **self._search_kwargs)
            q = q.where(combined).limit(per_group).with_row_id(True)
            q = q.select(pointer_cols)
            frames.append(q.to_polars())

        return pl.concat(frames)

    def _materialize_balanced(self, extra_where: str | None = None) -> pl.DataFrame:
        """Two-phase balanced materialisation."""
        column = self._balanced_limit_column
        assert column is not None

        unique_values = self._discover_balanced_groups(column, extra_where=extra_where)
        n_groups = len(unique_values)
        if n_groups == 0:
            return self._build_scanner(extra_where=extra_where).to_polars().head(0)

        per_group = self._balanced_limit_n // n_groups

        # Phase 2: one sub-query per group
        frames: list[pl.DataFrame] = []
        for val in unique_values:
            escaped = sql_escape(str(val))
            group_filter = f"{column} = '{escaped}'"
            combined = self._combine_where_clauses(self._where_clause, extra_where, group_filter)

            q = self._obs_table.search(self._search_query, **self._search_kwargs)
            q = q.where(combined).limit(per_group)
            if self._select_columns is not None:
                pointer_cols = list(self._pointer_fields.keys())
                columns = list(dict.fromkeys(self._select_columns + pointer_cols))
                q = q.select(columns)
            frames.append(q.to_polars())

        return pl.concat(frames)

    def _active_pointer_fields(self) -> dict[str, PointerField]:
        """Return pointer fields selected for reconstruction."""
        pfs = self._pointer_fields
        if self._field_names is not None:
            return {k: pfs[k] for k in self._field_names}
        if self._feature_spaces is not None:
            return {k: v for k, v in pfs.items() if v.feature_space in self._feature_spaces}
        if self._feature_filter:
            filtered_spaces = set(self._feature_filter)
            return {k: v for k, v in pfs.items() if v.feature_space in filtered_spaces}
        return pfs

    def _validate_feature_filters_for_fields(
        self,
        fields: dict[str, PointerField],
        *,
        context: str,
    ) -> None:
        """Reject feature filters that cannot apply to the selected pointer fields."""
        if not self._feature_filter:
            return
        selected_spaces = {pf.feature_space for pf in fields.values()}
        mismatched = set(self._feature_filter) - selected_spaces
        if mismatched:
            raise ValueError(
                f"{context} selected pointer field(s) in feature space(s) "
                f"{sorted(selected_spaces)}, but features() was set for "
                f"{sorted(mismatched)}."
            )

    def _resolve_single_anndata_field(self) -> PointerField | None:
        active_pfs = self._active_pointer_fields()
        self._validate_feature_filters_for_fields(active_pfs, context="to_anndata")
        if not active_pfs:
            return None

        anndata_pfs = {
            name: pf
            for name, pf in active_pfs.items()
            if "as_anndata" in get_spec(pf.feature_space).valid_endpoints()
        }
        if not anndata_pfs:
            first = next(iter(active_pfs.values()))
            endpoints = get_spec(first.feature_space).valid_endpoints()
            raise TypeError(
                f"Feature space '{first.feature_space}' does not support as_anndata. "
                f"Valid endpoints: {endpoints}"
            )
        if len(anndata_pfs) > 1:
            raise ValueError(
                "to_anndata() requires exactly one AnnData-capable pointer field. "
                f"Selected fields: {sorted(anndata_pfs)}. Use select_fields(...) "
                "or feature_spaces(...) to choose one."
            )
        return next(iter(anndata_pfs.values()))

    def _validate_feature_filter_for_field(self, field_name: str, *, context: str) -> PointerField:
        pf = self._pointer_fields[field_name]
        self._validate_feature_filters_for_fields({field_name: pf}, context=context)
        return pf

    def count(self, group_by: str | list[str] | None = None) -> "pl.DataFrame | int":
        """Count rows, optionally grouped by metadata columns.

        Only the grouping columns are fetched from LanceDB, so this is much
        cheaper than ``to_polars()`` for large atlases.

        Parameters
        ----------
        group_by:
            Column name(s) to group by.  If ``None``, returns a scalar count.

        Returns
        -------
        int
            Total row count when ``group_by`` is ``None``.
        pl.DataFrame
            DataFrame with one row per group and a ``count`` column otherwise.
        """
        q = self._build_base_query()

        if group_by is None:
            # Fetch only a single cheap column to count rows
            any_col = self._obs_table.schema.names[0]
            return len(q.select([any_col]).to_arrow())

        cols = [group_by] if isinstance(group_by, str) else list(group_by)
        result = q.select(cols).to_polars()
        return result.group_by(cols).agg(pl.len().alias("count")).sort(cols)

    def to_polars(self) -> pl.DataFrame:
        """Execute the query and return a Polars DataFrame of obs metadata."""
        result = self._materialize_rows()
        pointer_cols = _pointer_field_names_from_obs(result)
        if pointer_cols:
            keep = [c for c in result.columns if c not in pointer_cols]
            result = result.select(keep)
        return result

    def to_anndata(self) -> ad.AnnData:
        """Execute the query and reconstruct an AnnData.

        Exactly one AnnData-capable pointer field must be active. Use
        :meth:`select_fields` or :meth:`feature_spaces` to disambiguate
        multi-modal schemas, or :meth:`to_mudata` for multi-modal output.
        """
        return self.anndata_from_rows(self.materialize_anndata_rows())

    # FIXME: Only to_anndata is split into materialize/reconstruct halves so
    # far. Generalize the split to every query endpoint (to_mudata,
    # to_multimodal, to_fragments, to_spatial_batch, to_batches, ...) so a
    # search server can materialize rows and a client can reconstruct them.

    def materialize_anndata_rows(self) -> pl.DataFrame:
        """Run the search half of :meth:`to_anndata` and return its obs rows.

        The rows include the pointer columns that :meth:`anndata_from_rows`
        needs. They are only valid against the atlas version that produced
        them.
        """
        pf = self._resolve_single_anndata_field()
        if pf is None:
            return self._materialize_rows()
        return self._materialize_rows(require_present_fields=[pf.field_name])

    def anndata_from_rows(self, obs_pl: pl.DataFrame) -> ad.AnnData:
        """Reconstruct an AnnData from rows returned by :meth:`materialize_anndata_rows`.

        This query must select the same pointer field as the query that
        materialized the rows (same ``select_fields``/``feature_spaces``), and
        its atlas must be checked out at the same version. Feature filters
        (``features``, ``layers``) only apply here.
        """
        pf = self._resolve_single_anndata_field()
        if pf is None or obs_pl.is_empty():
            return _build_obs_only_anndata(obs_pl)
        if pf.field_name not in obs_pl.columns:
            raise ValueError(
                f"obs rows are missing pointer column '{pf.field_name}'; they were "
                "materialized for a different pointer field."
            )
        return self._reconstruct_single_space_anndata(obs_pl, pf)

    def to_mudata(self) -> "mu.MuData":
        """Execute the query and return a MuData with one modality per feature space.

        Non-AnnData modalities (fragments, raw arrays) are silently dropped
        with a warning. Use :meth:`to_multimodal` for full heterogeneous access.
        """
        return self.to_multimodal().to_mudata()

    def to_multimodal(self) -> "MultimodalResult":
        """Execute the query and return all active modalities in their native format.

        Each modality is reconstructed as its natural type:

        - AnnData for matrix-based modalities (gene expression, protein abundance, etc.)
        - :class:`~homeobox.fragments.reconstruction.FragmentResult` for chromatin accessibility
        - :class:`~homeobox.batch_types.SpatialTileBatch` for spatial fields without
          feature annotations (image tiles, image crops)

        Returns
        -------
        MultimodalResult
            Container with shared ``obs``, per-modality data in ``mod``,
            and boolean presence masks in ``present``.
        """
        from homeobox.multimodal import MultimodalResult
        from homeobox.reconstruction import _build_obs_df

        active_pfs = self._active_pointer_fields()
        self._validate_feature_filters_for_fields(active_pfs, context="to_multimodal")

        obs_pl = self._materialize_rows()
        obs = _build_obs_df(obs_pl)

        if obs_pl.is_empty():
            return MultimodalResult(obs=obs)

        from homeobox.batch_types import SpatialTileBatch

        mod: dict[str, ad.AnnData | SpatialTileBatch] = {}
        present: dict[str, np.ndarray] = {}

        for pf in active_pfs.values():
            spec = get_spec(pf.feature_space)
            reconstructor = spec.reconstructor
            endpoints = spec.valid_endpoints()

            # Compute presence mask from pointer column
            ptr_col = obs_pl[pf.field_name]
            zg_series = ptr_col.struct.field("zarr_group")
            mask = zg_series.is_not_null().to_numpy()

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
                result = reconstructor.as_fragments(
                    self._atlas,
                    obs_pl,
                    pf,
                )
            elif "as_spatial_batch" in endpoints and not spec.has_var_df:
                result = reconstructor.as_spatial_batch(
                    self._atlas,
                    obs_pl,
                    pf,
                    layer_overrides=self._layer_overrides.get(pf.feature_space),
                )
            else:
                result = self._reconstruct_single_space_anndata(obs_pl, pf)

            mod[pf.field_name] = result
            present[pf.field_name] = mask

        return MultimodalResult(obs=obs, mod=mod, present=present)

    def to_fragments(self, field_name: str = "chromatin_accessibility") -> "FragmentResult":
        """Reconstruct a single fragment-based pointer field.

        Parameters
        ----------
        field_name
            Pointer-field attribute name whose feature_space exposes an
            ``as_fragments`` endpoint (e.g. chromatin accessibility).
        """
        pf = self._validate_feature_filter_for_field(field_name, context="to_fragments")
        spec = get_spec(pf.feature_space)
        endpoints = spec.valid_endpoints()
        if "as_fragments" not in endpoints:
            raise TypeError(
                f"Field '{field_name}' (feature_space='{pf.feature_space}') does not "
                f"support as_fragments. Valid endpoints: {endpoints}"
            )

        obs_pl = self._materialize_rows(require_present_fields=[pf.field_name])
        return spec.reconstructor.as_fragments(
            self._atlas,
            obs_pl,
            pf,
        )

    def to_spatial_batch(self, field_name: str) -> "SpatialTileBatch":
        """Reconstruct a single spatial pointer field as a :class:`SpatialTileBatch`.

        The batch is always list-backed: each layer holds one ndarray per
        present row, preserving native crop shapes. Callers that need a
        stacked array can ``np.stack(batch.layers[layer_name], axis=0)``
        when crops share a uniform shape.

        Parameters
        ----------
        field_name
            Pointer-field attribute name whose feature_space exposes an
            ``as_spatial_batch`` endpoint (e.g. image tiles, image crops).
        """
        pf = self._validate_feature_filter_for_field(field_name, context="to_spatial_batch")
        spec = get_spec(pf.feature_space)
        endpoints = spec.valid_endpoints()
        if "as_spatial_batch" not in endpoints:
            raise TypeError(
                f"Field '{field_name}' (feature_space='{pf.feature_space}') does not "
                f"support as_spatial_batch. Valid endpoints: {endpoints}"
            )

        obs_pl = self._materialize_rows(require_present_fields=[pf.field_name])
        return spec.reconstructor.as_spatial_batch(
            self._atlas,
            obs_pl,
            pf,
            layer_overrides=self._layer_overrides.get(pf.feature_space),
        )

    def to_batches(self, batch_size: int = 1024) -> Iterator[ad.AnnData]:
        """Stream results as AnnData batches.

        Each batch contains up to ``batch_size`` rows. BatchArray readers
        and remap arrays are cached on the atlas for reuse across batches.

        When ``balanced_limit`` is active, the full balanced result is
        materialised first and then chunked in Python.
        """
        pf = self._resolve_single_anndata_field()

        if self._balanced_limit_n is not None:
            require_fields = [pf.field_name] if pf is not None else None
            obs_pl = self._materialize_rows(require_present_fields=require_fields)
            for offset in range(0, len(obs_pl), batch_size):
                chunk = obs_pl.slice(offset, batch_size)
                if chunk.is_empty():
                    continue
                if pf is None:
                    yield _build_obs_only_anndata(chunk)
                else:
                    yield self._reconstruct_single_space_anndata(chunk, pf)
            return

        presence_filter = self._pointer_presence_filter([pf.field_name] if pf is not None else [])
        q = self._build_scanner(extra_where=presence_filter)
        reader = q.to_batches(batch_size=batch_size)

        if pf is None:
            for batch in reader:
                if batch.num_rows == 0:
                    continue
                yield _build_obs_only_anndata(pl.from_arrow(batch))
            return

        for batch in reader:
            if batch.num_rows == 0:
                continue
            yield self._reconstruct_single_space_anndata(pl.from_arrow(batch), pf)

    def to_unimodal_dataset(
        self,
        field_name: str,
        layer_overrides: list[str] | None = None,
        metadata_columns: list[str] | None = None,
        *,
        mode: Literal["map", "iterable"] = "map",
        batch_size: int | None = None,
        io_batch_size: int | None = None,
        prefetch: int = 2,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 0,
    ) -> "UnimodalHoxDataset | UnimodalHoxIterableDataset":
        """Create a UnimodalHoxDataset for fast ML training iteration.

        Unlike :meth:`to_batches` (which reconstructs full AnnData per batch),
        this returns a dataset that yields lightweight
        :class:`~homeobox.batch_types.SparseBatch`,
        :class:`~homeobox.batch_types.DenseFeatureBatch`, or
        :class:`~homeobox.batch_types.SpatialTileBatch` objects.

        Use :func:`~homeobox.dataloader.make_loader` to wrap the dataset
        in a ``torch.utils.data.DataLoader``.

        Parameters
        ----------
        field_name:
            Pointer-field attribute name on the obs schema.
        layer_overrides:
            Which layers to read within the pointer field's feature space.
            When ``None``, all required layers from the spec are read.
        metadata_columns:
            Obs column names to include as metadata on each batch.
        mode:
            ``"map"`` (default) returns a map-style
            :class:`~homeobox.dataloader.UnimodalHoxDataset` that reads one
            training batch per ``__getitems__`` call. ``"iterable"`` returns a
            :class:`~homeobox.dataloader.UnimodalHoxIterableDataset` that reads
            large I/O blocks and slices them into training batches, with
            in-process prefetch overlap.
        batch_size:
            Iterable mode only. Rows per yielded training batch. Required when
            ``mode == "iterable"``.
        io_batch_size:
            Iterable mode only. Rows per zarr fetch. Required when
            ``mode == "iterable"``.
        prefetch:
            Iterable mode only. Number of I/O blocks kept in flight.
        shuffle:
            Iterable mode only. Shuffle the global row order each epoch.
        drop_last:
            Iterable mode only. Drop the trailing partial training batch.
        seed:
            Iterable mode only. Seed for the shuffle RNG (combined with the
            epoch counter).

        Notes
        -----
        If a feature filter was set on this query (via
        :meth:`~homeobox.query.AtlasQuery.features`), the returned dataset's
        feature space is automatically restricted to those features
        (``wanted_globals`` is derived from the filter; ``n_features``
        reflects the filtered count).
        """
        from homeobox.dataloader import UnimodalHoxDataset, UnimodalHoxIterableDataset
        from homeobox.group_specs import get_spec

        pf = self._validate_feature_filter_for_field(field_name, context="to_unimodal_dataset")
        feature_space = pf.feature_space
        spec = get_spec(feature_space)

        obs_pl = self._materialize_rows_for_dataset(require_present_fields=[field_name])

        wanted_globals = None
        if feature_space in self._feature_filter and spec.has_var_df:
            from homeobox.feature_layouts import resolve_feature_uids_to_global_indices

            wanted_globals = resolve_feature_uids_to_global_indices(
                self._atlas.registry_tables[feature_space],
                self._feature_filter[feature_space],
            )

        if mode not in ("map", "iterable"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'map' or 'iterable'")

        inner = UnimodalHoxDataset(
            atlas=self._atlas,
            obs_pl=obs_pl,
            field_name=field_name,
            layer_overrides=layer_overrides,
            metadata_columns=metadata_columns,
            wanted_globals=wanted_globals,
            obs_table_name=self._obs_table_name,
        )

        if mode == "map":
            return inner

        if batch_size is None or io_batch_size is None:
            raise ValueError("mode='iterable' requires both batch_size and io_batch_size to be set")
        return UnimodalHoxIterableDataset(
            inner,
            batch_size=batch_size,
            io_batch_size=io_batch_size,
            prefetch=prefetch,
            shuffle=shuffle,
            drop_last=drop_last,
            seed=seed,
        )

    def to_multimodal_dataset(
        self,
        field_names: list[str],
        layer_overrides: dict[str, list[str] | None] | None = None,
        metadata_columns: list[str] | None = None,
    ) -> "MultimodalHoxDataset":
        """Create a MultimodalHoxDataset for within-row multimodal training.

        Each yielded :class:`~homeobox.dataloader.MultimodalBatch` contains
        one sub-batch per modality with only the rows that have that
        modality present. A ``present`` mask tracks membership. No fill
        values are added.

        Use :func:`~homeobox.dataloader.make_loader` to wrap the dataset
        in a ``torch.utils.data.DataLoader``.

        Parameters
        ----------
        field_names:
            Ordered list of pointer-field attribute names to include.
        layer_overrides:
            Optional ``{field_name: list_of_layer_names | None}`` mapping. Per
            field, ``None`` (or a missing entry) reads all required layers
            from the spec.
        metadata_columns:
            Obs column names to include as metadata on each batch.
        """
        from homeobox.dataloader import MultimodalHoxDataset
        from homeobox.group_specs import get_spec

        resolved_pfs = {fn: self._pointer_fields[fn] for fn in field_names}
        self._validate_feature_filters_for_fields(resolved_pfs, context="to_multimodal_dataset")

        obs_pl = self._materialize_rows_for_dataset()

        wanted_globals: dict[str, np.ndarray] | None = None
        for fn, pf in resolved_pfs.items():
            fs_spec = get_spec(pf.feature_space)
            if pf.feature_space in self._feature_filter and fs_spec.has_var_df:
                from homeobox.feature_layouts import resolve_feature_uids_to_global_indices

                wg = resolve_feature_uids_to_global_indices(
                    self._atlas.registry_tables[pf.feature_space],
                    self._feature_filter[pf.feature_space],
                )
                if wanted_globals is None:
                    wanted_globals = {}
                wanted_globals[fn] = wg

        return MultimodalHoxDataset(
            atlas=self._atlas,
            obs_pl=obs_pl,
            field_names=field_names,
            layer_overrides=layer_overrides,
            metadata_columns=metadata_columns,
            wanted_globals=wanted_globals,
            obs_table_name=self._obs_table_name,
        )

    # -- Reconstruction internals -------------------------------------------

    def _reconstruct_single_space_anndata(
        self,
        obs_pl: pl.DataFrame,
        pf: PointerField,
    ) -> ad.AnnData:
        """Reconstruct an AnnData for a single feature space."""
        spec = get_spec(pf.feature_space)
        endpoints = spec.valid_endpoints()
        if "as_anndata" not in endpoints:
            raise TypeError(
                f"Feature space '{pf.feature_space}' does not support as_anndata. "
                f"Valid endpoints: {endpoints}"
            )

        wanted_globals = None
        if pf.feature_space in self._feature_filter:
            from homeobox.feature_layouts import resolve_feature_uids_to_global_indices

            wanted_globals = resolve_feature_uids_to_global_indices(
                self._atlas.registry_tables[pf.feature_space],
                self._feature_filter[pf.feature_space],
            )

        return spec.reconstructor.as_anndata(
            self._atlas,
            obs_pl,
            pf,
            layer_overrides=self._layer_overrides.get(pf.feature_space),
            feature_join=self._feature_join,
            wanted_globals=wanted_globals,
        )
