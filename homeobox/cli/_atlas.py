"""Resolving an atlas argument and reading its tables at a snapshot."""

import dataclasses
import functools
import json
import os
import sys

import lancedb
import pyarrow as pa

from homeobox.cli._config import load_config
from homeobox.cli._errors import HoxError, unknown
from homeobox.schema import POINTER_FEATURE_SPACE_METADATA_KEY, DatasetSchema, FeatureBaseSchema
from homeobox.schema.reconcile import StoredSchema

VERSION_TABLE = "atlas_versions"
LAYOUTS_TABLE = "_feature_layouts"
INTERNAL_TABLES = (VERSION_TABLE, LAYOUTS_TABLE)
DATASET_FIELDS = frozenset(DatasetSchema.model_fields)
REGISTRY_FIELDS = frozenset(FeatureBaseSchema.model_fields)


def notice(message: str) -> None:
    print(message, file=sys.stderr)


def looks_like_path(spec: str) -> bool:
    return (
        "://" in spec
        or "/" in spec
        or os.sep in spec
        or spec.startswith((".", "~"))
        or os.path.exists(spec)
    )


def db_uri_for(uri: str) -> str:
    """Normalize an atlas root or ``lance_db`` URI to the LanceDB connection URI."""
    if uri.startswith("file://"):
        uri = uri[len("file://") :]
    remote = "://" in uri
    uri = uri.rstrip("/")
    if not remote:
        uri = os.path.abspath(os.path.expanduser(uri))
    if not uri.endswith("lance_db"):
        uri += "/lance_db"
    if not remote and not os.path.isdir(uri):
        raise HoxError(f"No atlas found at {uri.rsplit('/lance_db', 1)[0]!r}.")
    return uri


@dataclasses.dataclass(frozen=True)
class AtlasRef:
    label: str
    db_uri: str
    storage_options: dict[str, str] | None


def resolve_atlas(spec: str) -> AtlasRef:
    """A configured atlas name, else a local path or URI."""
    entries = load_config()
    if spec in entries:
        entry = entries[spec]
        return AtlasRef(spec, db_uri_for(entry.uri), entry.storage_options())
    if looks_like_path(spec):
        return AtlasRef(spec, db_uri_for(spec), None)
    raise unknown(
        "atlas", spec, entries, ": not a configured name, path or URI (see `hox atlases`)"
    )


def is_atlas_spec(spec: str) -> bool:
    """Whether ``spec`` names an atlas rather than a table or pattern."""
    return looks_like_path(spec) or spec in load_config()


def connect(ref: AtlasRef) -> lancedb.DBConnection:
    return lancedb.connect(ref.db_uri, storage_options=ref.storage_options)


def list_table_names(db: lancedb.DBConnection) -> list[str]:
    names: list[str] = []
    token = None
    while True:
        listing = db.list_tables(page_token=token)
        names.extend(listing.tables)
        token = listing.page_token
        if not token:
            return sorted(names)


def pointer_feature_spaces(schema: pa.Schema) -> dict[str, str]:
    """``{field_name: feature_space}`` for the pointer fields of an obs table."""
    out = {}
    for field in schema:
        meta = field.metadata or {}
        fs = meta.get(POINTER_FEATURE_SPACE_METADATA_KEY)
        if fs is not None:
            out[field.name] = fs.decode()
    return out


@dataclasses.dataclass(frozen=True)
class Roles:
    """Which tables play which part in the atlas."""

    obs: tuple[str, ...]
    dataset: str | None
    registries: dict[str, str]  # feature_space -> table
    unmapped_registries: tuple[str, ...] = ()  # registries whose feature space is unknown

    def of(self, name: str) -> str:
        if name in self.obs:
            return "obs"
        if name == self.dataset:
            return "dataset"
        if name in self.registries.values() or name in self.unmapped_registries:
            return "registry"
        if name in INTERNAL_TABLES:
            return "internal"
        return "other"


class AtlasView:
    """An atlas opened for reading, pinned to a snapshot unless ``live``."""

    def __init__(self, ref: AtlasRef, *, version: int | None = None, live: bool = False):
        self.ref = ref
        self.requested_version = version
        self.live = live
        self.db = connect(ref)
        if VERSION_TABLE not in self.table_names:
            raise HoxError(
                f"No homeobox atlas at {ref.db_uri}: it has no {VERSION_TABLE} table."
                if self.table_names
                else f"No homeobox atlas at {ref.db_uri}: no tables found."
            )

    # -- tables -------------------------------------------------------------

    @functools.cached_property
    def table_names(self) -> list[str]:
        return list_table_names(self.db)

    def require_table(self, name: str) -> None:
        if name not in self.table_names:
            raise unknown("table", name, self.table_names)

    # -- snapshots ----------------------------------------------------------

    @functools.cached_property
    def version_rows(self) -> list[dict]:
        """Snapshot rows, newest first (empty when the atlas has none)."""
        rows = self.db.open_table(VERSION_TABLE).to_arrow().to_pylist()
        return sorted(rows, key=lambda r: r["version"], reverse=True)

    @property
    def latest_row(self) -> dict | None:
        return self.version_rows[0] if self.version_rows else None

    @functools.cached_property
    def snapshot_row(self) -> dict | None:
        """The snapshot being read, or ``None`` for live reads."""
        if self.live:
            return None
        if self.latest_row is None:
            raise HoxError(
                f"Atlas {self.ref.label!r} has no snapshots. Create one with "
                "RaggedAtlas.snapshot(), or pass --live to read the current tables."
            )
        if self.requested_version is None:
            return self.latest_row
        return self.snapshot_at(self.requested_version)

    def snapshot_at(self, version: int) -> dict:
        """Look up a saved snapshot without changing this view's pin."""
        if self.latest_row is None:
            raise HoxError(f"Atlas {self.ref.label!r} has no snapshots.")
        for row in self.version_rows:
            if row["version"] == version:
                return row
        raise HoxError(
            f"Snapshot {version} not found; latest is "
            f"{self.latest_row['version']} (see `hox versions`)."
        )

    @property
    def is_latest_snapshot(self) -> bool:
        row = self.snapshot_row
        return row is not None and row is self.latest_row

    @functools.cached_property
    def pinned(self) -> dict[str, int]:
        """``{table: lance_version}`` recorded by the snapshot being read."""
        row = self.snapshot_row
        if row is None:
            return {}
        return snapshot_table_versions(row)

    def source(self, name: str) -> str:
        if name in self.pinned:
            return f"snapshot {self.snapshot_row['version']}"
        if self.snapshot_row is not None and name != VERSION_TABLE:
            return "live, not snapshotted"
        return "live"

    def open(self, name: str):
        """Open ``name`` at its pinned version (or live)."""
        self.require_table(name)
        table = self.db.open_table(name)
        if name in self.pinned:
            table.checkout(self.pinned[name])
        return table

    # -- roles --------------------------------------------------------------

    @functools.cached_property
    def roles(self) -> Roles:
        row = self.snapshot_row or self.latest_row
        if row is not None:
            return Roles(
                obs=tuple(json.loads(row["obs_table_versions"])),
                dataset=row["dataset_table_name"],
                registries=json.loads(row["registry_table_names"]),
            )
        return self._infer_roles()

    def _infer_roles(self) -> Roles:
        """Roles for an atlas with no snapshot, inferred from table contents.

        Obs tables carry pointer metadata, the dataset table and feature
        registries carry their base-schema columns, and a registry's feature
        space is found by following one of the space's layouts to a feature uid.
        """
        schemas = {
            n: self.db.open_table(n).schema for n in self.table_names if n not in INTERNAL_TABLES
        }
        obs, spaces = [], set()
        for name, schema in schemas.items():
            fields = pointer_feature_spaces(schema)
            if fields:
                obs.append(name)
                spaces.update(fields.values())
        dataset = next((n for n, s in schemas.items() if DATASET_FIELDS <= set(s.names)), None)
        candidates = [
            n for n, s in schemas.items() if REGISTRY_FIELDS <= set(s.names) and n not in obs
        ]
        registries = {}
        for fs in sorted(spaces):
            if f"{fs}_registry" in candidates:
                registries[fs] = f"{fs}_registry"
            elif dataset is not None:
                table = self._registry_holding_feature_of(fs, dataset, candidates)
                if table is not None:
                    registries[fs] = table
        unmapped = tuple(n for n in candidates if n not in registries.values())
        return Roles(tuple(obs), dataset, registries, unmapped)

    def _registry_holding_feature_of(
        self, feature_space: str, dataset: str, candidates: list[str]
    ) -> str | None:
        if LAYOUTS_TABLE not in self.table_names:
            return None
        rows = (
            self.db.open_table(dataset)
            .search()
            .where(f"feature_space = {_sql_str(feature_space)}")
            .select(["layout_uid"])
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        rows = (
            self.db.open_table(LAYOUTS_TABLE)
            .search()
            .where(f"layout_uid = {_sql_str(rows[0]['layout_uid'])}")
            .select(["feature_uid"])
            .limit(1)
            .to_list()
        )
        if not rows:
            return None
        uid = _sql_str(rows[0]["feature_uid"])
        for name in candidates:
            if self.db.open_table(name).count_rows(f"uid = {uid}"):
                return name
        return None

    # -- schema IR ----------------------------------------------------------

    @functools.cached_property
    def stored_schema(self) -> StoredSchema | None:
        """The schema IR of the snapshot read (the latest one for live reads)."""
        row = self.snapshot_row or self.latest_row
        text = row.get("schema_ir") if row else None
        return StoredSchema.from_json(text) if text else None

    # -- uncommitted changes ------------------------------------------------

    def uncommitted(self, names: list[str] | None = None) -> list[tuple[str, int]]:
        """``[(table, row_delta)]`` for pinned tables changed since the latest snapshot.

        Only reported when reading the latest snapshot: a table has changes when
        its live Lance version is newer than the recorded one.
        """
        if not self.is_latest_snapshot:
            return []
        changed = []
        for name in names if names is not None else list(self.pinned):
            if name not in self.pinned or name not in self.table_names:
                continue
            live = self.db.open_table(name)
            if live.version != self.pinned[name]:
                changed.append((name, live.count_rows() - self.open(name).count_rows()))
        return changed

    def describe_uncommitted(self, changed: list[tuple[str, int]]) -> str:
        parts = [f"{name} ({delta:+,} rows)" for name, delta in changed]
        return f"since snapshot {self.snapshot_row['version']}: " + ", ".join(parts)

    def report_uncommitted(self, names: list[str] | None = None) -> None:
        changed = self.uncommitted(names)
        if changed:
            notice(f"hox: uncommitted changes {self.describe_uncommitted(changed)}")


def _sql_str(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def snapshot_table_versions(row: dict) -> dict[str, int]:
    versions: dict[str, int] = dict(json.loads(row["obs_table_versions"]))
    versions[row["dataset_table_name"]] = row["dataset_table_version"]
    names = json.loads(row["registry_table_names"])
    registry_versions = json.loads(row["registry_table_versions"])
    for fs, table in names.items():
        if fs in registry_versions:
            versions[table] = registry_versions[fs]
    versions[LAYOUTS_TABLE] = row["feature_layouts_table_version"]
    return versions
