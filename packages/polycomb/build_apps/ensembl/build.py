"""Build the gene and protein reference tables and write them to LanceDB.

Run locally from ``packages/polycomb``, into a LanceDB directory (or ``s3://``
with storage options):

    python -m build_apps.ensembl.build --db ./reference_db

or build and publish to the Hugging Face dataset repo (needs ``HF_TOKEN``):

    python -m build_apps.ensembl.build --hf-repo epiblastai/polycomb-ensembl

The Modal app in ``app.py`` publishes the same build on a schedule.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import lancedb
import polars as pl
import pyarrow as pa
from lancedb.index import BTree

from . import ensembl, uniprot
from .tables import (
    GENE_ALIAS_SCHEMA,
    GENE_ALIASES,
    ORGANISMS,
    PROTEIN_ALIAS_SCHEMA,
    PROTEIN_ALIAS_TIERS,
    PROTEIN_ALIASES,
    PROTEIN_SCHEMA,
    PROTEINS,
    snapshot_name,
)


@dataclass
class Snapshot:
    ensembl_release: int
    uniprot_release: str
    core_databases: dict[str, str]
    tables: dict[str, pa.Table] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return snapshot_name(self.ensembl_release, self.uniprot_release)

    def metadata(self) -> dict[str, str]:
        return {
            "snapshot": self.name,
            "ensembl_release": str(self.ensembl_release),
            "uniprot_release": self.uniprot_release,
            "ensembl_core_databases": json.dumps(self.core_databases),
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }


def protein_aliases(
    names: pl.DataFrame, links: pl.DataFrame, proteins: pl.DataFrame, organism: str
) -> pl.DataFrame:
    """Rows of ``uniprot_protein_aliases``: UniProt's names plus Ensembl's IDs
    for the accessions UniProt returned."""
    known = proteins["uniprot_id"].implode()
    tier = pl.col("alias_type").replace_strict(PROTEIN_ALIAS_TIERS, return_dtype=pl.Int8)
    aliases = (
        pl.concat([names, links.filter(pl.col("uniprot_id").is_in(known))])
        .with_columns(alias=pl.col("alias_original").str.strip_chars().str.to_lowercase())
        .filter(pl.col("alias") != "")
        .sort(tier, "alias_original")
        .unique(["uniprot_id", "alias"], keep="first")
    )
    return (
        aliases.join(
            proteins.select("uniprot_id", "protein_name", "gene_name", "annotation_score"),
            on="uniprot_id",
        )
        .with_columns(organism=pl.lit(organism))
        .select(PROTEIN_ALIAS_SCHEMA.names)
        .sort("alias", "uniprot_id")
    )


def _arrow(frame: pl.DataFrame, schema: pa.Schema) -> pa.Table:
    return frame.select(schema.names).to_arrow().cast(schema)


def organism_tables(
    dump: ensembl.CoreDump, entries: list[dict], organism: str
) -> dict[str, pl.DataFrame]:
    """One organism's rows of every table, from its Ensembl dump and UniProt entries."""
    proteins, names = uniprot.tables(entries, organism)
    links = ensembl.uniprot_links(dump)
    return {
        GENE_ALIASES: ensembl.gene_aliases(dump, organism),
        PROTEIN_ALIASES: protein_aliases(names, links, proteins, organism),
        PROTEINS: proteins,
    }


def snapshot_from(
    ensembl_release: int,
    uniprot_release: str,
    core_databases: dict[str, str],
    per_organism: list[dict[str, pl.DataFrame]],
) -> Snapshot:
    snapshot = Snapshot(ensembl_release, uniprot_release, core_databases)
    schemas = {
        GENE_ALIASES: GENE_ALIAS_SCHEMA,
        PROTEIN_ALIASES: PROTEIN_ALIAS_SCHEMA,
        PROTEINS: PROTEIN_SCHEMA,
    }
    snapshot.tables = {
        name: _arrow(pl.concat([tables[name] for tables in per_organism]), schema)
        for name, schema in schemas.items()
    }
    return snapshot


def build(
    work_dir: Path,
    organisms: list[str] | None = None,
    ensembl_release: int | None = None,
    log=print,
) -> Snapshot:
    """Download the sources into ``work_dir`` and build every table in memory."""
    organisms = organisms or list(ORGANISMS)
    release = ensembl_release or ensembl.latest_release()
    per_organism: list[dict[str, pl.DataFrame]] = []
    uniprot_releases: set[str] = set()
    core_databases: dict[str, str] = {}
    for name in organisms:
        database = ensembl.core_database(name, release)
        core_databases[name] = database
        log(f"{name}: downloading {database} and UniProt entries")
        path = ensembl.download_core(database, release, work_dir / database)
        uniprot_release, entries = uniprot.fetch(ORGANISMS[name])
        uniprot_releases.add(uniprot_release)
        tables = organism_tables(ensembl.CoreDump(path), entries, name)
        per_organism.append(tables)
        log(f"{name}: " + ", ".join(f"{t.height} {n} rows" for n, t in tables.items()))
    if len(uniprot_releases) != 1:
        # A UniProt release landed between two organisms' downloads.
        raise RuntimeError(f"UniProt release changed during the build: {uniprot_releases}")
    return snapshot_from(release, uniprot_releases.pop(), core_databases, per_organism)


# Written in this order, each tagged before the next is written: a reader that
# finds a snapshot on an alias table can always check out the same snapshot of
# the proteins table.
_WRITE_ORDER = (PROTEINS, PROTEIN_ALIASES, GENE_ALIASES)
_INDEXES = {
    GENE_ALIASES: ["alias"],
    PROTEIN_ALIASES: ["alias"],
    PROTEINS: ["uniprot_id"],
}


def current_snapshot(db: lancedb.DBConnection) -> str | None:
    """The snapshot of the gene aliases table, the last one a build writes."""
    if GENE_ALIASES not in db.list_tables().tables:
        return None
    metadata = db.open_table(GENE_ALIASES).schema.metadata or {}
    value = metadata.get(b"snapshot")
    return value.decode() if value else None


def write(db: lancedb.DBConnection, snapshot: Snapshot, log=print) -> None:
    """Write a new version of every table and tag it with the snapshot name."""
    metadata = snapshot.metadata()
    for name in _WRITE_ORDER:
        data = snapshot.tables[name]
        data = data.replace_schema_metadata(metadata)
        table = db.create_table(name, data=data, mode="overwrite")
        for column in _INDEXES[name]:
            table.create_index(column, config=BTree(), replace=True)
        if snapshot.name in table.tags.list():
            table.tags.update(snapshot.name, table.version)
        else:
            table.tags.create(snapshot.name, table.version)
        log(f"wrote {name}: {data.num_rows} rows, version {table.version}")


def connect(uri: str, storage_options: dict[str, str] | None = None) -> lancedb.DBConnection:
    if not uri.startswith(("s3://", "gs://", "az://")):
        Path(uri).mkdir(parents=True, exist_ok=True)
    return lancedb.connect(uri, storage_options=storage_options or None)


def update(
    uri: str,
    storage_options: dict[str, str] | None = None,
    *,
    organisms: list[str] | None = None,
    ensembl_release: int | None = None,
    force: bool = False,
    work_dir: Path | None = None,
    log=print,
) -> str:
    """Build and write a snapshot unless the database already holds the latest one."""
    db = connect(uri, storage_options)
    if not force:
        release = ensembl_release or ensembl.latest_release()
        latest = snapshot_name(release, uniprot.current_release())
        if current_snapshot(db) == latest:
            return f"{latest}: already built"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = build(Path(work_dir or tmp), organisms, ensembl_release, log)
    write(db, snapshot, log)
    return f"{snapshot.name}: built in {round(time.time() - started)}s"


HF_REPO = "epiblastai/polycomb-ensembl"


def dataset_card(snapshot: Snapshot, repo_id: str) -> str:
    """The Hub README for a published snapshot."""
    organisms = ", ".join(sorted(snapshot.core_databases))
    return f"""---
license: cc-by-4.0
pretty_name: polycomb Ensembl and UniProt reference tables
tags:
- lancedb
- biology
- genomics
---

# polycomb Ensembl and UniProt reference tables

Gene and protein lookup tables for resolving gene symbols, Ensembl IDs, UniProt
accessions and protein names, built twice a month by polycomb's
`build_apps/ensembl` Modal app. Organisms: {organisms}.

Current snapshot: `{snapshot.name}` (Ensembl release {snapshot.ensembl_release},
UniProt release {snapshot.uniprot_release}).

| Table | One row per |
|---|---|
| `{GENE_ALIASES}` | (organism, alias, Ensembl gene): stable IDs, symbols, synonyms |
| `{PROTEIN_ALIASES}` | (organism, alias, UniProt accession): accessions, names, gene names, Ensembl IDs |
| `{PROTEINS}` | Swiss-Prot accession, with its sequence |

`alias` is lowercased for case-insensitive exact matching.

## Reading

The tables are LanceDB tables and can be queried in place:

```python
import lancedb

db = lancedb.connect("hf://datasets/{repo_id}")
genes = db.open_table("{GENE_ALIASES}")
genes.search().where("alias = 'tp53' AND organism = 'homo_sapiens'").to_pandas()
```

Set `HF_TOKEN` to avoid anonymous rate limits. Every build is a new version of
each table, tagged with its snapshot name; pin one with
`table.checkout("{snapshot.name}")`. The Hub commit of each build carries the
same tag.

## Sources and licenses

- [Ensembl](https://www.ensembl.org) core databases ({", ".join(sorted(snapshot.core_databases.values()))}).
  Ensembl data are available without restriction
  ([terms](https://www.ensembl.org/info/about/legal/disclaimer.html)).
- [UniProtKB/Swiss-Prot](https://www.uniprot.org), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
"""


def publish(
    repo_id: str = HF_REPO,
    *,
    organisms: list[str] | None = None,
    ensembl_release: int | None = None,
    force: bool = False,
    work_dir: Path | None = None,
    log=print,
) -> str:
    """Build a snapshot and publish it to a Hugging Face dataset repo, unless the
    repo already holds the latest one."""
    from .. import hf

    if not force:
        release = ensembl_release or ensembl.latest_release()
        latest = snapshot_name(release, uniprot.current_release())
        remote = hf.remote_db(repo_id)
        if remote is not None and current_snapshot(remote) == latest:
            return f"{latest}: already published to {repo_id}"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(work_dir or tmp)
        snapshot = build(root / "sources", organisms, ensembl_release, log)
        repo_dir = root / "repo"
        write(hf.download(repo_id, repo_dir), snapshot, log)
        url = hf.publish(repo_dir, repo_id, snapshot.name, card=dataset_card(snapshot, repo_id))
    return f"{snapshot.name}: built and published in {round(time.time() - started)}s ({url})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--db", help="LanceDB URI to write to")
    target.add_argument("--hf-repo", help="Hugging Face dataset repo to publish to")
    parser.add_argument(
        "--storage-options-json", help="Object store options for a remote --db, as JSON"
    )
    parser.add_argument(
        "--organism",
        action="append",
        choices=sorted(ORGANISMS),
        help="Organism to build (repeatable; default all)",
    )
    parser.add_argument("--ensembl-release", type=int, help="Default: the latest")
    parser.add_argument("--work-dir", type=Path, help="Keep downloads here (default: temporary)")
    parser.add_argument("--force", action="store_true", help="Rebuild an up-to-date snapshot")
    args = parser.parse_args()
    storage_options = json.loads(args.storage_options_json) if args.storage_options_json else None
    if args.hf_repo:
        print(
            publish(
                args.hf_repo,
                organisms=args.organism,
                ensembl_release=args.ensembl_release,
                force=args.force,
                work_dir=args.work_dir,
            )
        )
        return
    print(
        update(
            args.db,
            storage_options,
            organisms=args.organism,
            ensembl_release=args.ensembl_release,
            force=args.force,
            work_dir=args.work_dir,
        )
    )


if __name__ == "__main__":
    main()
