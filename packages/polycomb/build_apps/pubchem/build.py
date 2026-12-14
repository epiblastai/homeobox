"""Build the PubChem compound reference tables and write them to LanceDB.

Run locally from ``packages/polycomb``, into a LanceDB directory (or ``s3://``
with storage options):

    python -m build_apps.pubchem.build --db ./reference_db

or build and publish to the Hugging Face dataset repo (needs ``HF_TOKEN``):

    python -m build_apps.pubchem.build --hf-repo epiblastai/polycomb-pubchem

The Modal app in ``app.py`` publishes the same build on a schedule.

The tables are large (about 120 million compounds and 200 million synonyms), so
rows stream from the downloaded files into LanceDB without being held in memory,
and a database keeps only the newest ``KEEP_SNAPSHOTS`` snapshots.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path

import lancedb
import polars as pl
import pyarrow as pa
from lancedb.index import BTree

from . import pubchem
from .tables import COMPOUND_SCHEMA, COMPOUNDS, SYNONYM_SCHEMA, SYNONYMS, snapshot_name

# A snapshot stays readable (and pinnable) for this many builds.
KEEP_SNAPSHOTS = 2

# Written in this order, each tagged before the next is written: a reader that
# finds a snapshot on the synonyms table can always check out the same snapshot
# of the compounds table.
_WRITE_ORDER = (COMPOUNDS, SYNONYMS)
_INDEXES = {COMPOUNDS: ["pubchem_cid", "inchi_key"], SYNONYMS: ["synonym"]}


def metadata(release: str) -> dict[str, str]:
    return {
        "snapshot": snapshot_name(release),
        "pubchem_release": release,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def download(directory: Path, log=print) -> dict[str, Path]:
    """Download every source file, verified, into ``directory``."""
    paths = {}
    for source in pubchem.SOURCES:
        log(f"downloading {source.filename}")
        paths[source.filename] = pubchem.fetch(source, directory)
    return paths


def table_rows(
    paths: dict[str, Path], chunk_bytes: int = pubchem.CHUNK_BYTES
) -> dict[str, Callable[[], Iterator[pl.DataFrame]]]:
    """For each table, a function streaming its rows from the downloaded files."""

    def stream(source: pubchem.Source) -> Iterator[pl.DataFrame]:
        return pubchem.read(source, paths[source.filename], chunk_bytes)

    return {
        COMPOUNDS: lambda: pubchem.compounds(
            stream(pubchem.TITLES),
            smiles=stream(pubchem.SMILES),
            inchi_key=stream(pubchem.INCHI_KEYS),
            iupac_name=stream(pubchem.IUPAC_NAMES),
        ),
        SYNONYMS: lambda: pubchem.synonyms(stream(pubchem.TITLES), stream(pubchem.SYNONYMS)),
    }


_SCHEMAS = {COMPOUNDS: COMPOUND_SCHEMA, SYNONYMS: SYNONYM_SCHEMA}


def _batches(
    frames: Iterator[pl.DataFrame], schema: pa.Schema, counter: list[int], log
) -> Iterator[pa.RecordBatch]:
    for frame in frames:
        counter[0] += frame.height
        yield from frame.select(schema.names).to_arrow().cast(schema).to_batches()
        log(f"  {counter[0]:,} rows")


def write(
    db: lancedb.DBConnection,
    release: str,
    rows: dict[str, Callable[[], Iterator[pl.DataFrame]]],
    *,
    keep: int = KEEP_SNAPSHOTS,
    log=print,
) -> None:
    """Write a new version of both tables, tag it, and drop snapshots beyond ``keep``."""
    name = snapshot_name(release)
    meta = metadata(release)
    for table_name in _WRITE_ORDER:
        schema = _SCHEMAS[table_name].with_metadata(meta)
        counter = [0]
        log(f"writing {table_name}")
        reader = pa.RecordBatchReader.from_batches(
            schema, _batches(rows[table_name](), schema, counter, log)
        )
        table = db.create_table(table_name, data=reader, mode="overwrite")
        for column in _INDEXES[table_name]:
            started = time.time()
            table.create_index(column, config=BTree(), replace=True)
            log(f"  indexed {column} in {round(time.time() - started)}s")
        if name in table.tags.list():
            table.tags.update(name, table.version)
        else:
            table.tags.create(name, table.version)
        log(f"wrote {table_name}: {counter[0]:,} rows, version {table.version}")
    prune(db, keep)


def prune(db: lancedb.DBConnection, keep: int = KEEP_SNAPSHOTS) -> None:
    """Untag all but the newest ``keep`` snapshots and delete what only they used."""
    for table_name in _WRITE_ORDER:
        table = db.open_table(table_name)
        tags = sorted(table.tags.list().items(), key=lambda item: item[1]["version"])
        for tag, _ in tags[:-keep]:
            table.tags.delete(tag)
        # Every untagged version but the latest goes; the kept snapshots' tags
        # protect theirs.
        table.to_lance().cleanup_old_versions(
            older_than=timedelta(0), delete_unverified=True, error_if_tagged_old_versions=False
        )


def current_snapshot(db: lancedb.DBConnection) -> str | None:
    """The snapshot of the synonyms table, the last one a build writes."""
    if SYNONYMS not in db.list_tables().tables:
        return None
    value = (db.open_table(SYNONYMS).schema.metadata or {}).get(b"snapshot")
    return value.decode() if value else None


def connect(uri: str, storage_options: dict[str, str] | None = None) -> lancedb.DBConnection:
    if not uri.startswith(("s3://", "gs://", "az://")):
        Path(uri).mkdir(parents=True, exist_ok=True)
    return lancedb.connect(uri, storage_options=storage_options or None)


def update(
    uri: str,
    storage_options: dict[str, str] | None = None,
    *,
    force: bool = False,
    work_dir: Path | None = None,
    log=print,
) -> str:
    """Build and write a snapshot unless the database already holds the latest one."""
    db = connect(uri, storage_options)
    release = pubchem.release()
    if not force and current_snapshot(db) == snapshot_name(release):
        return f"{snapshot_name(release)}: already built"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        paths = download(Path(work_dir or tmp), log)
        write(db, release, table_rows(paths), log=log)
    return f"{snapshot_name(release)}: built in {round(time.time() - started)}s"


HF_REPO = "epiblastai/polycomb-pubchem"


def dataset_card(release: str, repo_id: str) -> str:
    """The Hub README for a published snapshot."""
    name = snapshot_name(release)
    return f"""---
license: other
license_name: pubchem-data-policy
license_link: https://www.ncbi.nlm.nih.gov/home/about/policies/
pretty_name: polycomb PubChem compound reference tables
tags:
- lancedb
- chemistry
- biology
---

# polycomb PubChem compound reference tables

Compound lookup tables for resolving compound names, SMILES and InChIKeys to
PubChem CIDs, built monthly by polycomb's `build_apps/pubchem` Modal app from
PubChem's bulk `Compound/Extras` files.

Current snapshot: `{name}` (PubChem files of {release}).

| Table | One row per |
|---|---|
| `{COMPOUNDS}` | CID with a title: title, isomeric SMILES, InChIKey, IUPAC name |
| `{SYNONYMS}` | (synonym, CID): each compound's title and filtered synonyms |

`synonym` is lowercased for case-insensitive exact matching; `is_title` marks
the compound's title.

## Reading

The tables are LanceDB tables and can be queried in place:

```python
import lancedb

db = lancedb.connect("hf://datasets/{repo_id}")
synonyms = db.open_table("{SYNONYMS}")
synonyms.search().where("synonym = 'aspirin'").to_pandas()
```

Set `HF_TOKEN` to avoid anonymous rate limits. Every build is a new version of
each table, tagged with its snapshot name; pin one with
`table.checkout("{name}")`. The newest {KEEP_SNAPSHOTS} snapshots stay readable.
The Hub commit of each build carries the same tag.

## Source

[PubChem](https://pubchem.ncbi.nlm.nih.gov), National Center for Biotechnology
Information: `CID-Title`, `CID-Synonym-filtered`, `CID-SMILES`, `CID-InChI-Key`
and `CID-IUPAC` from <{pubchem.BASE_URL}>. PubChem data are free to use; see
[NCBI's policies](https://www.ncbi.nlm.nih.gov/home/about/policies/).
"""


def publish(
    repo_id: str = HF_REPO, *, force: bool = False, work_dir: Path | None = None, log=print
) -> str:
    """Build a snapshot and publish it to a Hugging Face dataset repo, unless the
    repo already holds the latest one."""
    from .. import hf

    release = pubchem.release()
    name = snapshot_name(release)
    if not force:
        remote = hf.remote_db(repo_id)
        if remote is not None and current_snapshot(remote) == name:
            return f"{name}: already published to {repo_id}"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(work_dir or tmp)
        paths = download(root / "sources", log)
        repo_dir = root / "repo"
        write(hf.download(repo_id, repo_dir), release, table_rows(paths), log=log)
        url = hf.publish(repo_dir, repo_id, name, card=dataset_card(release, repo_id), prune=True)
    return f"{name}: built and published in {round(time.time() - started)}s ({url})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--db", help="LanceDB URI to write to")
    target.add_argument("--hf-repo", help="Hugging Face dataset repo to publish to")
    parser.add_argument(
        "--storage-options-json", help="Object store options for a remote --db, as JSON"
    )
    parser.add_argument("--work-dir", type=Path, help="Keep downloads here (default: temporary)")
    parser.add_argument("--force", action="store_true", help="Rebuild an up-to-date snapshot")
    args = parser.parse_args()
    if args.hf_repo:
        print(publish(args.hf_repo, force=args.force, work_dir=args.work_dir))
        return
    storage_options = json.loads(args.storage_options_json) if args.storage_options_json else None
    print(update(args.db, storage_options, force=args.force, work_dir=args.work_dir))


if __name__ == "__main__":
    main()
