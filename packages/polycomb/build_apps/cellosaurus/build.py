"""Build the Cellosaurus cell line reference tables and write them to LanceDB.

Run locally from ``packages/polycomb``, into a LanceDB directory (or ``s3://``
with storage options):

    python -m build_apps.cellosaurus.build --db ./reference_db

or build and publish to the Hugging Face dataset repo (needs ``HF_TOKEN``):

    python -m build_apps.cellosaurus.build --hf-repo epiblastai/polycomb-cellosaurus

The Modal app in ``app.py`` publishes the same build on a schedule. The tables
are small (about 170,000 cell lines), so every snapshot is kept.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import lancedb
import pyarrow as pa
from lancedb.index import BTree

from . import cellosaurus
from .tables import CELL_LINES, SYNONYMS, snapshot_name

# Written in this order, each tagged before the next is written: a reader that
# finds a snapshot on the synonyms table can always check out the same snapshot
# of the cell lines table.
_WRITE_ORDER = (CELL_LINES, SYNONYMS)
_INDEXES = {CELL_LINES: ["cellosaurus_id"], SYNONYMS: ["synonym", "normalized"]}


def metadata(release: str, release_date: str | None) -> dict[str, str]:
    meta = {
        "snapshot": snapshot_name(release),
        "cellosaurus_release": release,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if release_date:
        meta["cellosaurus_release_date"] = release_date
    return meta


def build(path: Path) -> tuple[str, dict[str, pa.Table], dict[str, str]]:
    """The release, tables and metadata from a downloaded ``cellosaurus.txt``."""
    with path.open(encoding="utf-8") as f:
        release, release_date = cellosaurus.header_info(f.read(4096))
    cell_lines, synonyms = cellosaurus.tables(path)
    tables = {CELL_LINES: cell_lines, SYNONYMS: synonyms}
    return release, tables, metadata(release, release_date)


def write(
    db: lancedb.DBConnection,
    release: str,
    tables: dict[str, pa.Table],
    meta: dict[str, str],
    log=print,
) -> None:
    """Write a new version of both tables and tag it with the snapshot name."""
    name = snapshot_name(release)
    for table_name in _WRITE_ORDER:
        data = tables[table_name].replace_schema_metadata(meta)
        table = db.create_table(table_name, data=data, mode="overwrite")
        for column in _INDEXES[table_name]:
            table.create_index(column, config=BTree(), replace=True)
        if name in table.tags.list():
            table.tags.update(name, table.version)
        else:
            table.tags.create(name, table.version)
        log(f"wrote {table_name}: {data.num_rows:,} rows, version {table.version}")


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


def _download_and_build(directory: Path, log) -> tuple[str, dict[str, pa.Table], dict[str, str]]:
    log(f"downloading {cellosaurus.URL}")
    release, tables, meta = build(cellosaurus.fetch(directory))
    log(f"parsed release {release}")
    return release, tables, meta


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
    if not force and current_snapshot(db) == snapshot_name(cellosaurus.release()):
        return f"{current_snapshot(db)}: already built"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        release, tables, meta = _download_and_build(Path(work_dir or tmp), log)
    write(db, release, tables, meta, log)
    return f"{snapshot_name(release)}: built in {round(time.time() - started)}s"


HF_REPO = "epiblastai/polycomb-cellosaurus"


def dataset_card(release: str, repo_id: str) -> str:
    """The Hub README for a published snapshot."""
    name = snapshot_name(release)
    return f"""---
license: cc-by-4.0
pretty_name: polycomb Cellosaurus cell line reference tables
tags:
- lancedb
- biology
- cell-lines
---

# polycomb Cellosaurus cell line reference tables

Cell line lookup tables for resolving cell line names to Cellosaurus
accessions, built by polycomb's `build_apps/cellosaurus` Modal app from
Cellosaurus's `cellosaurus.txt`.

Current snapshot: `{name}` (Cellosaurus release {release}).

| Table | One row per |
|---|---|
| `{CELL_LINES}` | Cell line: name, species, disease, sex, age, category, parents, cell type (CL), site (UBERON), problems, cross-references |
| `{SYNONYMS}` | (name, cell line): each cell line's name, synonyms, accession and secondary accessions |

`synonym` is lowercased for case-insensitive exact matching; `normalized` is
`synonym` with only its letters and digits (`HEK-293T` -> `hek293t`); `kind`
says which of the cell line's names a row holds (`name`, `accession`,
`synonym` or `secondary_accession`).

## Reading

The tables are LanceDB tables and can be queried in place:

```python
import lancedb

db = lancedb.connect("hf://datasets/{repo_id}")
synonyms = db.open_table("{SYNONYMS}")
synonyms.search().where("synonym = 'hela'").to_pandas()
```

Set `HF_TOKEN` to avoid anonymous rate limits. Every build is a new version of
each table, tagged with its snapshot name; pin one with
`table.checkout("{name}")`. The Hub commit of each build carries the same tag.

## Source and license

[Cellosaurus](https://www.cellosaurus.org/), SIB Swiss Institute of
Bioinformatics, from <{cellosaurus.URL}>, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These tables
reshape its entries into the columns above and leave out the rest (references,
STR profiles, most comments).
"""


def publish(
    repo_id: str = HF_REPO, *, force: bool = False, work_dir: Path | None = None, log=print
) -> str:
    """Build a snapshot and publish it to a Hugging Face dataset repo, unless the
    repo already holds the latest one."""
    from .. import hf

    if not force:
        latest = snapshot_name(cellosaurus.release())
        remote = hf.remote_db(repo_id)
        if remote is not None and current_snapshot(remote) == latest:
            return f"{latest}: already published to {repo_id}"
    started = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(work_dir or tmp)
        release, tables, meta = _download_and_build(root / "sources", log)
        name = snapshot_name(release)
        repo_dir = root / "repo"
        write(hf.download(repo_id, repo_dir), release, tables, meta, log)
        url = hf.publish(repo_dir, repo_id, name, card=dataset_card(release, repo_id))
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
