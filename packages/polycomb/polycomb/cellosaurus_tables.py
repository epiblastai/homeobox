"""Resolve cell lines against the Cellosaurus tables.

The tables are built monthly from Cellosaurus's ``cellosaurus.txt`` by
``build_apps/cellosaurus`` and published to the Hugging Face dataset
``epiblastai/polycomb-cellosaurus``, read in place over ``hf://`` (see
``build_apps/cellosaurus/tables.py`` for their columns). Every build tags each
table with its snapshot name (e.g. ``cellosaurus-57.0``), which the
``snapshot`` option pins. Default: the latest build.

Configuration: by default the tables are read from Hugging Face. To read
them from elsewhere, e.g. a local download of the dataset, see
``polycomb.references`` (``polycomb references set cellosaurus URI``, or the
``POLYCOMB_CELLOSAURUS_DB`` and ``POLYCOMB_CELLOSAURUS_DB_STORAGE_OPTIONS`` environment
variables). ``HF_TOKEN`` is optional; Hugging Face rate-limits anonymous reads
harder.

A value matches a cell line's name, accession, synonym or secondary accession
exactly (case-insensitively); failing that, it matches them with punctuation
and spaces ignored (``HEK-293T`` finds ``HEK293T``).

Confidence: 1.0 for one best match by name or accession, 0.9 by synonym or
secondary accession, 0.8 when only the punctuation-free spelling matches, and
0.7 when several cell lines tie for best (the lowest accession wins and the
others are listed in ``alternatives``). Every result from these tables,
resolved or not, records the Cellosaurus release it was checked against in
``cellosaurus_release``.
"""

from __future__ import annotations

import functools
import json
import re
from collections import defaultdict

import lancedb
from homeobox.util import sql_escape

from polycomb import references
from polycomb.references import REFERENCES
from polycomb.resolvers.pipeline import Disambiguation, LookupHit, ResolverContext
from polycomb.types import CellLineResolution

REFERENCE = "cellosaurus"
URI_VAR = REFERENCES[REFERENCE].uri_var
STORAGE_OPTIONS_VAR = REFERENCES[REFERENCE].storage_options_var
DEFAULT_URI = REFERENCES[REFERENCE].default_uri

# Kept in step with build_apps/cellosaurus/tables.py (tests/build_apps checks it).
CELL_LINES = "cellosaurus_cell_lines"
SYNONYMS = "cellosaurus_synonyms"
SYNONYM_KINDS = ("name", "accession", "synonym", "secondary_accession")

SOURCE = "cellosaurus_tables"
_CHUNK = 500
_MAX_ALTERNATIVES = 20
_NOT_ALPHANUMERIC = re.compile(r"[\W_]+")


def normalize(name: str) -> str:
    """Lowercase, without anything but letters and digits: ``HEK-293T`` -> ``hek293t``.

    The same as the build's ``normalize``, which fills the ``normalized`` column.
    """
    return _NOT_ALPHANUMERIC.sub("", name.lower())


@functools.cache
def _connect(uri: str, storage_options: str | None) -> lancedb.DBConnection:
    options = json.loads(storage_options) if storage_options else None
    return lancedb.connect(uri, storage_options=options)


def _open(name: str, snapshot: str | None):
    # Keyed on the current location, so changing it opens a new connection.
    where = references.location(REFERENCE)
    db = _connect(where.uri, where.storage_options)
    table = db.open_table(name)
    if snapshot is not None:
        table.checkout(snapshot)
    return table


def _build_info(table, key: str) -> str | None:
    """A value the build recorded in the table's schema metadata."""
    value = (table.schema.metadata or {}).get(key.encode())
    return value.decode() if value else None


def extras(snapshot: str | None) -> dict[str, object]:
    """Both tables, from the same build, and its release, for ``ctx.extras``."""
    synonyms = _open(SYNONYMS, snapshot)
    if snapshot is None:  # read cell lines from the same build as the synonyms
        snapshot = _build_info(synonyms, "snapshot")
    return {
        SYNONYMS: synonyms,
        CELL_LINES: _open(CELL_LINES, snapshot),
        "release": _build_info(synonyms, "cellosaurus_release"),
    }


def _rows(table, column: str, values: list[str], columns: list[str]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    for i in range(0, len(values), _CHUNK):
        in_list = ", ".join(f"'{sql_escape(v)}'" for v in values[i : i + _CHUNK])
        query = (
            table.search()
            .where(f"{column} IN ({in_list})", prefilter=True)
            .select(columns)
            .limit(None)
        )
        for row in query.to_arrow().to_pylist():
            rows[row[column]].append(row)
    return rows


_SYNONYM_COLUMNS = ["synonym", "synonym_original", "normalized", "cellosaurus_id", "kind"]
_CELL_LINE_COLUMNS = [
    "cellosaurus_id",
    "cell_line_name",
    "species",
    "disease",
    "sex",
    "category",
    "problematic",
]


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def key(value: str, ctx: ResolverContext) -> str:
    """Values match case-insensitively, trimmed."""
    return value.strip().lower()


class SynonymLookup:
    """The synonyms-table rows matching a key exactly or, failing that, normalized.

    Each candidate row gets ``exact``: whether it matched exactly.
    """

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        keys = [k for k in keys if k]
        if not keys:
            return {}
        table = ctx.extras[SYNONYMS]
        hits: dict[str, LookupHit | None] = {}
        exact = _rows(table, "synonym", keys, _SYNONYM_COLUMNS)
        for k in keys:
            if k in exact:
                rows = [{**row, "exact": True} for row in exact[k]]
                hits[k] = LookupHit(key=k, candidates=rows, source=SOURCE)
        normalized = {k: n for k in keys if k not in hits and (n := normalize(k))}
        found = _rows(table, "normalized", sorted(set(normalized.values())), _SYNONYM_COLUMNS)
        for k, n in normalized.items():
            if n in found:
                rows = [{**row, "exact": False} for row in found[n]]
                hits[k] = LookupHit(key=k, candidates=rows, source=SOURCE)
        return hits


def _tier(row: dict) -> tuple[bool, int]:
    return (not row["exact"], SYNONYM_KINDS.index(row["kind"]))


class CellLineDisambiguator:
    """Pick the best-matching cell line; ties go to the lowest accession."""

    def pick(self, hit: LookupHit, ctx: ResolverContext) -> Disambiguation:
        best_rows: dict[str, dict] = {}  # one row per cell line: its best match
        for row in hit.candidates:
            current = best_rows.get(row["cellosaurus_id"])
            if current is None or _tier(row) < _tier(current):
                best_rows[row["cellosaurus_id"]] = row
        ranked = sorted(best_rows.values(), key=lambda r: (_tier(r), r["cellosaurus_id"]))
        best = ranked[0]
        if sum(1 for r in ranked if _tier(r) == _tier(best)) > 1:
            confidence = 0.7
        elif not best["exact"]:
            confidence = 0.8
        else:
            confidence = 1.0 if best["kind"] in ("name", "accession") else 0.9
        label = best["kind"] if best["exact"] else f"normalized_{best['kind']}"
        return Disambiguation(
            chosen=best,
            confidence=confidence,
            source=f"{SOURCE}:{label}",
            alternatives=[r["cellosaurus_id"] for r in ranked[1 : 1 + _MAX_ALTERNATIVES]],
        )


class ResultBuilder:
    """A ``CellLineResolution`` from a table match, or an unresolved stub."""

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> CellLineResolution:
        release = ctx.extras.get("release")
        row = picked.chosen if picked is not None else None
        if row is None:
            return CellLineResolution(
                input_value=original,
                resolved_value=None,
                confidence=0.0,
                source="none",
                cellosaurus_release=release,
            )
        return CellLineResolution(
            input_value=original,
            resolved_value=None,  # the cell line's name, filled by CellLineEnricher
            confidence=picked.confidence,
            source=picked.source,
            alternatives=picked.alternatives,
            cellosaurus_id=row["cellosaurus_id"],
            cellosaurus_release=release,
        )


class CellLineEnricher:
    """Fill in each matched cell line's name and details from the cell lines table."""

    def enrich(
        self, results: dict[str, CellLineResolution], ctx: ResolverContext
    ) -> dict[str, CellLineResolution]:
        pending = [r for r in results.values() if r.cellosaurus_id is not None]
        ids = sorted({r.cellosaurus_id for r in pending})
        if not ids:
            return results
        found = _rows(ctx.extras[CELL_LINES], "cellosaurus_id", ids, _CELL_LINE_COLUMNS)
        for result in pending:
            if rows := found.get(result.cellosaurus_id):
                row = rows[0]
                result.resolved_value = row["cell_line_name"]
                result.cell_line_name = row["cell_line_name"]
                result.species = row["species"]
                result.disease = row["disease"]
                result.sex = row["sex"]
                result.category = row["category"]
                result.problematic = row["problematic"]
        return results
