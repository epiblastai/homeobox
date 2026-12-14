"""Resolve human and mouse genes and proteins against the Ensembl reference tables.

The tables are built monthly from Ensembl and UniProt Swiss-Prot by
``build_apps/ensembl`` and published to the Hugging Face dataset
``epiblastai/polycomb-ensembl``. They are read in place over ``hf://``: nothing
is downloaded up front and nothing is written back.

Three tables, written together by one build (a "snapshot"):

- ``ensembl_gene_aliases``: one row per (organism, alias, Ensembl gene).
- ``uniprot_protein_aliases``: one row per (organism, alias, UniProt accession).
- ``uniprot_proteins``: one row per accession, with its sequence.

``alias`` is lowercased. Each build tags its version of every table with the
snapshot name (e.g. ``ensembl-116_uniprot-2026_04``), so a caller can pin all
three to one build with the ``snapshot`` option. Default: the latest build.

Configuration, from the environment:

- ``POLYCOMB_ENSEMBL_DB``: the LanceDB URI holding the tables. Default:
  ``hf://datasets/epiblastai/polycomb-ensembl``. A local directory (e.g. a
  ``huggingface-cli download`` of the dataset) works too.
- ``POLYCOMB_ENSEMBL_DB_STORAGE_OPTIONS``: optional JSON object-store options.
- ``HF_TOKEN``: optional; Hugging Face rate-limits anonymous reads harder.

Each input resolves with one query per 500 distinct inputs. Matching is exact
and case-insensitive. Among the matches, an Ensembl ID, symbol, accession or
recommended name outranks a synonym. Confidence: 1.0 for one best match by a
primary name, 0.9 for one best match by a synonym, 0.7 when several targets tie
for best (each is listed in ``alternatives``).
"""

from __future__ import annotations

import functools
import json
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any

import lancedb

from polycomb.types import GeneResolution, ProteinResolution, Resolution, ResolutionReport

URI_VAR = "POLYCOMB_ENSEMBL_DB"
STORAGE_OPTIONS_VAR = "POLYCOMB_ENSEMBL_DB_STORAGE_OPTIONS"
DEFAULT_URI = "hf://datasets/epiblastai/polycomb-ensembl"

# Kept in step with build_apps/ensembl/tables.py (tests/build_apps checks it).
GENE_ALIASES = "ensembl_gene_aliases"
PROTEIN_ALIASES = "uniprot_protein_aliases"
PROTEINS = "uniprot_proteins"
ORGANISMS = {"homo_sapiens": "human", "mus_musculus": "mouse"}
GENE_ALIAS_TIERS = {"ensembl_gene_id": 0, "symbol": 0, "synonym": 1}
PROTEIN_ALIAS_TIERS = {
    "accession": 0,
    "ensembl_gene_id": 0,
    "ensembl_transcript_id": 0,
    "ensembl_protein_id": 0,
    "protein_name": 0,
    "gene_name": 0,
    "short_name": 1,
    "alt_name": 1,
    "gene_synonym": 1,
    "orf_name": 1,
}

GENES_TOOL = "resolve_genes"
PROTEINS_TOOL = "resolve_proteins"
_CHUNK = 500

_ORGANISM_NAMES = {
    name: scientific for scientific, common in ORGANISMS.items() for name in (scientific, common)
}
# Version suffixes: ENSG00000141510.17, and UniProt isoforms such as P04637-2.
_ENSEMBL_ID = re.compile(r"^(ENS[A-Z]*[GTP]\d{11})(?:\.\d+)?$", re.IGNORECASE)
_ENSEMBL_GENE_ID = re.compile(r"^ENS[A-Z]*G\d{11}(?:\.\d+)?$", re.IGNORECASE)
_UNIPROT_ISOFORM = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})-\d+$",
    re.IGNORECASE,
)

_GENE_LANES = {
    "symbol": frozenset({"symbol", "synonym"}),
    "ensembl_id": frozenset({"ensembl_gene_id"}),
}
_PROTEIN_LANES = {
    "accession": frozenset(
        {"accession", *(t for t in PROTEIN_ALIAS_TIERS if t.startswith("ensembl_"))}
    ),
    "name": frozenset(
        t for t in PROTEIN_ALIAS_TIERS if t != "accession" and not t.startswith("ensembl_")
    ),
}


def scientific_name(organism: str | None) -> str | None:
    """``homo_sapiens`` or ``mus_musculus`` for any name of them, else None."""
    if not organism:
        return None
    return _ORGANISM_NAMES.get(organism.strip().lower().replace(" ", "_"))


def _key(value: str, *, isoforms: bool = False) -> str:
    """Lowercased lookup key, without an Ensembl version suffix and, with
    ``isoforms``, without a UniProt isoform suffix."""
    value = value.strip()
    for pattern in (_ENSEMBL_ID, _UNIPROT_ISOFORM) if isoforms else (_ENSEMBL_ID,):
        if match := pattern.match(value):
            value = match.group(1)
    return value.lower()


def _sql_string(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@functools.cache
def _connect(uri: str, storage_options: str | None) -> lancedb.DBConnection:
    options = json.loads(storage_options) if storage_options else None
    return lancedb.connect(uri, storage_options=options)


def _db() -> lancedb.DBConnection:
    # Keyed on the values, so changing the environment opens a new connection.
    uri = os.environ.get(URI_VAR) or DEFAULT_URI
    return _connect(uri, os.environ.get(STORAGE_OPTIONS_VAR) or None)


def _open(name: str, snapshot: str | None):
    table = _db().open_table(name)
    if snapshot is not None:
        table.checkout(snapshot)
    return table


def _table_snapshot(table) -> str | None:
    value = (table.schema.metadata or {}).get(b"snapshot")
    return value.decode() if value else None


def _query(table, column: str, keys: Iterable[str], organism: str) -> list[dict[str, Any]]:
    keys = sorted(set(keys))
    rows: list[dict[str, Any]] = []
    for i in range(0, len(keys), _CHUNK):
        in_list = ", ".join(_sql_string(k) for k in keys[i : i + _CHUNK])
        rows += (
            table.search()
            .where(
                f"{column} IN ({in_list}) AND organism = {_sql_string(organism)}", prefilter=True
            )
            .limit(None)
            .to_arrow()
            .to_pylist()
        )
    return rows


def _pick(
    rows: list[dict[str, Any]], id_column: str, tiers: dict[str, int], rank: Callable
) -> tuple[dict[str, Any], float, list[str]]:
    """The best row, its confidence and the other targets, best first.

    ``rank`` orders the targets within a tier (lower is better).
    """
    best_rows: dict[str, dict[str, Any]] = {}
    for row in rows:  # one row per target: its best alias match
        current = best_rows.get(row[id_column])
        if current is None or tiers[row["alias_type"]] < tiers[current["alias_type"]]:
            best_rows[row[id_column]] = row
    ranked = sorted(
        best_rows.values(),
        key=lambda r: (tiers[r["alias_type"]], *rank(r), r[id_column]),
    )
    best = ranked[0]
    best_tier = tiers[best["alias_type"]]
    tied = sum(1 for r in ranked if tiers[r["alias_type"]] == best_tier)
    if tied > 1:
        confidence = 0.7
    else:
        confidence = 1.0 if best_tier == 0 else 0.9
    return best, confidence, [r[id_column] for r in ranked[1:]]


def _report(tool: str, results: list[Resolution]) -> ResolutionReport:
    resolved = sum(1 for r in results if r.resolved_value is not None)
    return ResolutionReport(
        tool=tool,
        total=len(results),
        resolved=resolved,
        unresolved=len(results) - resolved,
        ambiguous=sum(1 for r in results if r.alternatives),
        results=results,
    )


def _allowed(input_type: str, lanes: dict[str, frozenset[str]], auto: str | None) -> frozenset[str]:
    """The alias types an input may match: its ``input_type``'s lane or, for
    ``"auto"``, the lane named by ``auto`` (None: every alias type)."""
    if input_type != "auto":
        return lanes[input_type]
    return lanes[auto] if auto else frozenset().union(*lanes.values())


def _require_species(organism: str) -> str:
    species = scientific_name(organism)
    if species is None:
        raise ValueError(
            f"The Ensembl reference tables cover {sorted(ORGANISMS.values())}, not {organism!r}"
        )
    return species


# ---------------------------------------------------------------------------
# Genes
# ---------------------------------------------------------------------------


def _gene_rank(row: dict[str, Any]) -> tuple:
    return (row["biotype"] != "protein_coding",)


def resolve_genes(
    values: list[str],
    *,
    organism: str = "human",
    input_type: str = "auto",
    snapshot: str | None = None,
) -> ResolutionReport:
    """Resolve human or mouse gene symbols and Ensembl IDs to Ensembl gene IDs."""
    species = _require_species(organism)
    if not values:
        return _report(GENES_TOOL, [])
    keys = [_key(v) for v in values]
    table = _open(GENE_ALIASES, snapshot)
    by_alias: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _query(table, "alias", (k for k in keys if k), species):
        by_alias[row["alias"]].append(row)

    results: list[Resolution] = []
    for value, key in zip(values, keys, strict=True):
        auto = "ensembl_id" if _ENSEMBL_GENE_ID.match(value.strip()) else "symbol"
        allowed = _allowed(input_type, _GENE_LANES, auto)
        rows = [r for r in by_alias.get(key, []) if r["alias_type"] in allowed]
        # Copies of a gene on alternate haplotypes and patches are not rivals
        # to its primary-assembly copy. A gene found only there still resolves.
        rows = [r for r in rows if r["primary_assembly"]] or rows
        if not rows:
            results.append(
                GeneResolution(
                    input_value=value,
                    resolved_value=None,
                    confidence=0.0,
                    source="none",
                    organism=organism,
                )
            )
            continue
        best, confidence, alternatives = _pick(
            rows, "ensembl_gene_id", GENE_ALIAS_TIERS, _gene_rank
        )
        results.append(
            GeneResolution(
                input_value=value,
                resolved_value=best["ensembl_gene_id"],
                confidence=confidence,
                source=f"ensembl:{best['alias_type']}",
                alternatives=alternatives,
                ensembl_gene_id=best["ensembl_gene_id"],
                symbol=best["symbol"],
                organism=organism,
                ncbi_gene_id=best["ncbi_gene_id"],
            )
        )
    return _report(GENES_TOOL, results)


# ---------------------------------------------------------------------------
# Proteins
# ---------------------------------------------------------------------------


def _protein_rank(row: dict[str, Any]) -> tuple:
    return (-(row["annotation_score"] or 0),)


def resolve_proteins(
    values: list[str],
    *,
    organism: str = "human",
    input_type: str = "auto",
    snapshot: str | None = None,
) -> ResolutionReport:
    """Resolve human or mouse protein names, gene names, UniProt accessions and
    Ensembl IDs to Swiss-Prot accessions."""
    species = _require_species(organism)
    if not values:
        return _report(PROTEINS_TOOL, [])
    keys = [_key(v, isoforms=True) for v in values]
    aliases = _open(PROTEIN_ALIASES, snapshot)
    # Read sequences from the same build as the aliases, even while a newer
    # build is being written.
    proteins = _open(PROTEINS, snapshot or _table_snapshot(aliases))
    by_alias: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _query(aliases, "alias", (k for k in keys if k), species):
        by_alias[row["alias"]].append(row)

    allowed = _allowed(input_type, _PROTEIN_LANES, None)
    picks: list[tuple[dict[str, Any], float, list[str]] | None] = []
    for key in keys:
        rows = [r for r in by_alias.get(key, []) if r["alias_type"] in allowed]
        picks.append(
            _pick(rows, "uniprot_id", PROTEIN_ALIAS_TIERS, _protein_rank) if rows else None
        )

    chosen = {p[0]["uniprot_id"] for p in picks if p is not None}
    sequences = {row["uniprot_id"]: row for row in _query(proteins, "uniprot_id", chosen, species)}
    results: list[Resolution] = []
    for value, pick in zip(values, picks, strict=True):
        if pick is None:
            results.append(
                ProteinResolution(
                    input_value=value,
                    resolved_value=None,
                    confidence=0.0,
                    source="none",
                    organism=organism,
                )
            )
            continue
        best, confidence, alternatives = pick
        protein = sequences.get(best["uniprot_id"], {})
        results.append(
            ProteinResolution(
                input_value=value,
                resolved_value=best["uniprot_id"],
                confidence=confidence,
                source=f"uniprot:{best['alias_type']}",
                alternatives=alternatives,
                uniprot_id=best["uniprot_id"],
                gene_name=best["gene_name"],
                protein_name=best["protein_name"],
                organism=organism,
                sequence=protein.get("sequence"),
                sequence_length=protein.get("sequence_length"),
            )
        )
    return _report(PROTEINS_TOOL, results)
