"""Resolve human and mouse genes and proteins against the Ensembl reference tables.

The tables are built monthly from Ensembl and UniProt Swiss-Prot by
``build_apps/ensembl`` and published to the Hugging Face dataset
``epiblastai/polycomb-ensembl``, read in place over ``hf://`` (see
``build_apps/ensembl/tables.py`` for their columns). Every build tags each
table with its snapshot name (e.g. ``ensembl-116_uniprot-2026_04``), which the
``snapshot`` option pins. Default: the latest build.

Configuration: by default the tables are read from Hugging Face. To read
them from elsewhere, e.g. a local download of the dataset, see
``polycomb.references`` (``polycomb references set ensembl URI``, or the
``POLYCOMB_ENSEMBL_DB`` and ``POLYCOMB_ENSEMBL_DB_STORAGE_OPTIONS`` environment
variables). ``HF_TOKEN`` is optional; Hugging Face rate-limits anonymous reads
harder.

Matching is exact and case-insensitive. An Ensembl ID, symbol, accession or
recommended name outranks a synonym. Confidence: 1.0 for one best match by a
primary name, 0.9 for one best match by a synonym, 0.7 when several targets tie
for best (the others are listed in ``alternatives``). Every result, resolved or
not, records the release it was checked against: ``ensembl_release`` for genes,
``uniprot_release`` for proteins.
"""

from __future__ import annotations

import functools
import json
import re
from collections import defaultdict
from collections.abc import Callable

import lancedb
from homeobox.util import sql_escape

from polycomb import references
from polycomb.references import REFERENCES
from polycomb.resolvers.pipeline import (
    Disambiguation,
    LookupHit,
    ResolverContext,
    ResolverPipeline,
)
from polycomb.types import GeneResolution, ProteinResolution, ResolutionReport

REFERENCE = "ensembl"
URI_VAR = REFERENCES[REFERENCE].uri_var
STORAGE_OPTIONS_VAR = REFERENCES[REFERENCE].storage_options_var
DEFAULT_URI = REFERENCES[REFERENCE].default_uri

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

_CHUNK = 500
_ORGANISM_NAMES = {name: sci for sci, common in ORGANISMS.items() for name in (sci, common)}
# Version suffixes: ENSG00000141510.17, and UniProt isoforms such as P04637-2.
_ENSEMBL_ID = re.compile(r"^(ENS[A-Z]*[GTP]\d{11})(?:\.\d+)?$", re.IGNORECASE)
_ENSEMBL_GENE_ID = re.compile(r"^ENS[A-Z]*G\d{11}(?:\.\d+)?$", re.IGNORECASE)
_UNIPROT_ISOFORM = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})-\d+$",
    re.IGNORECASE,
)

# The alias types each ``input_type`` may match.
_GENE_LANES = {"symbol": {"symbol", "synonym"}, "ensembl_id": {"ensembl_gene_id"}}
_PROTEIN_LANES = {
    "accession": {"accession", *(t for t in PROTEIN_ALIAS_TIERS if t.startswith("ensembl_"))},
    "name": {t for t in PROTEIN_ALIAS_TIERS if t != "accession" and not t.startswith("ensembl_")},
    "auto": set(PROTEIN_ALIAS_TIERS),
}


def scientific_name(organism: str | None) -> str | None:
    """``homo_sapiens`` or ``mus_musculus`` for any name of them, else None."""
    if not organism:
        return None
    return _ORGANISM_NAMES.get(organism.strip().lower().replace(" ", "_"))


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


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def _gene_key(value: str, ctx: ResolverContext) -> str:
    value = value.strip()
    if match := _ENSEMBL_ID.match(value):
        value = match.group(1)
    return value.lower()


def _protein_key(value: str, ctx: ResolverContext) -> str:
    value = _gene_key(value, ctx)
    if match := _UNIPROT_ISOFORM.match(value):
        value = match.group(1)
    return value


class TableLookup:
    """Every row of ``ctx.extras[table]`` whose ``column`` equals a key, for the organism."""

    def __init__(self, table: str, column: str) -> None:
        self.table = table
        self.column = column

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        if not keys:
            return {}
        table = ctx.extras[self.table]
        organism = sql_escape(ctx.extras["scientific_name"])
        rows: dict[str, list[dict]] = defaultdict(list)
        for i in range(0, len(keys), _CHUNK):
            in_list = ", ".join(f"'{sql_escape(k)}'" for k in keys[i : i + _CHUNK])
            query = table.search().where(
                f"{self.column} IN ({in_list}) AND organism = '{organism}'", prefilter=True
            )
            for row in query.limit(None).to_arrow().to_pylist():
                rows[row[self.column]].append(row)
        return {
            k: LookupHit(key=k, candidates=rows[k], source="ensembl_tables") if k in rows else None
            for k in keys
        }


class TieredAliasDisambiguator:
    """Pick the target of the best alias type among the rows allowed for the input.

    ``rank`` orders targets within a tier (lower is better). Rows off the primary
    assembly (gene copies on haplotypes and patches) count only when nothing else
    matches.
    """

    def __init__(
        self,
        id_column: str,
        tiers: dict[str, int],
        source: str,
        alias_types: Callable[[str, str], set[str]],
        rank: Callable[[dict], tuple],
    ) -> None:
        self.id_column = id_column
        self.tiers = tiers
        self.source = source
        self.alias_types = alias_types
        self.rank = rank

    def pick(self, hit: LookupHit, ctx: ResolverContext) -> Disambiguation:
        allowed = self.alias_types(hit.original, ctx.extras["input_type"])
        rows = [r for r in hit.candidates if r["alias_type"] in allowed]
        rows = [r for r in rows if r.get("primary_assembly", True)] or rows
        if not rows:
            return Disambiguation(chosen=None, confidence=0.0, source="none")

        def tier(row: dict) -> int:
            return self.tiers[row["alias_type"]]

        best_rows: dict[str, dict] = {}  # one row per target: its best alias match
        for row in rows:
            current = best_rows.get(row[self.id_column])
            if current is None or tier(row) < tier(current):
                best_rows[row[self.id_column]] = row
        ranked = sorted(
            best_rows.values(), key=lambda r: (tier(r), *self.rank(r), r[self.id_column])
        )
        best = ranked[0]
        if sum(1 for r in ranked if tier(r) == tier(best)) > 1:
            confidence = 0.7
        else:
            confidence = 1.0 if tier(best) == 0 else 0.9
        return Disambiguation(
            chosen=best,
            confidence=confidence,
            source=f"{self.source}:{best['alias_type']}",
            alternatives=[r[self.id_column] for r in ranked[1:]],
        )


def _gene_alias_types(original: str, input_type: str) -> set[str]:
    if input_type == "auto":
        input_type = "ensembl_id" if _ENSEMBL_GENE_ID.match(original.strip()) else "symbol"
    return _GENE_LANES[input_type]


class GeneResultBuilder:
    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> GeneResolution:
        row = picked.chosen if picked is not None else None
        if row is None:
            return GeneResolution(
                input_value=original,
                resolved_value=None,
                confidence=0.0,
                source="none",
                organism=ctx.organism,
                ensembl_release=ctx.extras.get("release"),
            )
        return GeneResolution(
            input_value=original,
            resolved_value=row["ensembl_gene_id"],
            confidence=picked.confidence,
            source=picked.source,
            alternatives=picked.alternatives,
            ensembl_gene_id=row["ensembl_gene_id"],
            symbol=row["symbol"],
            organism=ctx.organism,
            ncbi_gene_id=row["ncbi_gene_id"],
            ensembl_release=ctx.extras["release"],
        )


class ProteinResultBuilder:
    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> ProteinResolution:
        row = picked.chosen if picked is not None else None
        if row is None:
            return ProteinResolution(
                input_value=original,
                resolved_value=None,
                confidence=0.0,
                source="none",
                organism=ctx.organism,
                uniprot_release=ctx.extras.get("release"),
            )
        return ProteinResolution(
            input_value=original,
            resolved_value=row["uniprot_id"],
            confidence=picked.confidence,
            source=picked.source,
            alternatives=picked.alternatives,
            uniprot_id=row["uniprot_id"],
            gene_name=row["gene_name"],
            protein_name=row["protein_name"],
            organism=ctx.organism,
            uniprot_release=ctx.extras["release"],
        )


class ProteinSequenceEnricher:
    """Add each resolved protein's sequence from the proteins table."""

    def enrich(
        self, results: dict[str, ProteinResolution], ctx: ResolverContext
    ) -> dict[str, ProteinResolution]:
        ids = sorted({r.uniprot_id for r in results.values() if r.uniprot_id})
        hits = TableLookup("proteins", "uniprot_id").lookup(ids, ctx)
        for result in results.values():
            hit = hits.get(result.uniprot_id) if result.uniprot_id else None
            if hit is not None:
                result.sequence = hit.candidates[0]["sequence"]
                result.sequence_length = hit.candidates[0]["sequence_length"]
        return results


gene_pipeline: ResolverPipeline[GeneResolution] = ResolverPipeline(
    tool="resolve_genes",
    result_builder=GeneResultBuilder(),
    preprocessor=_gene_key,
    local_lookup=TableLookup("aliases", "alias"),
    disambiguator=TieredAliasDisambiguator(
        "ensembl_gene_id",
        GENE_ALIAS_TIERS,
        "ensembl",
        _gene_alias_types,
        rank=lambda r: (r["biotype"] != "protein_coding",),
    ),
)

protein_pipeline: ResolverPipeline[ProteinResolution] = ResolverPipeline(
    tool="resolve_proteins",
    result_builder=ProteinResultBuilder(),
    preprocessor=_protein_key,
    local_lookup=TableLookup("aliases", "alias"),
    disambiguator=TieredAliasDisambiguator(
        "uniprot_id",
        PROTEIN_ALIAS_TIERS,
        "uniprot",
        lambda original, input_type: _PROTEIN_LANES[input_type],
        rank=lambda r: (-(r["annotation_score"] or 0),),
    ),
    enricher=ProteinSequenceEnricher(),
)


# ---------------------------------------------------------------------------
# Entry points (called by the built-in backends in genes.py and proteins.py)
# ---------------------------------------------------------------------------


def _extras(organism: str, input_type: str) -> dict[str, object]:
    species = scientific_name(organism)
    if species is None:
        raise ValueError(
            f"The Ensembl reference tables cover {sorted(ORGANISMS.values())}, not {organism!r}"
        )
    return {"scientific_name": species, "input_type": input_type}


def resolve_genes(
    values: list[str], *, organism: str, input_type: str, snapshot: str | None = None
) -> ResolutionReport:
    extras = _extras(organism, input_type)
    if values:
        aliases = _open(GENE_ALIASES, snapshot)
        release = _build_info(aliases, "ensembl_release")
        extras["aliases"] = aliases
        extras["release"] = int(release) if release else None
    return gene_pipeline.resolve(values, organism=organism, extras=extras)


def resolve_proteins(
    values: list[str], *, organism: str, input_type: str, snapshot: str | None = None
) -> ResolutionReport:
    extras = _extras(organism, input_type)
    if values:
        aliases = _open(PROTEIN_ALIASES, snapshot)
        if snapshot is None:  # read sequences from the same build as the aliases
            snapshot = _build_info(aliases, "snapshot")
        extras["aliases"] = aliases
        extras["release"] = _build_info(aliases, "uniprot_release")
        extras["proteins"] = _open(PROTEINS, snapshot)
    return protein_pipeline.resolve(values, organism=organism, extras=extras)
