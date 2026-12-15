"""Gene symbol and Ensembl ID resolution.

Human and mouse resolve against the Ensembl reference tables (see
``polycomb.ensembl_tables``). Other organisms go straight to Ensembl through
gget, in two lanes on the shared resolver pipeline: symbols through
``gget.search`` and Ensembl IDs through ``gget.info``.
"""

import logging
import re
from typing import Literal

import requests

from polycomb import ensembl_tables
from polycomb._rate_limit import rate_limited
from polycomb.resolvers import Disambiguation, ResolverContext, ResolverPipeline
from polycomb.resolvers.backends import Backend, register_builtin, run_backend
from polycomb.types import GeneResolution, ResolutionReport

logger = logging.getLogger(__name__)

_ENSEMBL_ID_RE = re.compile(r"^ENS[A-Z]*G\d+(\.\d+)?$")
# The species part of an Ensembl gene ID: "ENSG" (human), "ENSMUSG" (mouse), …
_ENSEMBL_GENE_PREFIX_RE = re.compile(r"^(ENS[A-Z]*?G)\d")
_ORGANISM_BY_ENSEMBL_PREFIX = {"ENSG": "human", "ENSMUSG": "mouse"}

_ENSEMBL_SPECIES_URL = "https://rest.ensembl.org/info/species"

# Accession-based placeholder symbols assigned by GENCODE (e.g., AC134879.3, AL590822.2)
_ACCESSION_PLACEHOLDER_RE = re.compile(r"^[A-Z]{2}\d{6}\.\d+$")

# Riken clone symbols from mouse datasets (e.g., 1700049J03Rik, 2410002F23Rik)
_RIKEN_CLONE_RE = re.compile(r"^\d+[A-Z]\d+Rik$")

# A scientific name in gget's form: genus_species, optionally a subspecies.
_BINOMIAL_RE = re.compile(r"^[a-z]+(_[a-z]+)+$")

_FALLBACK_SPECIES_BY_ORGANISM = {
    "human": "homo_sapiens",
    "homo_sapiens": "homo_sapiens",
    "mouse": "mus_musculus",
    "mus_musculus": "mus_musculus",
}


def is_placeholder_symbol(symbol: str) -> bool:
    """Check if a gene symbol is an accession-based placeholder or Riken clone.

    These are provisional identifiers assigned by GENCODE or RIKEN to genes
    that lack a proper HGNC/MGI symbol — typically lncRNAs, pseudogenes, and
    antisense RNAs. They are valid identifiers but often fail resolution
    against canonical gene databases.
    """
    return bool(_ACCESSION_PLACEHOLDER_RE.match(symbol) or _RIKEN_CLONE_RE.match(symbol))


# ---------------------------------------------------------------------------
# Organism names
# ---------------------------------------------------------------------------

# Every name or alias Ensembl knows (lowercase, spaces for underscores) → the
# Ensembl species names that carry it. Fetched once per process.
_ensembl_species_by_alias: dict[str, list[dict]] | None = None


def _alias_key(name: str) -> str:
    return name.strip().lower().replace("_", " ")


@rate_limited("ensembl")
def _fetch_ensembl_species() -> list[dict]:
    """Every species Ensembl serves, with its names and aliases (one request)."""
    resp = requests.get(
        _ENSEMBL_SPECIES_URL, headers={"Content-Type": "application/json"}, timeout=60
    )
    resp.raise_for_status()
    return resp.json()["species"]


def _ensembl_species_index() -> dict[str, list[dict]] | None:
    global _ensembl_species_by_alias
    if _ensembl_species_by_alias is not None:
        return _ensembl_species_by_alias
    try:
        species = _fetch_ensembl_species()
    except requests.RequestException as exc:
        logger.warning("Could not fetch the Ensembl species list: %s", exc)
        return None  # not cached: the next call tries again
    index: dict[str, list[dict]] = {}
    for sp in species:
        names = [sp["name"], sp.get("common_name"), sp.get("display_name"), *sp["aliases"]]
        for key in {_alias_key(n) for n in names if n}:
            index.setdefault(key, []).append(sp)
    _ensembl_species_by_alias = index
    return index


def _ensembl_species_name(organism: str) -> str | None:
    """The Ensembl species name for a common name, alias or scientific name.

    Several Ensembl genomes can share a name ("dog" covers the reference and
    four breeds); the reference genome wins. None when Ensembl does not know
    the name, the match stays ambiguous, or Ensembl cannot be reached.
    """
    index = _ensembl_species_index()
    if index is None:
        return None
    matches = index.get(_alias_key(organism), [])
    if len(matches) > 1:
        matches = [
            sp for sp in matches if not sp.get("strain") or sp["strain"].startswith("reference")
        ]
    if len(matches) != 1:
        if matches:
            logger.warning(
                "Organism %r matches several Ensembl genomes: %s",
                organism,
                sorted(sp["name"] for sp in matches),
            )
        return None
    return matches[0]["name"]


def _scientific_name_for_organism(organism: str) -> str | None:
    """The species name gget expects (``"danio_rerio"``), or None if unknown.

    Human and mouse are built in. Any other name (``"zebrafish"``,
    ``"Danio rerio"``) is looked up in Ensembl's species list. If Ensembl does
    not know it or cannot be reached, a scientific name is used as given.
    """
    name = organism.strip().lower().replace(" ", "_")
    if name in _FALLBACK_SPECIES_BY_ORGANISM:
        return _FALLBACK_SPECIES_BY_ORGANISM[name]
    species = _ensembl_species_name(organism)
    if species is not None:
        return species
    return name if _BINOMIAL_RE.match(name) else None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_ensembl_id(value: str) -> bool:
    return bool(_ENSEMBL_ID_RE.match(value.split(".")[0]))


def _base_ensembl_id(value: str) -> str:
    return value.split(".")[0]


def _optional_int(value) -> int | None:
    if value is None:
        return None
    try:
        if value != value:
            return None
    except TypeError:
        pass
    text = str(value).strip()
    if not text:
        return None
    return int(float(text))


def _synonyms_contain(value, key: str) -> bool:
    if not isinstance(value, list):
        return False
    return key in {str(item).lower() for item in value}


def detect_organism_from_ensembl_ids(ids: list[str]) -> dict[str, str]:
    """Infer organism for each Ensembl gene ID from its prefix.

    Returns a mapping from Ensembl ID -> ``"human"`` (``ENSG``) or ``"mouse"``
    (``ENSMUSG``). Every other prefix, and anything that is not an Ensembl gene
    ID, maps to ``"unknown"``.
    """
    result: dict[str, str] = {}
    for eid in ids:
        match = _ENSEMBL_GENE_PREFIX_RE.match(eid)
        prefix = match.group(1) if match else None
        result[eid] = _ORGANISM_BY_ENSEMBL_PREFIX.get(prefix, "unknown")
    return result


# ---------------------------------------------------------------------------
# Pipeline stages: other organisms, straight to gget
# ---------------------------------------------------------------------------


def _lowercase(value: str, ctx: ResolverContext) -> str:
    """Preprocess: gene symbols are matched case-insensitively."""
    return value.lower()


class UnresolvedGeneBuilder:
    """Build the unresolved stub for an input no fallback could resolve.

    These pipelines have no local lookup, so the builder only ever sees misses.
    """

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> GeneResolution:
        return GeneResolution(
            input_value=original,
            resolved_value=None,
            confidence=0.0,
            source="none",
            organism=ctx.organism,
        )


class GeneSymbolGgetFallback:
    """Fallback: resolve exact symbols/synonyms through Ensembl via gget.search."""

    def try_resolve(self, key: str, original: str, ctx: ResolverContext) -> GeneResolution | None:
        species = ctx.extras.get("scientific_name")
        if not isinstance(species, str) or not species:
            return None
        try:
            import gget

            df = gget.search(original, species=species, id_type="gene", limit=None, verbose=False)
        except Exception:
            return None
        if df is None or df.empty:
            return None
        required_columns = {"ensembl_id", "gene_name", "biotype", "synonym"}
        if not required_columns.issubset(df.columns):
            return None

        candidate_df = df[df["ensembl_id"].apply(lambda value: _is_ensembl_id(str(value)))]
        if candidate_df.empty:
            return None

        exact_gene = candidate_df[candidate_df["gene_name"].str.lower() == key]
        source = "gget_search"
        confidence = 1.0
        matches = exact_gene
        if matches.empty:
            exact_synonym = candidate_df[
                candidate_df["synonym"].apply(lambda value: _synonyms_contain(value, key))
            ]
            matches = exact_synonym
            confidence = 0.9
            source = "gget_search_synonym"
        if matches.empty:
            return None

        matches = matches.assign(
            _is_protein_coding=matches["biotype"].apply(lambda value: value == "protein_coding")
        ).sort_values("_is_protein_coding", ascending=False)
        rows = list(matches.iter_rows(named=True)) if hasattr(matches, "iter_rows") else None
        if rows is None:
            rows = [row.to_dict() for _, row in matches.iterrows()]
        picked = rows[0]
        ensembl_id = _base_ensembl_id(str(picked["ensembl_id"]))
        alternatives = [
            _base_ensembl_id(str(row["ensembl_id"]))
            for row in rows[1:]
            if _base_ensembl_id(str(row["ensembl_id"])) != ensembl_id
        ]
        return GeneResolution(
            input_value=original,
            resolved_value=ensembl_id,
            confidence=confidence,
            source=source,
            alternatives=alternatives,
            ensembl_gene_id=ensembl_id,
            symbol=picked.get("gene_name"),
            organism=ctx.organism,
        )


class GeneEnsemblGgetFallback:
    """Fallback: resolve Ensembl gene IDs through gget.info."""

    def try_resolve(self, key: str, original: str, ctx: ResolverContext) -> GeneResolution | None:
        try:
            import gget

            df = gget.info(original, verbose=False)
        except Exception:
            return None
        if df is None or df.empty:
            return None

        row = df.iloc[0].to_dict()
        if row.get("object_type") != "Gene":
            return None
        raw_ensembl_id = row.get("ensembl_id")
        if raw_ensembl_id is None:
            return None
        ensembl_id = _base_ensembl_id(str(raw_ensembl_id))
        if not _is_ensembl_id(ensembl_id):
            return None
        symbol = row.get("primary_gene_name") or row.get("ensembl_gene_name")
        return GeneResolution(
            input_value=original,
            resolved_value=ensembl_id,
            confidence=1.0,
            source="gget_info",
            symbol=None if symbol is None else str(symbol),
            ensembl_gene_id=ensembl_id,
            organism=ctx.organism,
            ncbi_gene_id=_optional_int(row.get("ncbi_gene_id")),
        )


gene_symbol_pipeline: ResolverPipeline[GeneResolution] = ResolverPipeline(
    tool="resolve_genes",
    result_builder=UnresolvedGeneBuilder(),
    preprocessor=_lowercase,
    fallbacks=[GeneSymbolGgetFallback()],
)

gene_ensembl_pipeline: ResolverPipeline[GeneResolution] = ResolverPipeline(
    tool="resolve_genes",
    result_builder=UnresolvedGeneBuilder(),
    fallbacks=[GeneEnsemblGgetFallback()],
)


# ---------------------------------------------------------------------------
# Built-in backend
# ---------------------------------------------------------------------------


def _gget_resolve_genes(
    values: list[str],
    *,
    organism: str = "human",
    input_type: Literal["symbol", "ensembl_id", "auto"] = "auto",
) -> ResolutionReport:
    """Organisms without Ensembl reference tables: route symbols and Ensembl IDs
    to their gget pipelines and merge the reports."""
    # Route each input to the symbol or Ensembl-ID lane, tracking positions so
    # the two sub-reports can be merged back into the caller's order.
    if input_type == "auto":
        symbol_idx = [i for i, v in enumerate(values) if not _is_ensembl_id(v)]
        ensembl_idx = [i for i, v in enumerate(values) if _is_ensembl_id(v)]
    elif input_type == "symbol":
        symbol_idx = list(range(len(values)))
        ensembl_idx = []
    else:
        symbol_idx = []
        ensembl_idx = list(range(len(values)))

    results: list[GeneResolution] = [None] * len(values)  # type: ignore[list-item]

    if symbol_idx:
        scientific_name = _scientific_name_for_organism(organism)
        if scientific_name is None:
            for i in symbol_idx:
                results[i] = GeneResolution(
                    input_value=values[i],
                    resolved_value=None,
                    confidence=0.0,
                    source="none",
                    organism=organism,
                )
        else:
            extras = {"scientific_name": scientific_name}
            report = gene_symbol_pipeline.resolve(
                [values[i] for i in symbol_idx], organism=organism, extras=extras
            )
            for i, res in zip(symbol_idx, report.results, strict=True):
                results[i] = res

    if ensembl_idx:
        report = gene_ensembl_pipeline.resolve([values[i] for i in ensembl_idx], organism=organism)
        for i, res in zip(ensembl_idx, report.results, strict=True):
            results[i] = res

    resolved_count = sum(1 for r in results if r.resolved_value is not None)
    ambiguous_count = sum(1 for r in results if len(r.alternatives) > 0)

    return ResolutionReport(
        tool="resolve_genes",
        total=len(values),
        resolved=resolved_count,
        unresolved=len(values) - resolved_count,
        ambiguous=ambiguous_count,
        results=results,
    )


def _builtin_resolve_genes(
    values: list[str],
    *,
    organism: str = "human",
    input_type: Literal["symbol", "ensembl_id", "auto"] = "auto",
    snapshot: str | None = None,
) -> ResolutionReport:
    """Built-in backend: the Ensembl reference tables for human and mouse, gget
    for other organisms."""
    if ensembl_tables.scientific_name(organism) is not None:
        return ensembl_tables.resolve_genes(
            values, organism=organism, input_type=input_type, snapshot=snapshot
        )
    if snapshot is not None:
        raise ValueError(f"snapshot applies only to human and mouse, not {organism!r}")
    return _gget_resolve_genes(values, organism=organism, input_type=input_type)


register_builtin(
    Backend(
        tool="resolve_genes",
        resolve=_builtin_resolve_genes,
        description=(
            "Human and mouse: Ensembl reference tables (hf://datasets/epiblastai/"
            "polycomb-ensembl). Other organisms: Ensembl via gget."
        ),
        options=frozenset({"snapshot"}),
    )
)

_GENE_INPUT_TYPES = ("symbol", "ensembl_id", "auto")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_genes(
    values: list[str],
    organism: str = "human",
    input_type: Literal["symbol", "ensembl_id", "auto"] = "auto",
    **options,
) -> ResolutionReport:
    """Resolve gene symbols or Ensembl IDs to canonical identifiers.

    The work is done by the active backend for this tool (see
    ``polycomb.resolvers.backends``).

    Parameters
    ----------
    values
        Gene symbols, Ensembl IDs, or a mix.
    organism
        Organism context for resolution (default ``"human"``).
    input_type
        ``"symbol"`` for gene symbols, ``"ensembl_id"`` for Ensembl IDs,
        ``"auto"`` to detect per-value.
    **options
        Backend-specific options. The built-in backend accepts ``snapshot``, a
        build of the Ensembl reference tables to pin to (human and mouse only),
        e.g. ``"ensembl-116_uniprot-2026_04"``. Default: the latest build.

    Returns
    -------
    ResolutionReport
        One ``GeneResolution`` per input value.
    """
    if input_type not in _GENE_INPUT_TYPES:
        raise ValueError(f"input_type must be one of {_GENE_INPUT_TYPES}, got {input_type!r}")
    return run_backend("resolve_genes", values, options, organism=organism, input_type=input_type)
