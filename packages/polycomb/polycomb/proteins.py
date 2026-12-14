"""Protein name and UniProt accession resolution.

Human and mouse resolve against the Ensembl/UniProt reference tables (see
``polycomb.ensembl_tables``). Other organisms resolve names through gget on the
shared resolver pipeline: Ensembl IDs through ``gget.info``, gene names and
synonyms through ``gget.search`` and then ``gget.info``. gget cannot look up a
UniProt accession, so for these organisms accessions come back unresolved.
"""

import re
from typing import Literal

from polycomb import ensembl_tables
from polycomb.genes import (
    _base_ensembl_id,
    _is_ensembl_id,
    _scientific_name_for_organism,
    _synonyms_contain,
)
from polycomb.resolvers import Disambiguation, ResolverContext, ResolverPipeline
from polycomb.resolvers.backends import Backend, register_builtin, run_backend
from polycomb.types import ProteinResolution, ResolutionReport

_ENSEMBL_PROTEIN_INPUT_RE = re.compile(r"^ENS[A-Z]*[GTP]\d+(\.\d+)?$")

# UniProtKB's own accession grammar, which is 6 or 10 characters and cannot be
# confused with a gene symbol or protein name (the second character is always a
# digit, and no symbol vocabulary has that shape).
_UNIPROT_ACCESSION_RE = re.compile(
    r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})$"
)


# ---------------------------------------------------------------------------
# Pipeline stages (see specs/resolver-framework.md)
# ---------------------------------------------------------------------------


def _lowercase(value: str, ctx: ResolverContext) -> str:
    """Preprocess: protein aliases are matched case-insensitively."""
    return value.lower()


def _is_missing(value) -> bool:
    if value is None:
        return True
    try:
        return bool(value != value)
    except (TypeError, ValueError):
        return False


def _first_text(value) -> str | None:
    if _is_missing(value):
        return None
    if isinstance(value, list):
        for item in value:
            text = _first_text(item)
            if text:
                return text
        return None
    text = str(value).strip()
    if text.lower() in {"nan", "none", "<na>"}:
        return None
    return text or None


def _is_ensembl_protein_input(value: str) -> bool:
    return bool(_ENSEMBL_PROTEIN_INPUT_RE.match(value.split(".")[0]))


def _base_accession(value: str) -> str:
    """Strip a UniProt isoform suffix (``P46013-2`` -> ``P46013``)."""
    return value.strip().split("-")[0].upper()


def _is_uniprot_accession(value: str) -> bool:
    return bool(_UNIPROT_ACCESSION_RE.match(_base_accession(value)))


def _unresolved(original: str, organism: str | None) -> ProteinResolution:
    return ProteinResolution(
        input_value=original,
        resolved_value=None,
        confidence=0.0,
        source="none",
        organism=organism,
    )


class UnresolvedProteinBuilder:
    """Build the unresolved stub for an input no fallback could resolve.

    The pipeline has no local lookup, so the builder only ever sees misses.
    """

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> ProteinResolution:
        return _unresolved(original, ctx.organism)


class ProteinGgetFallback:
    """Fallback: resolve Ensembl IDs or exact gene aliases through gget.info.

    ``gget.info`` accepts Ensembl gene/transcript/translation IDs and returns
    UniProt metadata. It does not resolve UniProt accessions directly in the
    installed gget version, so non-Ensembl inputs first use ``gget.search`` for
    an exact gene-symbol or synonym hit.
    """

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> ProteinResolution | None:
        if _is_ensembl_protein_input(original):
            return self._resolve_ensembl_id(
                original,
                original,
                ctx,
                source="gget_info",
                confidence=1.0,
            )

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

        matches = candidate_df[candidate_df["gene_name"].str.lower() == key]
        source = "gget_search_info"
        confidence = 1.0
        if matches.empty:
            matches = candidate_df[
                candidate_df["synonym"].apply(lambda value: _synonyms_contain(value, key))
            ]
            source = "gget_search_synonym_info"
            confidence = 0.9
        if matches.empty:
            return None

        matches = matches.assign(
            _is_protein_coding=matches["biotype"].apply(lambda value: value == "protein_coding")
        ).sort_values("_is_protein_coding", ascending=False)
        picked = matches.iloc[0].to_dict()
        ensembl_id = _base_ensembl_id(str(picked["ensembl_id"]))
        return self._resolve_ensembl_id(
            ensembl_id,
            original,
            ctx,
            source=source,
            confidence=confidence,
        )

    def _resolve_ensembl_id(
        self,
        ensembl_id: str,
        original: str,
        ctx: ResolverContext,
        *,
        source: str,
        confidence: float,
    ) -> ProteinResolution | None:
        try:
            import gget

            df = gget.info(ensembl_id, verbose=False)
        except Exception:
            return None
        if df is None or df.empty:
            return None

        row = df.iloc[0].to_dict()
        uniprot_id = _first_text(row.get("uniprot_id"))
        if uniprot_id is None:
            return None
        protein_name = _first_text(row.get("protein_names"))
        gene_name = _first_text(row.get("primary_gene_name")) or _first_text(
            row.get("ensembl_gene_name")
        )
        return ProteinResolution(
            input_value=original,
            resolved_value=uniprot_id,
            confidence=confidence,
            source=source,
            uniprot_id=uniprot_id,
            gene_name=gene_name,
            protein_name=protein_name,
            organism=ctx.organism,
        )


protein_pipeline: ResolverPipeline[ProteinResolution] = ResolverPipeline(
    tool="resolve_proteins",
    result_builder=UnresolvedProteinBuilder(),
    preprocessor=_lowercase,
    fallbacks=[ProteinGgetFallback()],
)


# ---------------------------------------------------------------------------
# Built-in backend
# ---------------------------------------------------------------------------


def _gget_resolve_proteins(
    values: list[str],
    *,
    organism: str = "human",
    input_type: Literal["name", "accession", "auto"] = "auto",
) -> ResolutionReport:
    """Organisms without Ensembl reference tables: resolve names through gget.

    UniProt accessions are routed away from the name lane (gget would only
    misread them as gene symbols) and come back unresolved: gget has no lookup
    by accession.
    """
    if input_type == "auto":
        name_idx = [i for i, v in enumerate(values) if not _is_uniprot_accession(v)]
    elif input_type == "name":
        name_idx = list(range(len(values)))
    else:
        name_idx = []

    results = [_unresolved(value, organism) for value in values]

    scientific_name = _scientific_name_for_organism(organism)
    if name_idx and scientific_name is not None:
        extras: dict[str, object] = {"scientific_name": scientific_name}
        report = protein_pipeline.resolve(
            [values[i] for i in name_idx], organism=organism, extras=extras
        )
        for i, res in zip(name_idx, report.results, strict=True):
            results[i] = res

    resolved_count = sum(1 for r in results if r.resolved_value is not None)
    ambiguous_count = sum(1 for r in results if len(r.alternatives) > 0)

    return ResolutionReport(
        tool="resolve_proteins",
        total=len(values),
        resolved=resolved_count,
        unresolved=len(values) - resolved_count,
        ambiguous=ambiguous_count,
        results=results,
    )


def _builtin_resolve_proteins(
    values: list[str],
    *,
    organism: str = "human",
    input_type: Literal["name", "accession", "auto"] = "auto",
    snapshot: str | None = None,
) -> ResolutionReport:
    """Built-in backend: the Ensembl reference tables for human and mouse, gget
    for other organisms."""
    if ensembl_tables.scientific_name(organism) is not None:
        return ensembl_tables.resolve_proteins(
            values, organism=organism, input_type=input_type, snapshot=snapshot
        )
    if snapshot is not None:
        raise ValueError(f"snapshot applies only to human and mouse, not {organism!r}")
    return _gget_resolve_proteins(values, organism=organism, input_type=input_type)


register_builtin(
    Backend(
        tool="resolve_proteins",
        resolve=_builtin_resolve_proteins,
        description=(
            "Human and mouse: Ensembl/UniProt reference tables (hf://datasets/epiblastai/"
            "polycomb-ensembl). Other organisms: Ensembl via gget (names only)."
        ),
        options=frozenset({"snapshot"}),
    )
)

_PROTEIN_INPUT_TYPES = ("name", "accession", "auto")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_proteins(
    values: list[str],
    organism: str = "human",
    input_type: Literal["name", "accession", "auto"] = "auto",
    **options,
) -> ResolutionReport:
    """Resolve protein names or UniProt accessions to canonical UniProt IDs.

    The work is done by the active backend for this tool (see
    ``polycomb.resolvers.backends``).

    Parameters
    ----------
    values
        Protein names, gene names, UniProt accessions, or a mix.
    organism
        Organism context for resolution (default ``"human"``).
    input_type
        ``"name"`` for protein/gene names, ``"accession"`` for UniProt
        accessions, ``"auto"`` to detect per-value.
    **options
        Backend-specific options. The built-in backend accepts ``snapshot``, a
        build of the Ensembl reference tables to pin to (human and mouse only),
        e.g. ``"ensembl-116_uniprot-2026_04"``. Default: the latest build.

    Returns
    -------
    ResolutionReport
        One ``ProteinResolution`` per input value.
    """
    if input_type not in _PROTEIN_INPUT_TYPES:
        raise ValueError(f"input_type must be one of {_PROTEIN_INPUT_TYPES}, got {input_type!r}")
    return run_backend(
        "resolve_proteins", values, options, organism=organism, input_type=input_type
    )
