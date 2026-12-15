"""Schema authorities, resolver bindings, and registered harmonization tools."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from polycomb.cell_lines import resolve_cell_lines
from polycomb.genes import resolve_genes
from polycomb.guide_rna import resolve_guide_sequences
from polycomb.molecules import resolve_molecules
from polycomb.ols import OLSOntology, get_ols_ontology
from polycomb.ontologies import resolve_ontology_terms
from polycomb.proteins import resolve_proteins
from polycomb.types import ResolutionReport

ResolutionMode = Literal["single", "none"]


class CrossReferenceDbRegistry(StrEnum):
    """Identifier authority names represented in the reference DB."""

    ENSEMBL = "ENSEMBL"
    ENSEMBL_BIOMART = "Ensembl BioMart"
    GENCODE = "GENCODE"
    NCBI_GENE = "NCBI Gene"
    NCBI_TAXONOMY = "NCBI Taxonomy"
    UNIPROT = "UniProt"
    PUBCHEM = "PubChem"
    CELLOSAURUS = "Cellosaurus"
    DOI = "DOI"
    PUBMED = "PubMed"
    GENBANK = "GenBank"
    REFSEQ = "RefSeq"
    INCHI = "InChI"
    CHEMBL = "ChEMBL"


def parse_ontology(value: str) -> OLSOntology:
    """Parse a schema ``ontology_name`` string into the OLS ontology it names.

    Any ontology OLS serves is accepted, by OLS id or CURIE prefix in any case
    (see :func:`polycomb.ols.get_ols_ontology`). Raises ``ValueError`` otherwise.
    """
    return get_ols_ontology(value)


def parse_crossref(value: str) -> CrossReferenceDbRegistry:
    """Parse a schema ``database_name`` string into :class:`CrossReferenceDbRegistry`."""
    try:
        return CrossReferenceDbRegistry(value)
    except ValueError as exc:
        known = ", ".join(sorted(member.value for member in CrossReferenceDbRegistry))
        raise ValueError(
            f"Unknown cross-reference database {value!r}. Known databases: {known}"
        ) from exc


@dataclass(frozen=True)
class ResolverBinding:
    """How a schema authority resolves in single-column mode."""

    tool: str
    resolution_field: str = "resolved_value"
    resolver_kwargs: dict[str, Any] = field(default_factory=dict)
    mode: ResolutionMode = "single"


@dataclass(frozen=True)
class ResolverTool:
    fn: Callable[..., ResolutionReport]
    values_param: str = "values"


_CROSSREF_NONE = ResolverBinding(tool="", mode="none")

CROSSREF_BINDINGS: dict[CrossReferenceDbRegistry, ResolverBinding] = {
    CrossReferenceDbRegistry.ENSEMBL: ResolverBinding(
        tool="resolve_genes",
        resolution_field="ensembl_gene_id",
        resolver_kwargs={"input_type": "ensembl_id"},
    ),
    CrossReferenceDbRegistry.GENCODE: ResolverBinding(
        tool="resolve_genes",
        resolution_field="ensembl_gene_id",
        resolver_kwargs={"input_type": "ensembl_id"},
    ),
    CrossReferenceDbRegistry.UNIPROT: ResolverBinding(
        tool="resolve_proteins",
        resolution_field="uniprot_id",
    ),
    CrossReferenceDbRegistry.PUBCHEM: ResolverBinding(
        tool="resolve_molecules",
        resolution_field="pubchem_cid",
        resolver_kwargs={"input_type": "cid"},
    ),
    CrossReferenceDbRegistry.CELLOSAURUS: ResolverBinding(
        tool="resolve_cell_lines",
        resolution_field="cellosaurus_id",
    ),
    CrossReferenceDbRegistry.ENSEMBL_BIOMART: _CROSSREF_NONE,
    CrossReferenceDbRegistry.NCBI_GENE: _CROSSREF_NONE,
    CrossReferenceDbRegistry.NCBI_TAXONOMY: _CROSSREF_NONE,
    CrossReferenceDbRegistry.DOI: _CROSSREF_NONE,
    CrossReferenceDbRegistry.PUBMED: _CROSSREF_NONE,
    CrossReferenceDbRegistry.GENBANK: _CROSSREF_NONE,
    CrossReferenceDbRegistry.REFSEQ: _CROSSREF_NONE,
    CrossReferenceDbRegistry.INCHI: _CROSSREF_NONE,
    CrossReferenceDbRegistry.CHEMBL: _CROSSREF_NONE,
}


def ontology_binding(ontology: OLSOntology) -> ResolverBinding:
    """Return the resolver binding for an ontology: an OLS search within it.

    Ontology-aligned columns hold term CURIEs (``CL:0000084``), not labels.
    """
    return ResolverBinding(
        tool="resolve_ontology_terms",
        resolution_field="ontology_term_id",
        resolver_kwargs={"ontology": ontology.ontology_id},
    )


def crossref_binding(database: CrossReferenceDbRegistry) -> ResolverBinding:
    """Return the resolver binding for a cross-reference database authority."""
    try:
        return CROSSREF_BINDINGS[database]
    except KeyError as exc:
        raise KeyError(f"No resolver binding for cross-reference database {database!r}") from exc


RESOLVER_TOOLS: dict[str, ResolverTool] = {
    "resolve_genes": ResolverTool(resolve_genes),
    "resolve_proteins": ResolverTool(resolve_proteins),
    "resolve_molecules": ResolverTool(resolve_molecules),
    "resolve_guide_sequences": ResolverTool(resolve_guide_sequences, values_param="sequences"),
    "resolve_ontology_terms": ResolverTool(resolve_ontology_terms),
    "resolve_cell_lines": ResolverTool(resolve_cell_lines),
}


def list_resolver_tools() -> list[str]:
    return sorted(RESOLVER_TOOLS)


def _validate_bindings() -> None:
    missing_crossref = set(CrossReferenceDbRegistry) - set(CROSSREF_BINDINGS)
    if missing_crossref:
        raise RuntimeError(
            f"CrossReferenceDbRegistry members missing bindings: "
            f"{sorted(missing_crossref, key=str)}"
        )

    for database, binding in CROSSREF_BINDINGS.items():
        if binding.mode == "single" and binding.tool not in RESOLVER_TOOLS:
            raise RuntimeError(
                f"Cross-reference {database.value!r} binding tool {binding.tool!r} "
                f"is not registered in RESOLVER_TOOLS"
            )


_validate_bindings()
