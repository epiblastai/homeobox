"""Proteins and their names from UniProtKB/Swiss-Prot (reviewed entries).

The REST API streams every reviewed entry of an organism (about 20,000 for
human) as JSON, restricted to the fields used here, and names the UniProt
release in a response header.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from ..download import get
from .tables import Organism

REST = "https://rest.uniprot.org/uniprotkb"
FIELDS = "accession,protein_name,gene_names,sequence,annotation_score"


def _query(organism: Organism) -> str:
    return f"organism_id:{organism.taxon_id} AND reviewed:true"


def current_release() -> str:
    """The live UniProt release, e.g. ``2026_04``."""
    response = get(
        f"{REST}/search",
        params={"query": "reviewed:true", "fields": "accession", "size": 1},
    )
    return response.headers["X-UniProt-Release"]


def fetch(organism: Organism) -> tuple[str, list[dict[str, Any]]]:
    """Every reviewed entry of the organism, and the release they come from."""
    response = get(
        f"{REST}/stream",
        params={"query": _query(organism), "format": "json", "fields": FIELDS},
    )
    entries = response.json()["results"]
    expected = response.headers.get("X-Total-Results")
    if expected is not None and int(expected) != len(entries):
        raise RuntimeError(
            f"UniProt stream for {organism.scientific_name} returned "
            f"{len(entries)} entries, expected {expected}"
        )
    return response.headers["X-UniProt-Release"], entries


def _value(item: dict[str, Any] | None) -> str | None:
    return item.get("value") if item else None


def _protein_names(description: dict[str, Any]) -> list[tuple[str, str]]:
    """(name, alias type) pairs; the recommended full name first."""
    names: list[tuple[str, str]] = []
    recommended = description.get("recommendedName") or {}
    if full := _value(recommended.get("fullName")):
        names.append((full, "protein_name"))
    names += [(_value(s), "short_name") for s in recommended.get("shortNames", [])]
    for alternative in description.get("alternativeNames", []):
        if full := _value(alternative.get("fullName")):
            names.append((full, "alt_name"))
        names += [(_value(s), "short_name") for s in alternative.get("shortNames", [])]
    for key in ("cdAntigenNames", "innNames"):
        names += [(_value(n), "alt_name") for n in description.get(key, [])]
    if allergen := _value(description.get("allergenName")):
        names.append((allergen, "alt_name"))
    return [(name, kind) for name, kind in names if name]


def _gene_names(genes: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(name, alias type) pairs. An entry encoded by several genes (e.g. the
    histone clusters) lists each gene's name, all equally primary."""
    names: list[tuple[str, str]] = []
    for gene in genes:
        if name := _value(gene.get("geneName")):
            names.append((name, "gene_name"))
        names += [(_value(s), "gene_synonym") for s in gene.get("synonyms", [])]
        names += [(_value(s), "orf_name") for s in gene.get("orfNames", [])]
    return [(name, kind) for name, kind in names if name]


def entry_rows(entry: dict[str, Any], organism: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One entry's ``uniprot_proteins`` row and its alias rows (before Ensembl IDs)."""
    accession = entry["primaryAccession"]
    protein_names = _protein_names(entry.get("proteinDescription") or {})
    gene_names = _gene_names(entry.get("genes") or [])
    protein_name = next((n for n, k in protein_names if k == "protein_name"), None)
    gene_name = next((n for n, k in gene_names if k == "gene_name"), None)
    sequence = (entry.get("sequence") or {}).get("value")
    protein = {
        "organism": organism,
        "uniprot_id": accession,
        "protein_name": protein_name,
        "gene_name": gene_name,
        "sequence": sequence,
        "sequence_length": len(sequence) if sequence else None,
    }
    aliases = [
        {"uniprot_id": accession, "alias_original": name, "alias_type": kind}
        for name, kind in [(accession, "accession"), *protein_names, *gene_names]
    ]
    return protein, aliases


def tables(entries: list[dict[str, Any]], organism: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``uniprot_proteins`` rows and alias rows (``uniprot_id``,
    ``alias_original``, ``alias_type``) for one organism's entries."""
    proteins, aliases = [], []
    for entry in entries:
        protein, entry_aliases = entry_rows(entry, organism)
        proteins.append(protein | {"annotation_score": entry.get("annotationScore")})
        aliases += entry_aliases
    return pl.DataFrame(proteins, infer_schema_length=None), pl.DataFrame(aliases)
