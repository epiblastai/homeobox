"""Names, columns and organisms of the gene and protein reference tables.

Three LanceDB tables, written together by one build (a "snapshot"):

- ``ensembl_gene_aliases``: one row per (organism, alias, Ensembl gene). Every
  gene's stable ID, symbol and symbol synonyms are aliases, and each row carries
  the gene's fields, so one lookup answers a resolution.
- ``uniprot_protein_aliases``: one row per (organism, alias, UniProt accession):
  the accession, protein names, gene names and the Ensembl gene, transcript and
  protein IDs that Ensembl maps to the accession.
- ``uniprot_proteins``: one row per accession, with its sequence, kept apart so
  the sequence is not repeated on every alias row.

``alias`` is lowercased for case-insensitive exact matching. Each table's schema
metadata records the snapshot, and each build tags its version of every table
with the snapshot name, so a reader can pin all three to the same build.
"""

from __future__ import annotations

from dataclasses import dataclass

import pyarrow as pa

GENE_ALIASES = "ensembl_gene_aliases"
PROTEIN_ALIASES = "uniprot_protein_aliases"
PROTEINS = "uniprot_proteins"


@dataclass(frozen=True)
class Organism:
    scientific_name: str
    common_name: str
    taxon_id: int


ORGANISMS = {
    o.scientific_name: o
    for o in [
        Organism("homo_sapiens", "human", 9606),
        Organism("mus_musculus", "mouse", 10090),
    ]
}

# Alias types, best first. A tier-0 alias names its target outright; a tier-1
# alias (a synonym) is weaker evidence and resolves with lower confidence.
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

GENE_ALIAS_SCHEMA = pa.schema(
    [
        ("organism", pa.string()),
        ("alias", pa.string()),
        ("alias_original", pa.string()),
        ("alias_type", pa.string()),
        ("ensembl_gene_id", pa.string()),
        ("symbol", pa.string()),
        ("ncbi_gene_id", pa.int64()),
        ("biotype", pa.string()),
        ("chromosome", pa.string()),
        # False for genes on alternate haplotypes and patches, which repeat
        # genes of the primary assembly under other IDs.
        ("primary_assembly", pa.bool_()),
    ]
)

PROTEIN_ALIAS_SCHEMA = pa.schema(
    [
        ("organism", pa.string()),
        ("alias", pa.string()),
        ("alias_original", pa.string()),
        ("alias_type", pa.string()),
        ("uniprot_id", pa.string()),
        ("protein_name", pa.string()),
        ("gene_name", pa.string()),
        # UniProt's 1-5 annotation score: breaks ties between accessions.
        ("annotation_score", pa.float64()),
    ]
)

PROTEIN_SCHEMA = pa.schema(
    [
        ("organism", pa.string()),
        ("uniprot_id", pa.string()),
        ("protein_name", pa.string()),
        ("gene_name", pa.string()),
        ("sequence", pa.string()),
        ("sequence_length", pa.int64()),
    ]
)


def snapshot_name(ensembl_release: int, uniprot_release: str) -> str:
    """The tag every table of one build gets, e.g. ``ensembl-116_uniprot-2026_04``."""
    return f"ensembl-{ensembl_release}_uniprot-{uniprot_release}"
