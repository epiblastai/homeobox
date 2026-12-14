"""Names and columns of the Cellosaurus cell line reference tables.

Two LanceDB tables, written together by one build (a "snapshot"):

- ``cellosaurus_cell_lines``: one row per cell line (Cellosaurus accession).
- ``cellosaurus_synonyms``: one row per (name, cell line): every cell line's
  name, synonyms, accession and secondary accessions, for name lookup.

``synonym`` is lowercased for case-insensitive exact matching, and
``normalized`` is ``synonym`` without punctuation or spaces (see
``normalize``), for matching spellings such as ``HEK-293T`` and ``HEK293T``.
Each table's schema metadata records the snapshot, and each build tags its
version of both tables with the snapshot name, so a reader can pin both to the
same build.
"""

from __future__ import annotations

import re

import pyarrow as pa

CELL_LINES = "cellosaurus_cell_lines"
SYNONYMS = "cellosaurus_synonyms"

# Which of a cell line's names a synonym row holds, best match first.
SYNONYM_KINDS = ("name", "accession", "synonym", "secondary_accession")

CELL_LINE_SCHEMA = pa.schema(
    [
        ("cellosaurus_id", pa.string()),
        ("cell_line_name", pa.string()),
        # Species of origin, "; "-separated (hybrids have several).
        ("species", pa.string()),
        ("ncbi_taxonomy_ids", pa.list_(pa.int64())),
        # Disease names, "; "-separated, and their NCIt and Orphanet IDs.
        ("disease", pa.string()),
        ("disease_ids", pa.list_(pa.string())),
        ("sex", pa.string()),
        ("age", pa.string()),
        ("category", pa.string()),
        # The cell lines this one derives from (Cellosaurus accessions).
        ("parent_ids", pa.list_(pa.string())),
        ("cell_type_ids", pa.list_(pa.string())),  # Cell Ontology, e.g. CL:0000236
        ("derived_from_site_ids", pa.list_(pa.string())),  # UBERON
        # Why the cell line is problematic (misidentified, contaminated, ...), if it is.
        ("problematic", pa.string()),
        ("cross_references", pa.list_(pa.string())),  # e.g. ATCC:CCL-2
    ]
)

SYNONYM_SCHEMA = pa.schema(
    [
        ("synonym", pa.string()),
        ("synonym_original", pa.string()),
        ("normalized", pa.string()),
        ("cellosaurus_id", pa.string()),
        ("kind", pa.string()),  # one of SYNONYM_KINDS
    ]
)

_NOT_ALPHANUMERIC = re.compile(r"[\W_]+")


def normalize(name: str) -> str:
    """Lowercase, without anything but letters and digits: ``HEK-293T`` -> ``hek293t``.

    polycomb's reader normalizes its inputs the same way.
    """
    return _NOT_ALPHANUMERIC.sub("", name.lower())


def snapshot_name(release: str) -> str:
    """The tag both tables of one build get, e.g. ``cellosaurus-57.0``."""
    return f"cellosaurus-{release}"
