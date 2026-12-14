"""Names and columns of the PubChem compound reference tables.

Two LanceDB tables, written together by one build (a "snapshot"):

- ``pubchem_compounds``: one row per compound (CID) with a title: its title,
  isomeric SMILES, InChIKey and computed IUPAC name.
- ``pubchem_synonyms``: one row per (synonym, CID): every compound's title and
  its filtered synonyms, for name lookup.

``synonym`` is lowercased for case-insensitive exact matching. Each table's
schema metadata records the snapshot, and each build tags its version of both
tables with the snapshot name, so a reader can pin both to the same build.
"""

from __future__ import annotations

import pyarrow as pa

COMPOUNDS = "pubchem_compounds"
SYNONYMS = "pubchem_synonyms"

COMPOUND_SCHEMA = pa.schema(
    [
        ("pubchem_cid", pa.int64()),
        ("title", pa.string()),
        # Isomeric SMILES, as PubChem's CID-SMILES lists it.
        ("smiles", pa.string()),
        ("inchi_key", pa.string()),
        ("iupac_name", pa.string()),
    ]
)

SYNONYM_SCHEMA = pa.schema(
    [
        ("synonym", pa.string()),
        ("synonym_original", pa.string()),
        ("pubchem_cid", pa.int64()),
        # The compound's title rather than one of its synonyms: the stronger match.
        ("is_title", pa.bool_()),
    ]
)


def snapshot_name(release: str) -> str:
    """The tag both tables of one build get, e.g. ``pubchem-2026-12-14``."""
    return f"pubchem-{release}"
