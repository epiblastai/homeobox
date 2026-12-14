"""A few compounds and synonyms for the PubChem table tests."""

import polars as pl

from build_apps.pubchem.tables import COMPOUNDS, SYNONYMS

RELEASE = "2026-12-01"

ASPIRIN_KEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
CAFFEINE_KEY = "RYYVLZVUVIJVGH-UHFFFAOYSA-N"

COMPOUND_ROWS = [
    # (pubchem_cid, title, smiles, inchi_key, iupac_name)
    (200, "Shared A", "CCO", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "ethanol"),
    (300, "Shared B", "CCCO", "BDERNNFJNOPAEC-UHFFFAOYSA-N", "propan-1-ol"),
    (2244, "Aspirin", "CC(=O)OC1=CC=CC=C1C(=O)O", ASPIRIN_KEY, "2-acetyloxybenzoic acid"),
    (2519, "Caffeine", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", CAFFEINE_KEY, None),
    # Deposited twice under one InChIKey.
    (2520, "Caffeine copy", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", CAFFEINE_KEY, None),
    (5793, "D-Glucose", None, None, None),
]

SYNONYM_ROWS = [
    # (synonym_original, pubchem_cid, is_title)
    ("Shared A", 200, True),
    ("shared name", 200, False),
    ("Shared B", 300, True),
    ("Shared Name", 300, False),
    ("Aspirin", 2244, True),
    ("Acetylsalicylic acid", 2244, False),
    ("Caffeine", 2519, True),
    ("Caffeine copy", 2520, True),
    ("D-Glucose", 5793, True),
    # A synonym of another compound that is also a title: the title wins.
    ("aspirin", 300, False),
]


def table_rows():
    compounds = pl.DataFrame(
        COMPOUND_ROWS,
        schema=["pubchem_cid", "title", "smiles", "inchi_key", "iupac_name"],
        orient="row",
    )
    synonyms = pl.DataFrame(
        SYNONYM_ROWS, schema=["synonym_original", "pubchem_cid", "is_title"], orient="row"
    ).select(
        pl.col("synonym_original").str.to_lowercase().alias("synonym"),
        "synonym_original",
        "pubchem_cid",
        "is_title",
    )
    return {COMPOUNDS: lambda: iter([compounds]), SYNONYMS: lambda: iter([synonyms])}
