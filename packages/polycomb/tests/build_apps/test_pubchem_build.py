import gzip

import lancedb
import polars as pl
import pytest

from build_apps.pubchem import build, pubchem
from build_apps.pubchem.tables import COMPOUNDS, SYNONYMS

# Small stand-ins for PubChem's files: CID-sorted, tab-separated, with the
# quirks of the real ones (a name containing a tab, a malformed line, CIDs
# missing from some files).
FILES = {
    pubchem.TITLES: [
        "1\tAcetylcarnitine",
        "2244\tAspirin",
        "2519\tCaffeine",
        "not-a-cid\tjunk",
        "5793\tD-Glucose\twith a tab",
        "9999\tNo Synonyms",
    ],
    pubchem.SYNONYMS: [
        "2244\taspirin",
        "2244\tAcetylsalicylic acid",
        "2244\t2-Acetoxybenzoic acid",
        "2519\tCaffeine",
        "2519\tGuaranine",
        "2519\t   ",
        "3000\tUntitled synonym",
        "5793\tGlucose",
        "5793\tDextrose",
    ],
    pubchem.SMILES: [
        "2244\tCC(=O)OC1=CC=CC=C1C(=O)O",
        "2519\tCN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "5793\tC([C@@H]1[C@H]([C@@H]([C@H](C(O1)O)O)O)O)O",
    ],
    pubchem.INCHI_KEYS: [
        "1\tInChI=1S/x\tRDYMFSUJUZBWLH-UHFFFAOYSA-N",
        "2244\tInChI=1S/C9H8O4/x\tBSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "2519\tInChI=1S/C8H10N4O2/x\tRYYVLZVUVIJVGH-UHFFFAOYSA-N",
    ],
    pubchem.IUPAC_NAMES: [
        "2244\t2-acetyloxybenzoic acid",
        "2519\t1,3,7-trimethylpurine-2,6-dione",
    ],
}


@pytest.fixture
def paths(tmp_path):
    paths = {}
    for source, lines in FILES.items():
        path = tmp_path / source.filename
        with gzip.open(path, "wt") as f:
            f.write("\n".join(lines) + "\n")
        paths[source.filename] = path
    return paths


def rows(paths, chunk_bytes=64):
    # Tiny chunks, so the joins cross chunk boundaries.
    return build.table_rows(paths, chunk_bytes=chunk_bytes)


def collect(frames):
    return pl.concat(list(frames))


def test_read_splits_on_the_first_tabs(paths):
    titles = collect(pubchem.read(pubchem.TITLES, paths["CID-Title.gz"]))
    assert titles["pubchem_cid"].to_list() == [1, 2244, 2519, 5793, 9999]
    assert titles.filter(pl.col("pubchem_cid") == 5793)["title"].item() == "D-Glucose\twith a tab"

    keys = collect(pubchem.read(pubchem.INCHI_KEYS, paths["CID-InChI-Key.gz"]))
    assert keys.columns == ["pubchem_cid", "inchi_key"]
    assert keys["inchi_key"][1] == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"


@pytest.mark.parametrize("chunk_bytes", [64, 256, 1 << 20])
def test_compounds(paths, chunk_bytes):
    compounds = collect(rows(paths, chunk_bytes)[COMPOUNDS]()).sort("pubchem_cid")
    assert compounds["pubchem_cid"].to_list() == [1, 2244, 2519, 5793, 9999]
    aspirin = compounds.filter(pl.col("pubchem_cid") == 2244).to_dicts()[0]
    assert aspirin == {
        "pubchem_cid": 2244,
        "title": "Aspirin",
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "inchi_key": "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
        "iupac_name": "2-acetyloxybenzoic acid",
    }
    # Columns a file lacks for a CID stay empty.
    glucose = compounds.filter(pl.col("pubchem_cid") == 5793).to_dicts()[0]
    assert glucose["inchi_key"] is None and glucose["iupac_name"] is None
    assert compounds.filter(pl.col("pubchem_cid") == 1)["smiles"].item() is None


@pytest.mark.parametrize("chunk_bytes", [64, 256, 1 << 20])
def test_synonyms(paths, chunk_bytes):
    synonyms = collect(rows(paths, chunk_bytes)[SYNONYMS]())
    by_cid = {
        cid: sorted(zip(group["synonym"], group["is_title"], strict=True))
        for (cid,), group in synonyms.group_by("pubchem_cid")
    }
    # The title repeated as a synonym keeps only its title row.
    assert by_cid[2244] == [
        ("2-acetoxybenzoic acid", False),
        ("acetylsalicylic acid", False),
        ("aspirin", True),
    ]
    # Blank synonyms are dropped.
    assert by_cid[2519] == [("caffeine", True), ("guaranine", False)]
    # Titles without synonyms, and synonyms without a title, are both kept.
    assert by_cid[9999] == [("no synonyms", True)]
    assert by_cid[3000] == [("untitled synonym", False)]
    assert synonyms.filter(pl.col("synonym") == "aspirin")["synonym_original"].item() == "Aspirin"
    assert synonyms.select("pubchem_cid", "synonym").is_duplicated().sum() == 0


def snapshots(db, table):
    return sorted(db.open_table(table).tags.list())


def test_write_tags_and_prunes(tmp_path, paths):
    db = lancedb.connect(str(tmp_path / "db"))
    for release in ["2026-10-01", "2026-11-01", "2026-12-01"]:
        build.write(db, release, rows(paths), keep=2, log=lambda *_: None)

    assert build.current_snapshot(db) == "pubchem-2026-12-01"
    for table in (COMPOUNDS, SYNONYMS):
        assert snapshots(db, table) == ["pubchem-2026-11-01", "pubchem-2026-12-01"]
        metadata = db.open_table(table).schema.metadata
        assert metadata[b"pubchem_release"] == b"2026-12-01"

    # A kept snapshot can still be checked out; the pruned one is gone.
    synonyms = db.open_table(SYNONYMS)
    synonyms.checkout("pubchem-2026-11-01")
    assert synonyms.schema.metadata[b"snapshot"] == b"pubchem-2026-11-01"
    hits = synonyms.search().where("synonym = 'aspirin'").to_list()
    assert [(h["pubchem_cid"], h["is_title"]) for h in hits] == [(2244, True)]
    assert len(db.open_table(SYNONYMS).list_versions()) == 2

    compounds = db.open_table(COMPOUNDS)
    indexed = {tuple(i.columns) for i in compounds.list_indices()}
    assert indexed == {("pubchem_cid",), ("inchi_key",)}
    hit = compounds.search().where("inchi_key = 'RYYVLZVUVIJVGH-UHFFFAOYSA-N'").to_list()
    assert hit[0]["pubchem_cid"] == 2519


def test_release_is_the_newest_file_date(monkeypatch):
    dates = {
        "CID-Title.gz": "2026-12-14T13:05:00+00:00",
        "CID-SMILES.gz": "2026-12-15T01:00:00+00:00",
    }
    monkeypatch.setattr(pubchem, "last_modified", dates.__getitem__)
    assert pubchem.release((pubchem.TITLES, pubchem.SMILES)) == "2026-12-15"
