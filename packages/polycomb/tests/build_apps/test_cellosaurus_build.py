import lancedb
import pytest

from build_apps.cellosaurus import build, cellosaurus
from build_apps.cellosaurus.tables import CELL_LINES, SYNONYMS, normalize
from tests.build_apps.cellosaurus_fixtures import HEADER, write_file


@pytest.fixture
def path(tmp_path):
    return write_file(tmp_path / "cellosaurus.txt")


def test_header_info():
    assert cellosaurus.header_info(HEADER.format(version="57.0")) == ("57.0", "22-October-2026")
    with pytest.raises(ValueError):
        cellosaurus.header_info("no version here")


def test_cell_lines(path):
    cell_lines, _ = cellosaurus.tables(path)
    rows = {r["cellosaurus_id"]: r for r in cell_lines.to_pylist()}
    assert list(rows) == ["CVCL_KA96", "CVCL_0030", "CVCL_0372"]

    hela = rows["CVCL_0030"]
    assert (hela["cell_line_name"], hela["species"], hela["ncbi_taxonomy_ids"]) == (
        "HeLa",
        "Homo sapiens",
        [9606],
    )
    # One disease, named twice (NCIt and Orphanet), keeps both IDs.
    assert hela["disease"] == "Human papillomavirus-related endocervical adenocarcinoma"
    assert hela["disease_ids"] == ["NCIt:C27677", "ORDO:Orphanet_213767"]
    assert (hela["sex"], hela["age"], hela["category"]) == ("Female", "30Y6M", "Cancer cell line")
    assert hela["cell_type_ids"] == ["CL:0000066"]
    assert hela["derived_from_site_ids"] == ["UBERON:0000002"]
    assert hela["cross_references"] == ["ATCC:CCL-2", "GEO:GSM113863"]
    assert hela["problematic"] is None and hela["parent_ids"] == []

    hybrid = rows["CVCL_KA96"]
    assert hybrid["species"] == "Mus musculus; Rattus norvegicus"
    assert hybrid["ncbi_taxonomy_ids"] == [10090, 10116]
    assert (hybrid["disease"], hybrid["sex"], hybrid["age"]) == (None, None, None)
    assert hybrid["parent_ids"] == ["CVCL_4032"]

    kb = rows["CVCL_0372"]
    assert kb["problematic"] == "Contaminated. Shown to be a HeLa derivative."
    assert kb["parent_ids"] == ["CVCL_0030"]


def test_synonyms(path):
    _, synonyms = cellosaurus.tables(path)
    hela = [
        (r["synonym"], r["synonym_original"], r["normalized"], r["kind"])
        for r in synonyms.to_pylist()
        if r["cellosaurus_id"] == "CVCL_0030"
    ]
    # "HELA" repeats the name in other casing: only the name row is kept.
    assert hela == [
        ("hela", "HeLa", "hela", "name"),
        ("cvcl_0030", "CVCL_0030", "cvcl0030", "accession"),
        ("he-la", "He-La", "hela", "synonym"),
        ("hela-ccl2", "HeLa-CCL2", "helaccl2", "synonym"),
        ("cvcl_a596", "CVCL_A596", "cvcla596", "secondary_accession"),
    ]
    # A synonym shared by two cell lines is kept for both.
    shared = [r["cellosaurus_id"] for r in synonyms.to_pylist() if r["synonym"] == "he-la"]
    assert shared == ["CVCL_0030", "CVCL_0372"]


@pytest.mark.parametrize(
    ("name", "normalized"),
    [("HEK-293T", "hek293t"), ("HEK 293T", "hek293t"), ("Ba/F3", "baf3"), ("MCF_7", "mcf7")],
)
def test_normalize(name, normalized):
    assert normalize(name) == normalized


def test_write_tags_each_release(tmp_path, path):
    db = lancedb.connect(str(tmp_path / "db"))
    for version in ["56.0", "57.0"]:
        release, tables, meta = build.build(write_file(path, version))
        build.write(db, release, tables, meta, log=lambda *_: None)

    assert build.current_snapshot(db) == "cellosaurus-57.0"
    for table in (CELL_LINES, SYNONYMS):
        assert sorted(db.open_table(table).tags.list()) == [
            "cellosaurus-56.0",
            "cellosaurus-57.0",
        ]
        metadata = db.open_table(table).schema.metadata
        assert metadata[b"cellosaurus_release"] == b"57.0"
        assert metadata[b"cellosaurus_release_date"] == b"22-October-2026"

    synonyms = db.open_table(SYNONYMS)
    synonyms.checkout("cellosaurus-56.0")
    assert synonyms.schema.metadata[b"snapshot"] == b"cellosaurus-56.0"
    indexed = {tuple(i.columns) for i in db.open_table(SYNONYMS).list_indices()}
    assert indexed == {("synonym",), ("normalized",)}
    hits = db.open_table(SYNONYMS).search().where("normalized = 'hela'").to_list()
    assert sorted(h["cellosaurus_id"] for h in hits) == ["CVCL_0030", "CVCL_0030", "CVCL_0372"]


def test_release_reads_the_file_head(monkeypatch):
    requested = {}

    class Response:
        text = HEADER.format(version="58.0")

    def fake_get(url, **kwargs):
        requested.update(kwargs)
        return Response()

    monkeypatch.setattr(cellosaurus, "get", fake_get)
    assert cellosaurus.release() == "58.0"
    assert requested["headers"]["Range"].startswith("bytes=0-")
