"""polycomb's built-in cell line backend against the Cellosaurus tables."""

import pytest

from build_apps.cellosaurus import build, tables
from polycomb import cellosaurus_tables
from polycomb.ontologies import OntologyEntity, resolve_cell_lines, resolve_ontology_terms
from tests.build_apps.cellosaurus_fixtures import ENTRIES, write_file


def resolve(value, **options):
    return resolve_cell_lines([value], **options).results[0]


def test_reader_matches_the_build():
    assert cellosaurus_tables.CELL_LINES == tables.CELL_LINES
    assert cellosaurus_tables.SYNONYMS == tables.SYNONYMS
    assert cellosaurus_tables.SYNONYM_KINDS == tables.SYNONYM_KINDS
    assert cellosaurus_tables.DEFAULT_URI == f"hf://datasets/{build.HF_REPO}"


@pytest.mark.parametrize("name", ["HEK-293T", "Ba/F3", "MCF_7", " He La ", "Café-1", ""])
def test_normalize_matches_the_build(name):
    assert cellosaurus_tables.normalize(name) == tables.normalize(name)


def test_by_name(cellosaurus_db):
    r = resolve(" hela ")
    assert (r.resolved_value, r.cellosaurus_id, r.confidence) == ("HeLa", "CVCL_0030", 1.0)
    assert (r.source, r.alternatives) == ("cellosaurus_tables:name", [])
    assert (r.species, r.sex, r.category) == ("Homo sapiens", "Female", "Cancer cell line")
    assert r.disease == "Human papillomavirus-related endocervical adenocarcinoma"
    assert (r.problematic, r.cellosaurus_release) == (None, "57.0")


@pytest.mark.parametrize(
    ("value", "cellosaurus_id", "confidence", "source"),
    [
        ("CVCL_0030", "CVCL_0030", 1.0, "cellosaurus_tables:accession"),
        ("HeLa-CCL2", "CVCL_0030", 0.9, "cellosaurus_tables:synonym"),
        ("cvcl_a596", "CVCL_0030", 0.9, "cellosaurus_tables:secondary_accession"),
        ("HeLa CCL2", "CVCL_0030", 0.8, "cellosaurus_tables:normalized_synonym"),
        ("#16 15", "CVCL_KA96", 0.8, "cellosaurus_tables:normalized_name"),
    ],
)
def test_match_kinds(cellosaurus_db, value, cellosaurus_id, confidence, source):
    r = resolve(value)
    assert (r.cellosaurus_id, r.confidence, r.source) == (cellosaurus_id, confidence, source)


def test_an_exact_match_beats_a_normalized_one(cellosaurus_db):
    # "He La" matches HeLa's name and KB's synonym "He-La" only when normalized:
    # the name is the better match.
    r = resolve("He La")
    assert (r.cellosaurus_id, r.confidence, r.alternatives) == ("CVCL_0030", 0.8, ["CVCL_0372"])


def test_a_tie_prefers_the_lowest_accession(cellosaurus_db):
    r = resolve("He-La")  # a synonym of both HeLa and KB
    assert (r.cellosaurus_id, r.confidence, r.alternatives) == ("CVCL_0030", 0.7, ["CVCL_0372"])
    report = resolve_cell_lines(["He-La", "HeLa"])
    assert (report.resolved, report.ambiguous) == (2, 1)


def test_problematic_lines_are_flagged(cellosaurus_db):
    r = resolve("KB-3-1")
    assert (r.resolved_value, r.confidence) == ("KB", 0.9)
    assert r.problematic == "Contaminated. Shown to be a HeLa derivative."


@pytest.mark.parametrize("value", ["not a cell line", "", "  ", "---"])
def test_misses(cellosaurus_db, value):
    r = resolve(value)
    assert (r.resolved_value, r.cellosaurus_id, r.confidence, r.source) == (None, None, 0.0, "none")
    assert r.cellosaurus_release == "57.0"


def test_duplicates_resolve_once(cellosaurus_db):
    report = resolve_cell_lines(["HeLa", "hela", "KB"])
    assert [r.cellosaurus_id for r in report.results] == ["CVCL_0030", "CVCL_0030", "CVCL_0372"]


def test_snapshot_pins_a_build(tmp_path, cellosaurus_db):
    without_kb = ENTRIES[: ENTRIES.index("ID   KB")]
    release, tables_, meta = build.build(write_file(tmp_path / "next.txt", "58.0", without_kb))
    build.write(build.connect(cellosaurus_db), release, tables_, meta, log=lambda *_: None)

    latest = resolve("KB")
    assert (latest.cellosaurus_id, latest.cellosaurus_release) == (None, "58.0")
    pinned = resolve("KB", snapshot="cellosaurus-57.0")
    assert (pinned.cellosaurus_id, pinned.cellosaurus_release) == ("CVCL_0372", "57.0")
    assert pinned.problematic is not None


def test_resolve_ontology_terms_passes_the_snapshot(cellosaurus_db):
    report = resolve_ontology_terms(["HeLa"], OntologyEntity.CELL_LINE, snapshot="cellosaurus-57.0")
    assert (report.tool, report.results[0].cellosaurus_id) == ("resolve_cell_lines", "CVCL_0030")


def test_unknown_options_are_refused(cellosaurus_db):
    with pytest.raises(TypeError):
        resolve_cell_lines(["HeLa"], fuzzy=True)
