"""resolve_ontology_terms and the hierarchy helpers, against a fake OLS."""

import pytest

from polycomb import ontologies
from polycomb.ols import OLSRelease, OLSTerm, get_ols_ontology
from polycomb.ontologies import (
    get_ontology_ancestors,
    get_ontology_descendants,
    get_ontology_siblings,
    get_ontology_term_id,
    resolve_ontology_terms,
)


def term(obo_id, label, synonyms=(), defining=True, obsolete=False):
    prefix = obo_id.split(":")[0]
    return OLSTerm(
        obo_id=obo_id,
        label=label,
        iri=f"http://purl.obolibrary.org/obo/{obo_id.replace(':', '_')}",
        ontology_prefix=prefix,
        ontology_name=prefix.lower(),
        synonyms=list(synonyms),
        is_obsolete=obsolete,
        is_defining_ontology=defining,
    )


@pytest.fixture
def ols(monkeypatch):
    """A fake OLS: ``ols.hits[query]`` is what a search returns; calls are recorded."""

    class FakeOLS:
        def __init__(self):
            self.hits: dict[str, list[OLSTerm]] = {}
            self.terms: dict[str, OLSTerm] = {}
            self.searches: list[tuple[str, dict]] = []
            self.release: OLSRelease | None = None
            self.release_requests: list[str] = []

        def search_ols(self, query, **kwargs):
            self.searches.append((query, kwargs))
            return self.hits.get(query, [])

        def get_ols_term(self, curie):
            return self.terms.get(curie)

        def get_ols_release(self, ontology_id):
            self.release_requests.append(ontology_id)
            return self.release

    fake = FakeOLS()
    monkeypatch.setattr(ontologies, "get_ols_release", fake.get_ols_release)
    monkeypatch.setattr(ontologies, "search_ols", fake.search_ols)
    monkeypatch.setattr(ontologies, "get_ols_term", fake.get_ols_term)
    return fake


def test_exact_label_match(ols):
    ols.hits["T cell"] = [term("CL:0000084", "T cell", ["T lymphocyte"])]

    result = resolve_ontology_terms(["T cell"], "CL").results[0]

    assert ols.searches == [("T cell", {"ontology": "cl", "exact": True, "rows": 10})]
    assert (result.resolved_value, result.ontology_term_id) == ("T cell", "CL:0000084")
    assert (result.source, result.confidence, result.ontology_name) == ("ols", 1.0, "CL")


def test_synonym_match(ols):
    ols.hits["human"] = [term("NCBITaxon:9606", "Homo sapiens", ["human"])]

    result = resolve_ontology_terms(["human"], "NCBITaxon").results[0]

    assert (result.resolved_value, result.ontology_term_id) == ("Homo sapiens", "NCBITaxon:9606")
    assert (result.source, result.confidence) == ("ols_synonym", 0.9)


def test_a_label_match_beats_an_earlier_synonym_match(ols):
    ols.hits["mouse"] = [
        term("NCBITaxon:10088", "Mus <genus>", ["mouse"]),
        term("NCBITaxon:10090", "mouse"),
    ]
    result = resolve_ontology_terms(["mouse"], "NCBITaxon").results[0]
    assert (result.ontology_term_id, result.source) == ("NCBITaxon:10090", "ols")


def test_terms_the_ontology_imports_or_obsoletes_are_skipped(ols):
    ols.hits["female"] = [
        term("UBERON:0003100", "female organism", ["female"], defining=False),
        term("PATO:0000001", "female", obsolete=True),
        term("PATO:0000383", "female"),
    ]
    result = resolve_ontology_terms(["female"], "PATO").results[0]
    assert result.ontology_term_id == "PATO:0000383"


def test_without_the_defining_flag_the_prefix_decides(ols):
    ols.hits["lung"] = [
        term("UBERON:0002048", "lung", defining=None),
        term("EFO:0000001", "lung", defining=None),
    ]
    assert resolve_ontology_terms(["lung"], "EFO").results[0].ontology_term_id == "EFO:0000001"


def test_ontology_names_ignore_case(ols):
    ols.hits["adult stage"] = [term("HsapDv:0000258", "adult stage")]
    result = resolve_ontology_terms(["adult stage"], "HSAPDV").results[0]
    assert ols.searches[0][1]["ontology"] == "hsapdv"
    assert (result.ontology_term_id, result.ontology_name) == ("HsapDv:0000258", "HsapDv")


def test_unknown_ontology_raises(ols):
    with pytest.raises(ValueError, match="Unknown ontology"):
        resolve_ontology_terms(["x"], "not_an_ontology")


def test_curie_of_the_ontology_is_looked_up(ols):
    ols.terms["UBERON:0000948"] = term("UBERON:0000948", "heart")

    result = resolve_ontology_terms([" UBERON:0000948"], "UBERON").results[0]

    assert ols.searches == []
    assert (result.input_value, result.resolved_value) == (" UBERON:0000948", "heart")
    assert (result.source, result.confidence) == ("ols_curie", 1.0)


def test_curie_of_another_ontology_is_searched_as_text(ols):
    ols.terms["CL:0000084"] = term("CL:0000084", "T cell")
    result = resolve_ontology_terms(["CL:0000084"], "UBERON").results[0]
    assert ols.searches[0][0] == "CL:0000084"
    assert result.resolved_value is None


def test_misses_and_errors_are_unresolved(ols, monkeypatch):
    report = resolve_ontology_terms(["no such term"], "CL")
    assert (report.resolved, report.results[0].source) == (0, "none")
    assert report.results[0].ontology_name == "CL"

    def broken(*args, **kwargs):
        raise ConnectionError("OLS is down")

    monkeypatch.setattr(ontologies, "search_ols", broken)
    assert resolve_ontology_terms(["T cell"], "CL").resolved == 0


def test_values_differing_only_in_case_share_one_search(ols):
    ols.hits["T cell"] = [term("CL:0000084", "T cell")]
    report = resolve_ontology_terms(["T cell", "t cell", "T cell"], "CL")
    assert len(ols.searches) == 1
    assert [r.ontology_term_id for r in report.results] == ["CL:0000084"] * 3
    assert report.tool == "resolve_ontology_terms"


CL_RELEASE = OLSRelease(
    version="2026-11-13",
    version_iri="http://purl.obolibrary.org/obo/cl/releases/2026-11-13/cl.owl",
    loaded="2026-12-15T00:08:19",
)


def test_every_result_records_the_release_fetched_once(ols):
    ols.release = CL_RELEASE
    ols.hits["T cell"] = [term("CL:0000084", "T cell")]
    ols.terms["CL:0000540"] = term("CL:0000540", "neuron")

    report = resolve_ontology_terms(["T cell", "CL:0000540", "no such term"], "cl")

    assert ols.release_requests == ["cl"]
    assert [(r.ontology_release, r.ontology_release_iri) for r in report.results] == [
        (CL_RELEASE.version, CL_RELEASE.version_iri)
    ] * 3


def test_release_is_none_when_ols_cannot_report_it(ols, monkeypatch):
    ols.hits["T cell"] = [term("CL:0000084", "T cell")]

    def broken(ontology_id):
        raise ConnectionError("OLS is down")

    monkeypatch.setattr(ontologies, "get_ols_release", broken)
    result = resolve_ontology_terms(["T cell"], "CL").results[0]
    assert result.ontology_term_id == "CL:0000084"
    assert (result.ontology_release, result.ontology_release_iri) == (None, None)


def test_no_values_means_no_requests(ols):
    assert resolve_ontology_terms([], "CL").total == 0
    assert ols.release_requests == [] and ols.searches == []


def test_get_ontology_term_id(ols):
    ols.hits["liver"] = [term("UBERON:0002107", "liver")]
    assert get_ontology_term_id("liver", "UBERON") == "UBERON:0002107"


def test_get_ols_ontology_takes_ids_and_prefixes():
    assert get_ols_ontology("ncbitaxon").prefix == "NCBITaxon"
    assert get_ols_ontology("NCBITaxon").ontology_id == "ncbitaxon"
    # A prefix that differs from the OLS id.
    assert get_ols_ontology("IDO-COVID-19").ontology_id == "idocovid19"
    # An OLS id wins over another ontology's identical prefix (dpo uses FBcv).
    assert get_ols_ontology("FBcv").ontology_id == "fbcv"


# ---------------------------------------------------------------------------
# Hierarchy
# ---------------------------------------------------------------------------

#        A
#       / \
#      B   C
#     / \
#    D   E
PARENTS = {"X:D": ["X:B"], "X:E": ["X:B"], "X:B": ["X:A"], "X:C": ["X:A"], "X:A": []}


@pytest.fixture
def hierarchy(ols, monkeypatch):
    children: dict[str, list[str]] = {}
    for child, parents in PARENTS.items():
        for parent in parents:
            children.setdefault(parent, []).append(child)
    for curie in PARENTS:
        ols.terms[curie] = term(curie, curie[2:].lower())

    def relatives(edges):
        return lambda curie: [ols.terms[c] for c in edges.get(curie, [])]

    monkeypatch.setattr(ontologies, "get_ols_parents", relatives(PARENTS))
    monkeypatch.setattr(ontologies, "get_ols_children", relatives(children))


def test_ancestors_closest_first(hierarchy):
    assert get_ontology_ancestors("X:D") == [("X:B", "b"), ("X:A", "a")]
    assert get_ontology_ancestors("X:D", max_depth=1) == [("X:B", "b")]
    assert get_ontology_ancestors("X:A") == []


def test_descendants_closest_first(hierarchy):
    assert get_ontology_descendants("X:A") == [
        ("X:B", "b"),
        ("X:C", "c"),
        ("X:D", "d"),
        ("X:E", "e"),
    ]
    assert get_ontology_descendants("X:A", max_depth=1) == [("X:B", "b"), ("X:C", "c")]


def test_siblings(hierarchy):
    assert get_ontology_siblings("X:D") == [("X:E", "e")]
    assert get_ontology_siblings("X:A") == []


def test_unknown_terms_raise(hierarchy):
    for fn in (get_ontology_ancestors, get_ontology_descendants, get_ontology_siblings):
        with pytest.raises(ValueError, match="not found"):
            fn("X:NOPE")
