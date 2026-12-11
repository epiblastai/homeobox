"""Exact symbol/synonym matching in ``polycomb.ensembl`` against a fake Ensembl REST."""

import pytest

from polycomb import ensembl

XREFS_BY_GENE = {
    "ENSG00000141510": [
        {"dbname": "EntrezGene", "display_id": "TP53", "synonyms": []},
        {"dbname": "HGNC", "display_id": "TP53", "synonyms": ["LFS1", "P53"]},
    ],
    "ENSG00000099953": [{"dbname": "HGNC", "display_id": "MMP11", "synonyms": ["STMY3"]}],
}
LOOKUP = {
    "ENSG00000141510": {"display_name": "TP53", "biotype": "protein_coding"},
    "ENSG00000099953": {"display_name": "MMP11", "biotype": "protein_coding"},
    "ENSG00000275365": {"display_name": "TP53", "biotype": "lncRNA"},
}


@pytest.fixture
def fake_rest(monkeypatch):
    """Fake GET/POST; ``symbol_hits`` maps a raw symbol to its /xrefs/symbol IDs."""
    calls: list[str] = []
    symbol_hits: dict[str, list[str]] = {}

    def fake_get(path):
        calls.append(path)
        if path.startswith("/xrefs/symbol/homo_sapiens/"):
            quoted = path.removeprefix("/xrefs/symbol/homo_sapiens/").split("?")[0]
            for symbol, ids in symbol_hits.items():
                if ensembl.urllib.parse.quote(symbol, safe="") == quoted:
                    return [{"id": i, "type": "gene"} for i in ids]
            return []
        if path.startswith("/xrefs/id/"):
            return XREFS_BY_GENE.get(path.removeprefix("/xrefs/id/"), [])
        raise AssertionError(f"unexpected GET {path}")

    def fake_post(path, payload):
        assert path == "/lookup/id"
        calls.append(f"POST {path} {sorted(payload['ids'])}")
        return {i: LOOKUP.get(i) for i in payload["ids"]}

    monkeypatch.setattr(ensembl, "_get", fake_get)
    monkeypatch.setattr(ensembl, "_post", fake_post)
    return symbol_hits, calls


def test_exact_name_match_prefers_protein_coding(fake_rest) -> None:
    symbol_hits, calls = fake_rest
    symbol_hits["tp53"] = ["ENSG00000275365", "ENSG00000141510", "LRG_321"]

    matches, matched_on = ensembl.search_gene_symbol("tp53", "homo_sapiens")

    assert matched_on == "name"
    assert [m.ensembl_id for m in matches] == ["ENSG00000141510", "ENSG00000275365"]
    # LRG IDs are dropped before the batch lookup; no synonym fetch on a name hit.
    assert calls[1] == "POST /lookup/id ['ENSG00000141510', 'ENSG00000275365']"
    assert not any(c.startswith("/xrefs/id/") for c in calls)


def test_synonym_match_uses_display_xref_synonyms(fake_rest) -> None:
    symbol_hits, _ = fake_rest
    symbol_hits["P53"] = ["ENSG00000141510"]

    matches, matched_on = ensembl.search_gene_symbol("P53", "homo_sapiens")

    assert matched_on == "synonym"
    assert [m.ensembl_id for m in matches] == ["ENSG00000141510"]
    assert matches[0].gene_name == "TP53"


def test_unrelated_xref_hits_are_rejected(fake_rest) -> None:
    # /xrefs/symbol matches any external reference, e.g. an Entrez ID.
    symbol_hits, _ = fake_rest
    symbol_hits["7157"] = ["ENSG00000141510", "ENSG00000099953"]

    assert ensembl.search_gene_symbol("7157", "homo_sapiens") == ([], None)


def test_apostrophe_is_url_quoted_not_interpolated(fake_rest) -> None:
    symbol_hits, calls = fake_rest
    symbol_hits["5'-nucleotidase"] = []

    assert ensembl.search_gene_symbol("5'-nucleotidase", "homo_sapiens") == ([], None)
    assert calls == ["/xrefs/symbol/homo_sapiens/5%27-nucleotidase?object_type=gene"]


@pytest.mark.parametrize("status", [400, 404])
def test_unparseable_symbol_means_no_match(monkeypatch, status) -> None:
    class Resp:
        status_code = status

    monkeypatch.setattr(ensembl.requests, "get", lambda *a, **k: Resp())

    assert ensembl.search_gene_symbol("a/b", "homo_sapiens") == ([], None)
