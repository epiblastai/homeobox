"""UniProt accession routing for organisms without Ensembl tables.

gget has no lookup by accession, so these organisms leave accessions
unresolved. Routing still matters: an accession sent down the name lane would
be searched as a gene symbol, so it is detected and kept out of gget.
"""

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from polycomb.metadata_table import configure_reference_db
from polycomb.proteins import _gget_resolve_proteins as resolve_proteins
from polycomb.proteins import _is_uniprot_accession


@pytest.fixture
def gget_calls(tmp_path, monkeypatch):
    """A fake gget that resolves the symbol MKI67 and records every query."""
    configure_reference_db(str(tmp_path / "missing_reference_db"))
    calls = []

    def fake_search(query, **kwargs):
        calls.append(query)
        if query.lower() != "mki67":
            return pd.DataFrame()
        return pd.DataFrame(
            [
                {
                    "ensembl_id": "ENSG00000148773",
                    "gene_name": "MKI67",
                    "biotype": "protein_coding",
                    "synonym": [],
                }
            ]
        )

    def fake_info(ensembl_id, **kwargs):
        return pd.DataFrame([{"uniprot_id": "P46013", "primary_gene_name": "MKI67"}])

    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(search=fake_search, info=fake_info))
    return calls


@pytest.mark.parametrize(
    "value",
    ["P46013", "P04637", "Q9Y6K9", "A0A024R161", "p46013", "P46013-2"],
)
def test_accession_shapes_are_detected(value) -> None:
    assert _is_uniprot_accession(value)


@pytest.mark.parametrize(
    "value",
    # Gene symbols and protein names must never be mistaken for accessions, or
    # auto-routing would send them to a lane that cannot resolve them.
    ["MKI67", "TP53", "p53", "S100A1", "CD44", "Ki-67", "", "ENSG00000141510"],
)
def test_non_accessions_are_not_detected(value) -> None:
    assert not _is_uniprot_accession(value)


def test_accessions_are_unresolved_without_asking_gget(gget_calls) -> None:
    report = resolve_proteins(["P46013", "P46013-2"], organism="human")

    assert report.resolved == 0
    assert [r.input_value for r in report.results] == ["P46013", "P46013-2"]
    assert all(r.source == "none" for r in report.results)
    assert gget_calls == []


def test_mixed_batch_routes_per_value_and_preserves_order(gget_calls) -> None:
    values = ["P46013", "MKI67", "P04637"]
    report = resolve_proteins(values, organism="human")

    assert [r.input_value for r in report.results] == values
    assert [r.resolved_value for r in report.results] == [None, "P46013", None]
    assert report.resolved == 1
    assert gget_calls == ["MKI67"]


def test_input_type_accession_skips_gget(gget_calls) -> None:
    report = resolve_proteins(["MKI67"], organism="human", input_type="accession")

    assert report.resolved == 0
    assert gget_calls == []


def test_input_type_name_sends_accessions_to_gget(gget_calls) -> None:
    report = resolve_proteins(["P46013"], organism="human", input_type="name")

    assert report.resolved == 0
    assert gget_calls == ["P46013"]


def test_unknown_organism_is_unresolved(gget_calls) -> None:
    report = resolve_proteins(["MKI67"], organism="martian")

    assert report.resolved == 0
    assert gget_calls == []


def test_empty_input_returns_an_empty_report(gget_calls) -> None:
    report = resolve_proteins([], organism="human")

    assert report.total == 0
    assert report.results == []
