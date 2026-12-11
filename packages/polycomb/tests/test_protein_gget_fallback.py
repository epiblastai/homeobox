import sys
from types import SimpleNamespace

import pandas as pd

from polycomb import proteins
from polycomb.ensembl import EnsemblGeneMatch
from polycomb.metadata_table import configure_reference_db
from polycomb.proteins import resolve_proteins


def test_resolve_proteins_uses_gget_info_ensembl_id_fallback(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))

    def fake_info(*args, **kwargs):
        assert args == ("ENSG00000141510",)
        assert kwargs["verbose"] is False
        return pd.DataFrame(
            [
                {
                    "ensembl_id": "ENSG00000141510.21",
                    "uniprot_id": "P04637",
                    "primary_gene_name": "TP53",
                    "ensembl_gene_name": "TP53",
                    "protein_names": "Cellular tumor antigen p53",
                    "species": "homo_sapiens",
                    "object_type": "Gene",
                    "biotype": "protein_coding",
                }
            ],
            index=["ENSG00000141510"],
        )

    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(info=fake_info))

    report = resolve_proteins(["ENSG00000141510"], organism="human")

    assert report.resolved == 1
    result = report.results[0]
    assert result.input_value == "ENSG00000141510"
    assert result.resolved_value == "P04637"
    assert result.uniprot_id == "P04637"
    assert result.gene_name == "TP53"
    assert result.protein_name == "Cellular tumor antigen p53"
    assert result.organism == "human"
    assert result.source == "gget_info"
    assert result.confidence == 1.0


def test_resolve_proteins_uses_ensembl_symbol_then_info_fallback(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))

    def fake_search(symbol, species):
        assert (symbol, species) == ("TP53", "homo_sapiens")
        return [EnsemblGeneMatch("ENSG00000141510", "TP53", "protein_coding")], "name"

    def fake_info(*args, **kwargs):
        assert args == ("ENSG00000141510",)
        return pd.DataFrame(
            [
                {
                    "uniprot_id": "P04637",
                    "primary_gene_name": "TP53",
                    "protein_names": "Cellular tumor antigen p53",
                    "species": "homo_sapiens",
                }
            ],
            index=["ENSG00000141510"],
        )

    monkeypatch.setattr(proteins, "search_gene_symbol", fake_search)
    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(info=fake_info))

    report = resolve_proteins(["TP53"], organism="human")

    assert report.resolved == 1
    result = report.results[0]
    assert result.input_value == "TP53"
    assert result.resolved_value == "P04637"
    assert result.uniprot_id == "P04637"
    assert result.gene_name == "TP53"
    assert result.protein_name == "Cellular tumor antigen p53"
    assert result.source == "ensembl_symbol_info"
    assert result.confidence == 1.0


def test_resolve_proteins_uses_ensembl_synonym_then_info_fallback(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))

    def fake_search(symbol, species):
        assert symbol == "p53"
        return [EnsemblGeneMatch("ENSG00000141510", "TP53", "protein_coding", ["P53"])], "synonym"

    def fake_info(*args, **kwargs):
        assert args == ("ENSG00000141510",)
        return pd.DataFrame(
            [
                {
                    "uniprot_id": "P04637",
                    "primary_gene_name": "TP53",
                    "protein_names": "Cellular tumor antigen p53",
                    "species": "homo_sapiens",
                }
            ],
            index=["ENSG00000141510"],
        )

    monkeypatch.setattr(proteins, "search_gene_symbol", fake_search)
    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(info=fake_info))

    report = resolve_proteins(["p53"], organism="human")

    assert report.resolved == 1
    result = report.results[0]
    assert result.resolved_value == "P04637"
    assert result.gene_name == "TP53"
    assert result.source == "ensembl_symbol_synonym_info"
    assert result.confidence == 0.9
