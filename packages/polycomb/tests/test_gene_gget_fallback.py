import sys
from types import SimpleNamespace

import pandas as pd

from polycomb import genes
from polycomb.ensembl import EnsemblGeneMatch
from polycomb.genes import resolve_genes
from polycomb.metadata_table import configure_reference_db


def test_resolve_genes_uses_ensembl_exact_symbol_fallback(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))

    def fake_search(symbol, species):
        assert (symbol, species) == ("TP53", "homo_sapiens")
        return [
            EnsemblGeneMatch("ENSG00000141510", "TP53", "protein_coding"),
            EnsemblGeneMatch("ENSG00000999999", "TP53", "lncRNA"),
        ], "name"

    monkeypatch.setattr(genes, "search_gene_symbol", fake_search)

    report = resolve_genes(["TP53"], organism="human", input_type="symbol")

    assert report.resolved == 1
    result = report.results[0]
    assert result.resolved_value == "ENSG00000141510"
    assert result.ensembl_gene_id == "ENSG00000141510"
    assert result.symbol == "TP53"
    assert result.alternatives == ["ENSG00000999999"]
    assert result.source == "ensembl_symbol"
    assert result.confidence == 1.0


def test_resolve_genes_uses_ensembl_exact_synonym_fallback(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))

    def fake_search(symbol, species):
        assert symbol == "IL-6"
        return [EnsemblGeneMatch("ENSG00000136244", "IL6", "protein_coding", ["IL-6"])], "synonym"

    monkeypatch.setattr(genes, "search_gene_symbol", fake_search)

    report = resolve_genes(["IL-6"], organism="homo_sapiens", input_type="symbol")

    assert report.resolved == 1
    result = report.results[0]
    assert result.resolved_value == "ENSG00000136244"
    assert result.symbol == "IL6"
    assert result.source == "ensembl_symbol_synonym"
    assert result.confidence == 0.9


def test_resolve_genes_ensembl_symbol_fallback_no_match(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))
    monkeypatch.setattr(genes, "search_gene_symbol", lambda symbol, species: ([], None))

    report = resolve_genes(["5'-nucleotidase"], organism="human", input_type="symbol")

    assert report.resolved == 0


def test_resolve_genes_uses_gget_info_ensembl_id_fallback(tmp_path, monkeypatch) -> None:
    configure_reference_db(str(tmp_path / "missing_reference_db"))

    def fake_info(*args, **kwargs):
        assert args == ("ENSG00000141510.18",)
        return pd.DataFrame(
            [
                {
                    "ensembl_id": "ENSG00000141510.21",
                    "primary_gene_name": "TP53",
                    "ensembl_gene_name": "TP53",
                    "ncbi_gene_id": "7157",
                    "species": "homo_sapiens",
                    "assembly_name": "GRCh38",
                    "biotype": "protein_coding",
                    "object_type": "Gene",
                }
            ],
            index=["ENSG00000141510"],
        )

    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(info=fake_info))

    report = resolve_genes(["ENSG00000141510.18"], input_type="ensembl_id")

    assert report.resolved == 1
    result = report.results[0]
    assert result.resolved_value == "ENSG00000141510"
    assert result.ensembl_gene_id == "ENSG00000141510"
    assert result.symbol == "TP53"
    assert result.ncbi_gene_id == 7157
    assert result.source == "gget_info"
