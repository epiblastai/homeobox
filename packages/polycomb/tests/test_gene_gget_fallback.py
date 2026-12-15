import sys
from types import SimpleNamespace

import pandas as pd
import requests

from polycomb import genes

# The gget path, which serves organisms without Ensembl tables.
from polycomb.genes import _gget_resolve_genes as resolve_genes
from polycomb.genes import _scientific_name_for_organism, detect_organism_from_ensembl_ids


def test_resolve_genes_uses_gget_search_exact_symbol_fallback(tmp_path, monkeypatch) -> None:

    def fake_search(*args, **kwargs):
        assert args == ("TP53",)
        assert kwargs["species"] == "homo_sapiens"
        return pd.DataFrame(
            [
                {
                    "ensembl_id": "ENSG00000002822",
                    "gene_name": "MAD1L1",
                    "biotype": "protein_coding",
                    "synonym": ["TP53I9"],
                },
                {
                    "ensembl_id": "ENSG00000141510",
                    "gene_name": "TP53",
                    "biotype": "protein_coding",
                    "synonym": ["P53"],
                },
                {
                    "ensembl_id": "LRG_321",
                    "gene_name": "TP53",
                    "biotype": "LRG_gene",
                    "synonym": ["P53"],
                },
            ]
        )

    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(search=fake_search))

    report = resolve_genes(["TP53"], organism="human", input_type="symbol")

    assert report.resolved == 1
    result = report.results[0]
    assert result.resolved_value == "ENSG00000141510"
    assert result.ensembl_gene_id == "ENSG00000141510"
    assert result.symbol == "TP53"
    assert result.source == "gget_search"
    assert result.confidence == 1.0


def test_resolve_genes_uses_gget_search_exact_synonym_fallback(tmp_path, monkeypatch) -> None:

    def fake_search(*args, **kwargs):
        assert args == ("IL-6",)
        return pd.DataFrame(
            [
                {
                    "ensembl_id": "ENSG00000136244",
                    "gene_name": "IL6",
                    "biotype": "protein_coding",
                    "synonym": ["IL-6"],
                }
            ]
        )

    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(search=fake_search))

    report = resolve_genes(["IL-6"], organism="homo_sapiens", input_type="symbol")

    assert report.resolved == 1
    result = report.results[0]
    assert result.resolved_value == "ENSG00000136244"
    assert result.symbol == "IL6"
    assert result.source == "gget_search_synonym"
    assert result.confidence == 0.9


def test_resolve_genes_uses_gget_info_ensembl_id_fallback(tmp_path, monkeypatch) -> None:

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


def test_organism_names_reach_gget_as_ensembl_species_names(monkeypatch) -> None:
    """Common names and scientific names both reach gget as Ensembl species names."""
    species = []

    def fake_search(*args, **kwargs):
        species.append(kwargs["species"])
        return pd.DataFrame()

    monkeypatch.setitem(sys.modules, "gget", SimpleNamespace(search=fake_search))

    resolve_genes(["sox2"], organism="Danio rerio", input_type="symbol")
    resolve_genes(["sox2"], organism="danio_rerio", input_type="symbol")
    resolve_genes(["sox2"], organism="zebrafish", input_type="symbol")
    report = resolve_genes(["sox2"], organism="martian", input_type="symbol")

    assert species == ["danio_rerio", "danio_rerio", "danio_rerio"]
    assert report.results[0].source == "none"
    assert report.resolved == 0


def test_shared_organism_name_picks_the_reference_genome() -> None:
    assert _scientific_name_for_organism("dog") == "canis_lupus_familiaris"


def test_scientific_name_is_used_as_given_when_ensembl_is_unreachable(monkeypatch) -> None:
    def unreachable():
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(genes, "_fetch_ensembl_species", unreachable)

    assert _scientific_name_for_organism("Danio rerio") == "danio_rerio"
    assert _scientific_name_for_organism("zebrafish") is None
    assert _scientific_name_for_organism("human") == "homo_sapiens"


def test_detect_organism_from_ensembl_ids() -> None:
    ids = ["ENSG00000141510.17", "ENSMUSG00000059552", "ENSGALG00000004032", "TP53"]

    assert detect_organism_from_ensembl_ids(ids) == {
        "ENSG00000141510.17": "human",
        "ENSMUSG00000059552": "mouse",
        "ENSGALG00000004032": "unknown",  # chicken, not human
        "TP53": "unknown",
    }
