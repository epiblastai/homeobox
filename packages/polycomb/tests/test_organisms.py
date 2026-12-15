import pytest

from polycomb import ensembl_tables
from polycomb.genes import _scientific_name_for_organism
from polycomb.guide_rna import _blat_params
from polycomb.organisms import organism_name


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("NCBITaxon:9606", "human"),
        ("ncbitaxon:10090", "mouse"),
        (" NCBITaxon:9606 ", "human"),
        ("NCBITaxon:7955", "NCBITaxon:7955"),
        ("human", "human"),
        ("Danio rerio", "Danio rerio"),
    ],
)
def test_organism_name(value: str, expected: str) -> None:
    assert organism_name(value) == expected


def test_resolvers_accept_human_and_mouse_taxon_curies() -> None:
    assert ensembl_tables.scientific_name("NCBITaxon:9606") == "homo_sapiens"
    assert ensembl_tables.scientific_name("NCBITaxon:10090") == "mus_musculus"
    assert ensembl_tables.scientific_name("NCBITaxon:7955") is None
    assert _scientific_name_for_organism("NCBITaxon:10090") == "mus_musculus"
    assert _blat_params("NCBITaxon:9606") == _blat_params("human")
