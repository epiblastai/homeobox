import pytest

from polycomb.registry import (
    CROSSREF_BINDINGS,
    RESOLVER_TOOLS,
    CrossReferenceDbRegistry,
    crossref_binding,
    ontology_binding,
    parse_crossref,
    parse_ontology,
)


def test_cross_reference_db_registry_values() -> None:
    assert {db.value for db in CrossReferenceDbRegistry} == {
        "ENSEMBL",
        "Ensembl BioMart",
        "GENCODE",
        "NCBI Gene",
        "NCBI Taxonomy",
        "UniProt",
        "PubChem",
        "Cellosaurus",
        "DOI",
        "PubMed",
        "GenBank",
        "RefSeq",
        "InChI",
        "ChEMBL",
    }


def test_every_registry_member_has_binding() -> None:
    assert set(CrossReferenceDbRegistry) == set(CROSSREF_BINDINGS)


def test_single_mode_bindings_use_registered_tools() -> None:
    for binding in CROSSREF_BINDINGS.values():
        if binding.mode == "single":
            assert binding.tool in RESOLVER_TOOLS


def test_ontology_binding_searches_the_named_ontology() -> None:
    binding = ontology_binding(parse_ontology("HSAPDV"))
    assert binding.tool == "resolve_ontology_terms"
    assert binding.tool in RESOLVER_TOOLS
    assert binding.resolution_field == "ontology_term_id"
    assert binding.resolver_kwargs == {"ontology": "hsapdv"}
    assert binding.mode == "single"


def test_crossref_binding_ensembl() -> None:
    binding = crossref_binding(CrossReferenceDbRegistry.ENSEMBL)
    assert binding.tool == "resolve_genes"
    assert binding.resolution_field == "ensembl_gene_id"
    assert binding.resolver_kwargs == {"input_type": "ensembl_id"}


def test_crossref_binding_cellosaurus_writes_the_accession() -> None:
    binding = crossref_binding(CrossReferenceDbRegistry.CELLOSAURUS)
    assert binding.tool == "resolve_cell_lines"
    assert binding.resolution_field == "cellosaurus_id"


def test_crossref_binding_doi_is_none() -> None:
    assert crossref_binding(CrossReferenceDbRegistry.DOI).mode == "none"


def test_parse_ontology_accepts_any_ols_ontology_in_any_case() -> None:
    assert parse_ontology("CL").ontology_id == "cl"
    assert parse_ontology("NCBITAXON").prefix == "NCBITaxon"
    assert parse_ontology("pato").label == "PATO"


def test_parse_crossref_round_trip() -> None:
    assert parse_crossref("PubChem") is CrossReferenceDbRegistry.PUBCHEM


def test_parse_ontology_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown ontology"):
        parse_ontology("not_an_ontology")


def test_parse_crossref_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown cross-reference database"):
        parse_crossref("not_a_database")
