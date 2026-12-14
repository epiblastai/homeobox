"""polycomb's built-in gene and protein backends against the Ensembl reference tables."""

import pytest

from build_apps.ensembl import build, tables
from polycomb import ensembl_tables
from polycomb.genes import resolve_genes
from polycomb.proteins import resolve_proteins
from polycomb.types import ResolutionReport


def resolve_gene(value, **kwargs):
    return resolve_genes([value], **kwargs).results[0]


def resolve_protein(value, **kwargs):
    return resolve_proteins([value], **kwargs).results[0]


def test_reader_matches_the_build():
    assert ensembl_tables.GENE_ALIASES == tables.GENE_ALIASES
    assert ensembl_tables.PROTEIN_ALIASES == tables.PROTEIN_ALIASES
    assert ensembl_tables.PROTEINS == tables.PROTEINS
    assert ensembl_tables.GENE_ALIAS_TIERS == tables.GENE_ALIAS_TIERS
    assert ensembl_tables.PROTEIN_ALIAS_TIERS == tables.PROTEIN_ALIAS_TIERS
    assert ensembl_tables.ORGANISMS == {
        o.scientific_name: o.common_name for o in tables.ORGANISMS.values()
    }


def test_default_uri_is_the_published_dataset(monkeypatch):
    from build_apps.ensembl.build import HF_REPO

    assert ensembl_tables.DEFAULT_URI == f"hf://datasets/{HF_REPO}"


def test_symbol(ensembl_db):
    r = resolve_gene("tp53")
    assert (r.resolved_value, r.symbol, r.ncbi_gene_id) == ("ENSG00000141510", "TP53", 7157)
    assert (r.confidence, r.source, r.alternatives) == (1.0, "ensembl:symbol", [])
    assert (r.organism, r.ensembl_release) == ("human", 116)


def test_unresolved_results_record_the_release(ensembl_db):
    assert resolve_gene("nope").ensembl_release == 116
    assert resolve_protein("nope").uniprot_release == "2026_04"


def test_synonym_prefers_primary_assembly(ensembl_db):
    r = resolve_gene("OCT4", organism="Homo sapiens")
    assert r.resolved_value == "ENSG00000204531"
    # The alternate haplotype's copy is not a rival.
    assert (r.confidence, r.source, r.alternatives) == (0.9, "ensembl:synonym", [])


def test_tie_prefers_protein_coding(ensembl_db):
    r = resolve_gene("SHARED")
    assert r.resolved_value == "ENSG00000000007"
    assert (r.confidence, r.alternatives) == (0.7, ["ENSG00000000006"])


def test_ensembl_ids(ensembl_db):
    assert resolve_gene("ENSG00000141510.17").resolved_value == "ENSG00000141510"
    # An alternate haplotype gene resolves by its own ID.
    assert resolve_gene("ENSG00000233911").resolved_value == "ENSG00000233911"
    assert resolve_gene("ENSG00000141510", input_type="symbol").resolved_value is None
    assert resolve_gene("TP53", input_type="ensembl_id").resolved_value is None


def test_report_counts(ensembl_db):
    report = resolve_genes(["TP53", "SHARED", "nope", ""])
    assert isinstance(report, ResolutionReport)
    assert (report.total, report.resolved, report.unresolved, report.ambiguous) == (4, 2, 2, 1)
    assert [r.input_value for r in report.results] == ["TP53", "SHARED", "nope", ""]


def test_empty_input_needs_no_tables():
    assert resolve_genes([]).total == 0
    assert resolve_proteins([]).total == 0


def test_proteins(ensembl_db):
    r = resolve_protein("TP53")
    assert (r.resolved_value, r.protein_name, r.gene_name) == (
        "P04637",
        "Cellular tumor antigen p53",
        "TP53",
    )
    assert (r.sequence, r.sequence_length, r.confidence) == ("MEEPQ", 5, 1.0)
    assert r.uniprot_release == "2026_04"
    assert resolve_protein("P04637-2").resolved_value == "P04637"
    assert resolve_protein("ENSP00000269305.4").resolved_value == "P04637"
    assert resolve_protein("p53").source == "uniprot:gene_synonym"
    assert resolve_protein("H4C2").resolved_value == "P62805"


def test_protein_input_types(ensembl_db):
    assert resolve_protein("P04637", input_type="name").resolved_value is None
    assert resolve_protein("TP53", input_type="accession").resolved_value is None
    assert resolve_protein("ENSG00000141510", input_type="accession").resolved_value == "P04637"


def test_protein_tie_prefers_annotation_score(ensembl_db):
    r = resolve_protein("shared protein")
    assert (r.resolved_value, r.confidence, r.alternatives) == ("P04637", 0.7, ["A0A000"])


def test_snapshot_pins_every_table(make_snapshot, ensembl_db):
    newer = make_snapshot(ensembl_release=117, drop_genes=["ENSG00000000007"])
    build.write(build.connect(ensembl_db), newer, log=lambda _: None)

    r = resolve_gene("SHARED")
    assert (r.resolved_value, r.confidence, r.ensembl_release) == ("ENSG00000000006", 0.9, 117)
    pinned = resolve_gene("SHARED", snapshot="ensembl-116_uniprot-2026_04")
    assert (pinned.resolved_value, pinned.confidence) == ("ENSG00000000007", 0.7)
    assert pinned.ensembl_release == 116
    assert resolve_protein("TP53", snapshot="ensembl-116_uniprot-2026_04").sequence == "MEEPQ"


@pytest.mark.parametrize(
    ("module", "fn", "legacy"),
    [
        ("polycomb.genes", resolve_genes, "_reference_db_resolve_genes"),
        ("polycomb.proteins", resolve_proteins, "_reference_db_resolve_proteins"),
    ],
)
def test_other_organisms_use_the_reference_db(monkeypatch, module, fn, legacy):
    import importlib

    calls = []

    def fake(values, **kwargs):
        calls.append((values, kwargs))
        return ResolutionReport(
            tool="x", total=1, resolved=0, unresolved=1, ambiguous=0, results=[None]
        )

    monkeypatch.setattr(importlib.import_module(module), legacy, fake)
    fn(["sox2"], organism="zebrafish")
    assert calls == [(["sox2"], {"organism": "zebrafish", "input_type": "auto"})]
    with pytest.raises(ValueError, match="snapshot applies only"):
        fn(["sox2"], organism="zebrafish", snapshot="ensembl-116_uniprot-2026_04")
