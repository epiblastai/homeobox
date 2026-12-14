import pytest

from tests.build_apps.ensembl_fixtures import DATABASE, ENTRIES, write_dump


@pytest.fixture
def dump(tmp_path):
    from build_apps.ensembl.ensembl import CoreDump

    return CoreDump(write_dump(tmp_path / DATABASE))


@pytest.fixture
def make_snapshot(dump):
    """Build a snapshot from the fixtures, optionally with some genes removed."""
    from build_apps.ensembl.build import organism_tables, snapshot_from

    def make(ensembl_release=116, uniprot_release="2026_04", drop_genes=()):
        tables = organism_tables(dump, ENTRIES, "homo_sapiens")
        genes = tables["ensembl_gene_aliases"]
        tables["ensembl_gene_aliases"] = genes.filter(
            ~genes["ensembl_gene_id"].is_in(list(drop_genes))
        )
        return snapshot_from(ensembl_release, uniprot_release, {"homo_sapiens": DATABASE}, [tables])

    return make
