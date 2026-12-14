import lancedb
import polars as pl

from build_apps.ensembl import build, ensembl, uniprot
from build_apps.ensembl.ensembl import table_columns
from tests.build_apps.ensembl_fixtures import ENTRIES


def rows_by_alias(frame, alias):
    return frame.filter(pl.col("alias") == alias).sort("ensembl_gene_id").to_dicts()


def test_table_columns_reads_create_table():
    sql = (
        "CREATE TABLE `gene` (\n  `gene_id` int(10) unsigned NOT NULL AUTO_INCREMENT,\n"
        "  `stable_id` varchar(128) DEFAULT NULL,\n  PRIMARY KEY (`gene_id`)\n) ENGINE=MyISAM;\n"
    )
    assert table_columns(sql) == {"gene": ["gene_id", "stable_id"]}


def test_gene_aliases(dump):
    genes = ensembl.gene_aliases(dump, "homo_sapiens")

    (by_id,) = rows_by_alias(genes, "ensg00000141510")
    assert by_id["alias_type"] == "ensembl_gene_id"
    assert by_id["symbol"] == "TP53"
    assert by_id["chromosome"] == "17"
    # The NCBI ID labelled with the gene's symbol, not the lower one.
    assert by_id["ncbi_gene_id"] == 7157

    # A synonym repeating the symbol (in other case) keeps only the symbol row.
    assert [r["alias_type"] for r in rows_by_alias(genes, "tp53")] == ["symbol"]
    assert [r["alias_type"] for r in rows_by_alias(genes, "p53")] == ["synonym"]

    oct4 = rows_by_alias(genes, "oct4")
    assert [(r["ensembl_gene_id"], r["primary_assembly"]) for r in oct4] == [
        ("ENSG00000204531", True),
        ("ENSG00000233911", False),
    ]
    # LRG genes are dropped; a gene without a symbol still has its ID row.
    assert genes.filter(pl.col("ensembl_gene_id").str.starts_with("LRG")).is_empty()
    (no_symbol,) = rows_by_alias(genes, "ensg00000000005")
    assert no_symbol["symbol"] is None


def test_uniprot_links(dump):
    links = ensembl.uniprot_links(dump)
    assert links.to_dicts() == [
        {
            "uniprot_id": "P04637",
            "alias_original": "ENSG00000141510",
            "alias_type": "ensembl_gene_id",
        },
        {
            "uniprot_id": "P04637",
            "alias_original": "ENSP00000269305",
            "alias_type": "ensembl_protein_id",
        },
        {
            "uniprot_id": "P04637",
            "alias_original": "ENST00000269305",
            "alias_type": "ensembl_transcript_id",
        },
    ]


def test_entry_rows():
    protein, aliases = uniprot.entry_rows(ENTRIES[1], "homo_sapiens")
    assert protein == {
        "organism": "homo_sapiens",
        "uniprot_id": "P62805",
        "protein_name": "Histone H4",
        "gene_name": "H4C1",
        "sequence": "MSGRGK",
        "sequence_length": 6,
    }
    assert [(a["alias_original"], a["alias_type"]) for a in aliases] == [
        ("P62805", "accession"),
        ("Histone H4", "protein_name"),
        ("H4C1", "gene_name"),
        ("H4C2", "gene_name"),
    ]


def test_protein_aliases_include_ensembl_ids(make_snapshot):
    aliases = pl.from_arrow(make_snapshot().tables["uniprot_protein_aliases"])
    p53 = aliases.filter(pl.col("uniprot_id") == "P04637")
    assert set(p53["alias_type"]) == {
        "accession",
        "protein_name",
        "alt_name",
        "gene_name",
        "gene_synonym",
        "ensembl_gene_id",
        "ensembl_transcript_id",
        "ensembl_protein_id",
    }
    assert set(p53["gene_name"]) == {"TP53"}


def test_write_tags_and_skips_current_snapshot(tmp_path, make_snapshot, monkeypatch):
    uri = str(tmp_path / "db")
    snapshot = make_snapshot()
    build.write(build.connect(uri), snapshot, log=lambda _: None)

    db = lancedb.connect(uri)
    assert build.current_snapshot(db) == "ensembl-116_uniprot-2026_04"
    for name in ("ensembl_gene_aliases", "uniprot_protein_aliases", "uniprot_proteins"):
        table = db.open_table(name)
        assert table.tags.list()["ensembl-116_uniprot-2026_04"]["version"] == table.version
        assert table.schema.metadata[b"ensembl_release"] == b"116"

    monkeypatch.setattr(ensembl, "latest_release", lambda: 116)
    monkeypatch.setattr(uniprot, "current_release", lambda: "2026_04")

    def fail(*args, **kwargs):
        raise AssertionError("rebuilt an up-to-date snapshot")

    monkeypatch.setattr(build, "build", fail)
    assert build.update(uri) == "ensembl-116_uniprot-2026_04: already built"
