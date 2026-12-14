"""Gene aliases and UniProt links from Ensembl core database dumps.

Ensembl publishes each core database as one gzipped tab-separated file per
table, next to the SQL that creates them. Only a few small tables are needed
(about 120 MB per organism), out of several GB, and no MySQL server: the files
are read directly. Column names come from the dump's own SQL, so a schema
change between releases fails loudly rather than misreading columns.
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import polars as pl

from ..download import download, get
from .tables import GENE_ALIAS_TIERS

FTP = "https://ftp.ensembl.org/pub"

TABLES = (
    "gene",
    "transcript",
    "translation",
    "xref",
    "external_synonym",
    "external_db",
    "object_xref",
    "seq_region",
    "seq_region_attrib",
    "attrib_type",
)

_CREATE_TABLE = re.compile(r"CREATE TABLE `(\w+)` \((.*?)\n\)", re.DOTALL)
_COLUMN = re.compile(r"^\s*`(\w+)`", re.MULTILINE)


def latest_release() -> int:
    return int(get(f"{FTP}/VERSION").text.strip())


def core_database(scientific_name: str, release: int) -> str:
    """The core database's name, e.g. ``homo_sapiens_core_116_38``."""
    listing = get(f"{FTP}/release-{release}/mysql/").text
    names = set(re.findall(rf"\b({scientific_name}_core_{release}_\w+?)/", listing))
    if len(names) != 1:
        raise RuntimeError(
            f"Expected one {scientific_name} core database in Ensembl release "
            f"{release}, found {sorted(names) or 'none'}"
        )
    return names.pop()


def download_core(database: str, release: int, dest: Path) -> Path:
    """Download the tables this module reads, plus the SQL that defines them."""
    base = f"{FTP}/release-{release}/mysql/{database}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in (f"{database}.sql", *(f"{t}.txt" for t in TABLES)):
        path = dest / f"{name}.gz"
        if not path.exists():
            download(f"{base}/{name}.gz", path)
    return dest


def table_columns(sql: str) -> dict[str, list[str]]:
    """Column names of every table, in order, from the dump's CREATE TABLEs."""
    return {name: _COLUMN.findall(body) for name, body in _CREATE_TABLE.findall(sql)}


class CoreDump:
    """Reads tables of one downloaded core database, all columns as strings."""

    def __init__(self, path: Path) -> None:
        self.path = path
        (sql,) = path.glob("*.sql.gz")
        with gzip.open(sql, "rt") as f:
            self.columns = table_columns(f.read())

    def read(self, table: str, columns: list[str]) -> pl.DataFrame:
        names = self.columns[table]
        missing = set(columns) - set(names)
        if missing:
            raise RuntimeError(f"Ensembl table {table} has no column(s) {sorted(missing)}")
        # MySQL dumps: tab-separated, no quoting, \N for NULL. Columns are named
        # after reading: polars 1 and 2 apply ``new_columns`` differently when
        # only some columns are read.
        indices = sorted(names.index(c) for c in columns)
        frame = pl.read_csv(
            self.path / f"{table}.txt.gz",
            separator="\t",
            has_header=False,
            columns=indices,
            quote_char=None,
            null_values=["\\N"],
            infer_schema=False,
        )
        frame.columns = [names[i] for i in indices]
        return frame.select(columns)

    def xrefs(self, db_name: str) -> pl.DataFrame:
        """Cross-references of one external database: xref_id, acc, label."""
        dbs = self.read("external_db", ["external_db_id", "db_name"])
        ids = dbs.filter(pl.col("db_name") == db_name)["external_db_id"]
        if ids.is_empty():
            raise RuntimeError(f"Ensembl has no external database {db_name!r}")
        return (
            self.read("xref", ["xref_id", "external_db_id", "dbprimary_acc", "display_label"])
            .filter(pl.col("external_db_id").is_in(ids.implode()))
            .select("xref_id", acc="dbprimary_acc", label="display_label")
        )

    def object_xrefs(self, object_type: str, db_name: str) -> pl.DataFrame:
        """Objects of one type linked to one external database: ensembl_id, acc, label."""
        links = self.read("object_xref", ["ensembl_id", "ensembl_object_type", "xref_id"])
        return (
            links.filter(pl.col("ensembl_object_type") == object_type)
            .join(self.xrefs(db_name), on="xref_id")
            .select("ensembl_id", "acc", "label")
            .unique()
        )


def _genes(dump: CoreDump) -> pl.DataFrame:
    """One row per Ensembl gene with its symbol, chromosome and assembly flag."""
    genes = dump.read(
        "gene", ["gene_id", "stable_id", "biotype", "display_xref_id", "seq_region_id"]
    ).filter(pl.col("stable_id").str.starts_with("ENS"))  # drops LRG_ genes
    labels = dump.read("xref", ["xref_id", "display_label"])
    attrib_types = dump.read("attrib_type", ["attrib_type_id", "code"])
    non_ref_type = attrib_types.filter(pl.col("code") == "non_ref")["attrib_type_id"]
    non_ref = dump.read("seq_region_attrib", ["seq_region_id", "attrib_type_id"]).filter(
        pl.col("attrib_type_id").is_in(non_ref_type.implode())
    )["seq_region_id"]
    regions = dump.read("seq_region", ["seq_region_id", "name"])
    return (
        genes.join(
            labels.rename({"xref_id": "display_xref_id", "display_label": "symbol"}),
            on="display_xref_id",
            how="left",
        )
        .join(regions.rename({"name": "chromosome"}), on="seq_region_id", how="left")
        .with_columns(primary_assembly=~pl.col("seq_region_id").is_in(non_ref.implode()))
    )


def _ncbi_gene_ids(dump: CoreDump, genes: pl.DataFrame) -> pl.DataFrame:
    """One NCBI gene ID per gene: the one labelled with its symbol, else the lowest."""
    links = dump.object_xrefs("Gene", "EntrezGene").filter(pl.col("acc").str.contains(r"^\d+$"))
    return (
        links.rename({"ensembl_id": "gene_id"})
        .join(genes.select("gene_id", "symbol"), on="gene_id")
        .with_columns(ncbi_gene_id=pl.col("acc").cast(pl.Int64))
        .sort(pl.col("label") != pl.col("symbol"), "ncbi_gene_id", nulls_last=True)
        .unique("gene_id", keep="first")
        .select("gene_id", "ncbi_gene_id")
    )


def gene_aliases(dump: CoreDump, organism: str) -> pl.DataFrame:
    """Rows of ``ensembl_gene_aliases`` for one organism."""
    genes = _genes(dump)
    genes = genes.join(_ncbi_gene_ids(dump, genes), on="gene_id", how="left")
    synonyms = dump.read("external_synonym", ["xref_id", "synonym"])

    by_id = genes.select(
        "gene_id", alias_original="stable_id", alias_type=pl.lit("ensembl_gene_id")
    )
    by_symbol = genes.filter(pl.col("symbol").is_not_null()).select(
        "gene_id", alias_original="symbol", alias_type=pl.lit("symbol")
    )
    by_synonym = genes.join(
        synonyms.rename({"xref_id": "display_xref_id"}), on="display_xref_id"
    ).select("gene_id", alias_original="synonym", alias_type=pl.lit("synonym"))

    tier = pl.col("alias_type").replace_strict(GENE_ALIAS_TIERS, return_dtype=pl.Int8)
    aliases = (
        pl.concat([by_id, by_symbol, by_synonym])
        .with_columns(alias=pl.col("alias_original").str.strip_chars().str.to_lowercase())
        .filter(pl.col("alias") != "")
        # A synonym that repeats the symbol adds nothing.
        .sort(tier, "alias_original")
        .unique(["gene_id", "alias"], keep="first")
    )
    rows = aliases.join(genes, on="gene_id").select(
        organism=pl.lit(organism),
        alias="alias",
        alias_original="alias_original",
        alias_type="alias_type",
        ensembl_gene_id="stable_id",
        symbol="symbol",
        ncbi_gene_id="ncbi_gene_id",
        biotype="biotype",
        chromosome="chromosome",
        primary_assembly="primary_assembly",
    )
    return rows.sort("alias", "ensembl_gene_id")


def uniprot_links(dump: CoreDump) -> pl.DataFrame:
    """Ensembl gene, transcript and protein IDs mapped to Swiss-Prot accessions.

    Columns ``uniprot_id``, ``alias_original`` (the Ensembl ID) and ``alias_type``.
    """
    translations = dump.read("translation", ["translation_id", "transcript_id", "stable_id"])
    transcripts = dump.read("transcript", ["transcript_id", "gene_id", "stable_id"])
    genes = dump.read("gene", ["gene_id", "stable_id"])
    linked = (
        dump.object_xrefs("Translation", "Uniprot/SWISSPROT")
        .select(translation_id="ensembl_id", uniprot_id="acc")
        .join(translations.rename({"stable_id": "ensp"}), on="translation_id")
        .join(transcripts.rename({"stable_id": "enst"}), on="transcript_id")
        .join(genes.rename({"stable_id": "ensg"}), on="gene_id")
    )
    columns = {
        "ensembl_gene_id": "ensg",
        "ensembl_transcript_id": "enst",
        "ensembl_protein_id": "ensp",
    }
    return (
        pl.concat(
            linked.select("uniprot_id", alias_original=column, alias_type=pl.lit(kind))
            for kind, column in columns.items()
        )
        .unique()
        .sort("uniprot_id", "alias_type", "alias_original")
    )
