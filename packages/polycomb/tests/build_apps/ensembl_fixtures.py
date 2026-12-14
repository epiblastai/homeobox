"""A tiny Ensembl core dump and UniProt entries for the Ensembl build tests."""

import gzip

# (columns, rows) per table. Real dumps have more columns: the reader takes
# columns by name from the dump's SQL, so only the ones it reads are needed.
TABLES = {
    "attrib_type": (["attrib_type_id", "code"], [(6, "toplevel"), (16, "non_ref")]),
    "seq_region": (
        ["seq_region_id", "name"],
        [(1, "17"), (2, "6"), (3, "HSCHR6_MHC_COX_CTG1")],
    ),
    "seq_region_attrib": (["seq_region_id", "attrib_type_id"], [(1, 6), (3, 16)]),
    "external_db": (
        ["external_db_id", "db_name"],
        [(1100, "HGNC"), (1300, "EntrezGene"), (2200, "Uniprot/SWISSPROT")],
    ),
    "xref": (
        ["xref_id", "external_db_id", "dbprimary_acc", "display_label"],
        [
            (10, 1100, "HGNC:11998", "TP53"),
            (11, 1100, "HGNC:9221", "POU5F1"),
            (12, 1100, "HGNC:9221", "POU5F1"),
            (13, 1100, "HGNC:1", "GENEA"),
            (14, 1100, "HGNC:2", "GENEB"),
            (20, 1300, "99", "TP53P1"),
            (21, 1300, "7157", "TP53"),
            (22, 1300, "5460", "POU5F1"),
            (30, 2200, "P04637", "P53_HUMAN"),
        ],
    ),
    "external_synonym": (
        ["xref_id", "synonym"],
        [
            (10, "P53"),
            (10, "tp53"),
            (11, "OCT4"),
            (12, "OCT4"),
            (13, "SHARED"),
            (14, "SHARED"),
        ],
    ),
    "gene": (
        ["gene_id", "stable_id", "biotype", "display_xref_id", "seq_region_id"],
        [
            (1, "ENSG00000141510", "protein_coding", 10, 1),
            (2, "ENSG00000204531", "protein_coding", 11, 2),
            # POU5F1 again, on an alternate haplotype.
            (3, "ENSG00000233911", "protein_coding", 12, 3),
            (4, "LRG_321", "LRG_gene", 10, 1),
            (5, "ENSG00000000005", "lncRNA", "\\N", 1),
            (6, "ENSG00000000006", "lncRNA", 13, 1),
            (7, "ENSG00000000007", "protein_coding", 14, 1),
        ],
    ),
    "object_xref": (
        ["ensembl_id", "ensembl_object_type", "xref_id"],
        [
            (1, "Gene", 20),
            (1, "Gene", 21),
            (2, "Gene", 22),
            (3, "Gene", 22),
            (100, "Translation", 30),
        ],
    ),
    "transcript": (
        ["transcript_id", "gene_id", "stable_id"],
        [(50, 1, "ENST00000269305")],
    ),
    "translation": (
        ["translation_id", "transcript_id", "stable_id"],
        [(100, 50, "ENSP00000269305")],
    ),
}

DATABASE = "homo_sapiens_core_116_38"


def entry(accession, name, genes, score=5.0, alt_names=(), short_names=(), sequence="MEEPQ"):
    return {
        "primaryAccession": accession,
        "annotationScore": score,
        "proteinDescription": {
            "recommendedName": {
                "fullName": {"value": name},
                "shortNames": [{"value": s} for s in short_names],
            },
            "alternativeNames": [{"fullName": {"value": a}} for a in alt_names],
        },
        "genes": [
            {"geneName": {"value": g}, "synonyms": [{"value": s} for s in syns]}
            for g, syns in genes
        ],
        "sequence": {"value": sequence, "length": len(sequence)},
    }


ENTRIES = [
    entry(
        "P04637",
        "Cellular tumor antigen p53",
        [("TP53", ["P53"])],
        alt_names=["Tumor suppressor p53", "Shared protein"],
    ),
    # One protein, encoded by two genes.
    entry("P62805", "Histone H4", [("H4C1", []), ("H4C2", [])], sequence="MSGRGK"),
    entry(
        "A0A000",
        "Weak protein",
        [("WEAK1", [])],
        score=2.0,
        alt_names=["Shared protein"],
    ),
]


def write_dump(path, tables=TABLES):
    path.mkdir(parents=True, exist_ok=True)
    sql = []
    for name, (columns, rows) in tables.items():
        body = ",\n".join(f"  `{c}` varchar(40) NOT NULL" for c in columns)
        sql.append(f"CREATE TABLE `{name}` (\n{body}\n) ENGINE=MyISAM;\n")
        with gzip.open(path / f"{name}.txt.gz", "wt") as f:
            f.writelines("\t".join(map(str, row)) + "\n" for row in rows)
    with gzip.open(path / f"{DATABASE}.sql.gz", "wt") as f:
        f.write("\n".join(sql))
    return path
