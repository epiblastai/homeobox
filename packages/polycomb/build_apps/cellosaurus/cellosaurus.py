"""Download and parse Cellosaurus's flat file.

``cellosaurus.txt`` (about 120 MB) holds every cell line as an entry of
two-letter line codes ending in ``//``; its header gives the release
(``Version: 57.0``). The format is described in the file's header and at
https://www.cellosaurus.org/.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa

from ..download import download, get
from .tables import CELL_LINE_SCHEMA, SYNONYM_KINDS, SYNONYM_SCHEMA, normalize

URL = "https://ftp.expasy.org/databases/cellosaurus/cellosaurus.txt"
FILENAME = "cellosaurus.txt"

_VERSION = re.compile(r"^\s*Version:\s*(\S+)", re.MULTILINE)
_LAST_UPDATE = re.compile(r"^\s*Last update:\s*(.+?)\s*$", re.MULTILINE)
# "NCBI_TaxID=9606; ! Homo sapiens (Human)": the ID and the scientific name.
_TAXON = re.compile(r"NCBI_TaxID=(\d+); ! (.+?)(?: \([^()]*\))?$")
_ONTOLOGY_ID = re.compile(r"\b(CL|UBERON)=(\w+?)_(\w+)")


def header_info(text: str) -> tuple[str, str | None]:
    """The release (``57.0``) and its date, from the start of the file."""
    version = _VERSION.search(text)
    if version is None:
        raise ValueError("Cellosaurus header has no Version line")
    date = _LAST_UPDATE.search(text)
    return version.group(1), date.group(1) if date else None


def release() -> str:
    """The current release, read from the head of the published file."""
    head = get(URL, headers={"Range": "bytes=0-2047"}).text
    return header_info(head)[0]


def fetch(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    return download(URL, directory / FILENAME)


def entries(path: Path) -> Iterator[dict[str, list[str]]]:
    """Each entry as {line code: [values, in order]}."""
    entry: dict[str, list[str]] | None = None
    with path.open(encoding="utf-8") as f:
        for line in f:
            code, value = line[:2], line[5:].rstrip("\n")
            if code == "ID":
                entry = {}
            if entry is None:  # still in the header
                continue
            if code == "//":
                yield entry
                entry = None
            else:
                entry.setdefault(code, []).append(value)


def _comments(entry: dict[str, list[str]], topic: str) -> list[str]:
    prefix = f"{topic}: "
    return [c[len(prefix) :] for c in entry.get("CC", []) if c.startswith(prefix)]


def _ontology_ids(comments: list[str], prefix: str) -> list[str]:
    ids = []
    for comment in comments:
        for match in _ONTOLOGY_ID.finditer(comment):
            if match.group(1) == prefix and f"{match.group(2)}:{match.group(3)}" not in ids:
                ids.append(f"{match.group(2)}:{match.group(3)}")
    return ids


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def cell_line(entry: dict[str, list[str]]) -> dict:
    taxa = [m.groups() for ox in entry.get("OX", []) if (m := _TAXON.search(ox))]
    diseases = [d.split("; ", 2) for d in entry.get("DI", [])]
    diseases = [d for d in diseases if len(d) == 3]
    problematic = _comments(entry, "Problematic cell line")
    return {
        "cellosaurus_id": entry["AC"][0],
        "cell_line_name": entry["ID"][0],
        "species": "; ".join(_unique([name for _, name in taxa])) or None,
        "ncbi_taxonomy_ids": _unique([int(taxon) for taxon, _ in taxa]),
        "disease": "; ".join(_unique([name for _, _, name in diseases])) or None,
        "disease_ids": _unique([f"{db}:{id_}" for db, id_, _ in diseases]),
        "sex": entry.get("SX", [None])[0],
        "age": entry.get("AG", [None])[0],
        "category": entry.get("CA", [None])[0],
        "parent_ids": [hi.split(" ! ")[0] for hi in entry.get("HI", [])],
        "cell_type_ids": _ontology_ids(_comments(entry, "Cell type"), "CL"),
        "derived_from_site_ids": _ontology_ids(_comments(entry, "Derived from site"), "UBERON"),
        "problematic": " ".join(problematic) or None,
        "cross_references": _unique(
            [":".join(dr.split("; ")[:2]) for dr in entry.get("DR", []) if "; " in dr]
        ),
    }


def synonyms(entry: dict[str, list[str]]) -> list[dict]:
    """The entry's names, each once: as the best kind it appears as."""
    accession = entry["AC"][0]
    names = {
        "name": entry["ID"],
        "accession": entry["AC"],
        "synonym": [s for sy in entry.get("SY", []) for s in sy.split("; ")],
        "secondary_accession": [a for as_ in entry.get("AS", []) for a in as_.split("; ")],
    }
    rows, seen = [], set()
    for kind in SYNONYM_KINDS:
        for original in names[kind]:
            original = original.strip()
            key = original.lower()
            if not key or key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "synonym": key,
                    "synonym_original": original,
                    "normalized": normalize(original) or None,
                    "cellosaurus_id": accession,
                    "kind": kind,
                }
            )
    return rows


def tables(path: Path) -> tuple[pa.Table, pa.Table]:
    """The cell line and synonym tables, from a downloaded ``cellosaurus.txt``."""
    cell_lines, synonym_rows = [], []
    for entry in entries(path):
        cell_lines.append(cell_line(entry))
        synonym_rows.extend(synonyms(entry))
    return (
        pa.Table.from_pylist(cell_lines, schema=CELL_LINE_SCHEMA),
        pa.Table.from_pylist(synonym_rows, schema=SYNONYM_SCHEMA),
    )
