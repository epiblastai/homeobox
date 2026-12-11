"""Exact gene symbol/synonym lookup against the Ensembl REST API.

Used as the network fallback when a symbol is missing from the local reference
tables. It replaces ``gget.search``, which runs a substring ``LIKE`` query
against Ensembl's public MySQL server: that interpolates the search term into
the SQL unescaped (any input containing an apostrophe fails with a syntax
error), scans whole tables, and needs outbound MySQL access.

The lookup keeps ``gget.search`` + exact-filter semantics: a gene matches when
its display name, or a synonym of its display xref (HGNC/MGI), equals the
query case-insensitively. ``/xrefs/symbol`` alone is broader -- it also matches
any external reference (e.g. ``7157`` returns several unrelated genes) -- so its
hits are only candidates and are checked against the name and synonyms.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Literal

import requests

from polycomb._rate_limit import rate_limited

ENSEMBL_REST_BASE = "https://rest.ensembl.org"
_JSON_HEADERS = {"Content-Type": "application/json", "Accept": "application/json"}
_ENSEMBL_GENE_ID_RE = re.compile(r"^ENS[A-Z]*G\d{11}$")
_TIMEOUT = 30


@dataclass
class EnsemblGeneMatch:
    """A gene whose display name or display-xref synonym equals the query."""

    ensembl_id: str
    gene_name: str | None
    biotype: str | None
    synonyms: list[str] = field(default_factory=list)


# Raise inside the rate-limited call so @rate_limited can retry 429/503.
@rate_limited("ensembl")
def _get(path: str):
    """GET a JSON endpoint; ``None`` on 400/404.

    Ensembl answers 400 for input it cannot parse and 404 when a quoted ``/`` in
    the symbol breaks its routing; both mean "no match" here.
    """
    resp = requests.get(f"{ENSEMBL_REST_BASE}{path}", headers=_JSON_HEADERS, timeout=_TIMEOUT)
    if resp.status_code in (400, 404):
        return None
    resp.raise_for_status()
    return resp.json()


@rate_limited("ensembl")
def _post(path: str, payload: dict):
    resp = requests.post(
        f"{ENSEMBL_REST_BASE}{path}", headers=_JSON_HEADERS, json=payload, timeout=_TIMEOUT
    )
    resp.raise_for_status()
    return resp.json()


def _xref_symbol_candidates(symbol: str, species: str) -> list[str]:
    """Ensembl gene IDs linked to *symbol* through any xref (name, synonym or external ID)."""
    quoted_species = urllib.parse.quote(species, safe="")
    quoted_symbol = urllib.parse.quote(symbol, safe="")
    hits = _get(f"/xrefs/symbol/{quoted_species}/{quoted_symbol}?object_type=gene") or []
    ids: list[str] = []
    for hit in hits:
        gene_id = str(hit.get("id", ""))
        # Skip LRG_* and other non-Ensembl stable IDs.
        if _ENSEMBL_GENE_ID_RE.match(gene_id) and gene_id not in ids:
            ids.append(gene_id)
    return ids


def _lookup_genes(gene_ids: list[str]) -> dict[str, dict]:
    """Batch ``/lookup/id``: display name and biotype per gene ID."""
    found = _post("/lookup/id", {"ids": gene_ids})
    return {gene_id: info for gene_id, info in found.items() if info}


def _display_xref_synonyms(gene_id: str, display_name: str | None) -> list[str]:
    """Synonyms of the gene's display xref (the HGNC/MGI entry carrying its name)."""
    if not display_name:
        return []
    synonyms: list[str] = []
    for xref in _get(f"/xrefs/id/{gene_id}") or []:
        if xref.get("display_id") == display_name:
            synonyms.extend(str(s) for s in xref.get("synonyms") or [])
    return synonyms


def search_gene_symbol(
    symbol: str, species: str
) -> tuple[list[EnsemblGeneMatch], Literal["name", "synonym"] | None]:
    """Find Ensembl genes whose name, or failing that a synonym, equals *symbol*.

    Matching is case-insensitive. Returns the matches with protein-coding genes
    first, and whether they matched by ``"name"`` or ``"synonym"`` (``None``
    when nothing matched). Raises ``requests.HTTPError`` on server errors.
    """
    key = symbol.strip().lower()
    if not key:
        return [], None
    gene_ids = _xref_symbol_candidates(symbol.strip(), species)
    if not gene_ids:
        return [], None
    info = _lookup_genes(gene_ids)
    candidates = [
        EnsemblGeneMatch(
            ensembl_id=gene_id,
            gene_name=info[gene_id].get("display_name"),
            biotype=info[gene_id].get("biotype"),
        )
        for gene_id in gene_ids
        if gene_id in info
    ]

    def protein_coding_first(matches: list[EnsemblGeneMatch]) -> list[EnsemblGeneMatch]:
        return sorted(matches, key=lambda m: m.biotype != "protein_coding")

    by_name = [c for c in candidates if (c.gene_name or "").lower() == key]
    if by_name:
        return protein_coding_first(by_name), "name"

    by_synonym = []
    for candidate in candidates:
        candidate.synonyms = _display_xref_synonyms(candidate.ensembl_id, candidate.gene_name)
        if key in {s.lower() for s in candidate.synonyms}:
            by_synonym.append(candidate)
    if by_synonym:
        return protein_coding_first(by_synonym), "synonym"
    return [], None
