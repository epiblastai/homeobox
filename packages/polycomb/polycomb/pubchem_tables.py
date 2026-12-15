"""Resolve small molecules against the PubChem compound tables.

The tables are built monthly from PubChem's bulk files by ``build_apps/pubchem``
and published to the Hugging Face dataset ``epiblastai/polycomb-pubchem``, read
in place over ``hf://`` (see ``build_apps/pubchem/tables.py`` for their
columns). Every build tags each table with its snapshot name (e.g.
``pubchem-2026-12-14``), which the ``snapshot`` option pins. Default: the
latest build.

Configuration: by default the tables are read from Hugging Face. To read
them from elsewhere, e.g. a local download of the dataset, see
``polycomb.references`` (``polycomb references set pubchem URI``, or the
``POLYCOMB_PUBCHEM_DB`` and ``POLYCOMB_PUBCHEM_DB_STORAGE_OPTIONS`` environment
variables). ``HF_TOKEN`` is optional; Hugging Face rate-limits anonymous reads
harder.

Each input type has its own lookup:

- names match a compound's title or synonym, exactly and case-insensitively;
- SMILES match by InChIKey, computed with RDKit (if RDKit is not installed,
  every SMILES is a miss here);
- CIDs match directly.

Confidence: 1.0 for one best match by title, InChIKey or CID, 0.9 for one best
match by synonym, 0.7 when several compounds tie for best (the lowest CID wins
and the others are listed in ``alternatives``). Every result from these tables,
resolved or not, records the PubChem release it was checked against in
``pubchem_release``.
"""

from __future__ import annotations

import functools
import json
import re
from collections import defaultdict
from collections.abc import Callable

import lancedb
from homeobox.util import sql_escape

from polycomb import references
from polycomb.references import REFERENCES
from polycomb.resolvers.pipeline import Disambiguation, LookupHit, ResolverContext
from polycomb.types import MoleculeResolution

REFERENCE = "pubchem"
URI_VAR = REFERENCES[REFERENCE].uri_var
STORAGE_OPTIONS_VAR = REFERENCES[REFERENCE].storage_options_var
DEFAULT_URI = REFERENCES[REFERENCE].default_uri

# Kept in step with build_apps/pubchem/tables.py (tests/build_apps checks it).
COMPOUNDS = "pubchem_compounds"
SYNONYMS = "pubchem_synonyms"

SOURCE = "pubchem_tables"
_CHUNK = 500
# A common synonym can name hundreds of compounds; list only the first few.
_MAX_ALTERNATIVES = 20
_INCHI_KEY = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")


@functools.cache
def _connect(uri: str, storage_options: str | None) -> lancedb.DBConnection:
    options = json.loads(storage_options) if storage_options else None
    return lancedb.connect(uri, storage_options=options)


def _open(name: str, snapshot: str | None):
    # Keyed on the current location, so changing it opens a new connection.
    where = references.location(REFERENCE)
    db = _connect(where.uri, where.storage_options)
    table = db.open_table(name)
    if snapshot is not None:
        table.checkout(snapshot)
    return table


def _build_info(table, key: str) -> str | None:
    """A value the build recorded in the table's schema metadata."""
    value = (table.schema.metadata or {}).get(key.encode())
    return value.decode() if value else None


def extras(snapshot: str | None) -> dict[str, object]:
    """Both tables, from the same build, and its release, for ``ctx.extras``."""
    synonyms = _open(SYNONYMS, snapshot)
    if snapshot is None:  # read compounds from the same build as the synonyms
        snapshot = _build_info(synonyms, "snapshot")
    return {
        SYNONYMS: synonyms,
        COMPOUNDS: _open(COMPOUNDS, snapshot),
        "release": _build_info(synonyms, "pubchem_release"),
    }


def inchi_key(smiles: str) -> str | None:
    """The standard InChIKey of a SMILES, or None if RDKit is missing or cannot parse it."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return None
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    return (Chem.MolToInchiKey(mol) or None) if mol is not None else None


def _rows(table, column: str, values: list, columns: list[str]) -> dict[object, list[dict]]:
    rows: dict[object, list[dict]] = defaultdict(list)
    for i in range(0, len(values), _CHUNK):
        in_list = ", ".join(
            f"'{sql_escape(v)}'" if isinstance(v, str) else str(v) for v in values[i : i + _CHUNK]
        )
        query = (
            table.search()
            .where(f"{column} IN ({in_list})", prefilter=True)
            .select(columns)
            .limit(None)
        )
        for row in query.to_arrow().to_pylist():
            rows[row[column]].append(row)
    return rows


_COMPOUND_COLUMNS = ["pubchem_cid", "title", "smiles", "inchi_key", "iupac_name"]


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def smiles_key(value: str, ctx: ResolverContext) -> str:
    """The InChIKey of a SMILES; the SMILES itself if it has none (a miss here)."""
    return inchi_key(value.strip()) or value.strip()


def cid_key(value: str, ctx: ResolverContext) -> str:
    return value.strip()


class SynonymLookup:
    """Every synonyms-table row whose lowercased synonym equals a key."""

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        keys = [k for k in keys if k]
        if not keys:
            return {}
        found = _rows(
            ctx.extras[SYNONYMS],
            "synonym",
            keys,
            ["synonym", "synonym_original", "pubchem_cid", "is_title"],
        )
        return {k: LookupHit(key=k, candidates=found[k], source=SOURCE) for k in keys if k in found}


class CompoundLookup:
    """Every compounds-table row matching a key, by InChIKey or by CID."""

    def __init__(self, column: str) -> None:
        self.column = column

    def _value(self, key: str) -> object | None:
        if self.column == "inchi_key":
            return key if _INCHI_KEY.match(key) else None
        return int(key) if key.isdigit() else None

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        values = {k: v for k in keys if (v := self._value(k)) is not None}
        if not values:
            return {}
        found = _rows(ctx.extras[COMPOUNDS], self.column, list(values.values()), _COMPOUND_COLUMNS)
        return {
            k: LookupHit(key=k, candidates=found[v], source=SOURCE)
            for k, v in values.items()
            if v in found
        }


class LowestCidDisambiguator:
    """Pick the lowest CID among the rows of the best tier.

    ``tier`` ranks a row (lower is better); ``label`` names how it matched.
    """

    def __init__(self, tier: Callable[[dict], int], label: Callable[[dict], str]) -> None:
        self.tier = tier
        self.label = label

    def pick(self, hit: LookupHit, ctx: ResolverContext) -> Disambiguation:
        best_rows: dict[int, dict] = {}  # one row per compound: its best match
        for row in hit.candidates:
            current = best_rows.get(row["pubchem_cid"])
            if current is None or self.tier(row) < self.tier(current):
                best_rows[row["pubchem_cid"]] = row
        ranked = sorted(best_rows.values(), key=lambda r: (self.tier(r), r["pubchem_cid"]))
        best = ranked[0]
        if sum(1 for r in ranked if self.tier(r) == self.tier(best)) > 1:
            confidence = 0.7
        else:
            confidence = 1.0 if self.tier(best) == 0 else 0.9
        return Disambiguation(
            chosen=best,
            confidence=confidence,
            source=f"{SOURCE}:{self.label(best)}",
            alternatives=[str(r["pubchem_cid"]) for r in ranked[1 : 1 + _MAX_ALTERNATIVES]],
        )


synonym_disambiguator = LowestCidDisambiguator(
    tier=lambda r: 0 if r["is_title"] else 1,
    label=lambda r: "title" if r["is_title"] else "synonym",
)
inchi_key_disambiguator = LowestCidDisambiguator(tier=lambda r: 0, label=lambda r: "inchi_key")
cid_disambiguator = LowestCidDisambiguator(tier=lambda r: 0, label=lambda r: "cid")


def _fill(result: MoleculeResolution, compound: dict, canonicalize: Callable) -> None:
    smiles = compound["smiles"]
    result.canonical_smiles = (canonicalize(smiles) or smiles) if smiles else None
    result.inchi_key = compound["inchi_key"]
    result.iupac_name = compound["iupac_name"]


class ResultBuilder:
    """A ``MoleculeResolution`` from a table match, or an unresolved stub.

    ``resolved_value`` gives the result's ``resolved_value`` from the result and
    its matched row; ``canonicalize`` canonicalizes a SMILES (None if it cannot).
    """

    def __init__(
        self,
        resolved_value: Callable[[MoleculeResolution, dict], str | None],
        canonicalize: Callable[[str], str | None],
    ) -> None:
        self.resolved_value = resolved_value
        self.canonicalize = canonicalize

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> MoleculeResolution:
        release = ctx.extras.get("release")
        row = picked.chosen if picked is not None else None
        if row is None:
            return MoleculeResolution(
                input_value=original,
                resolved_value=None,
                confidence=0.0,
                source="none",
                pubchem_release=release,
            )
        result = MoleculeResolution(
            input_value=original,
            resolved_value=None,
            confidence=picked.confidence,
            source=picked.source,
            alternatives=picked.alternatives,
            pubchem_cid=row["pubchem_cid"],
            pubchem_release=release,
        )
        if "smiles" in row:  # a compounds-table row
            _fill(result, row, self.canonicalize)
        result.resolved_value = self.resolved_value(result, row)
        return result


class CompoundEnricher:
    """Add structures, from the compounds table, to compounds matched by name."""

    def __init__(self, canonicalize: Callable[[str], str | None]) -> None:
        self.canonicalize = canonicalize

    def enrich(
        self, results: dict[str, MoleculeResolution], ctx: ResolverContext
    ) -> dict[str, MoleculeResolution]:
        pending = [
            r
            for r in results.values()
            if r.pubchem_cid is not None and r.source.startswith(SOURCE) and r.inchi_key is None
        ]
        cids = sorted({r.pubchem_cid for r in pending})
        if not cids:
            return results
        found = _rows(ctx.extras[COMPOUNDS], "pubchem_cid", cids, _COMPOUND_COLUMNS)
        for result in pending:
            if rows := found.get(result.pubchem_cid):
                _fill(result, rows[0], self.canonicalize)
        return results
