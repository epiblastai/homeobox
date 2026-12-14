"""Small molecule name → structure resolution.

Three input types run on the shared resolver pipeline (see
``specs/resolver-framework.md``), each against the PubChem tables first (see
``polycomb.pubchem_tables``) and live services only for what they miss:

- ``name`` — control short-circuit (prescan) → title/synonym lookup →
  structure enrichment → live PubChem → ChEMBL.
- ``smiles`` — RDKit InChIKey lookup → live PubChem (with RDKit canonicalization).
- ``cid`` — CID lookup → live PubChem.
"""

import re
from typing import Literal

import requests

from polycomb import pubchem_tables
from polycomb._rate_limit import rate_limited
from polycomb.perturbations import _CHEMICAL_NEGATIVE_CONTROLS
from polycomb.resolvers import ResolverContext, ResolverPipeline
from polycomb.resolvers.backends import Backend, register_builtin, run_backend
from polycomb.types import MoleculeResolution, ResolutionReport

# Salt suffixes to strip from compound names
_SALT_SUFFIXES = re.compile(
    r"\s*\b("
    r"hydrochloride|hcl|dihydrochloride"
    r"|sodium|potassium|calcium"
    r"|sulfate|sulphate"
    r"|phosphate"
    r"|acetate"
    r"|citrate"
    r"|tartrate"
    r"|fumarate"
    r"|maleate|malate"
    r"|mesylate|methanesulfonate"
    r"|tosylate"
    r"|trifluoroacetate|tfa"
    r"|bromide|chloride|iodide"
    r"|nitrate"
    r"|succinate"
    r"|besylate|benzenesulfonate"
    r"|hemisulfate"
    r"|monohydrate|dihydrate|trihydrate|hydrate"
    r"|salt"
    r")\b.*$",
    re.IGNORECASE,
)

# Parenthetical salt/form info
_PAREN_SUFFIX = re.compile(
    r"\s*\([^)]*(?:salt|form|hydrate|anhydrous|free\s+base)[^)]*\)\s*$", re.I
)


def clean_compound_name(name: str) -> str:
    """Normalize a compound name for PubChem lookup.

    Strips whitespace, removes salt suffixes and parenthetical form info.
    """
    cleaned = name.strip()
    # Remove parenthetical salt/form info
    cleaned = _PAREN_SUFFIX.sub("", cleaned)
    # Remove salt suffixes
    cleaned = _SALT_SUFFIXES.sub("", cleaned)
    return cleaned.strip()


def is_control_compound(name: str) -> bool:
    """Check if a compound name is a known negative control."""
    return name.strip().lower() in _CHEMICAL_NEGATIVE_CONTROLS


def canonicalize_smiles(smiles: str) -> str | None:
    """Canonicalize a SMILES string using RDKit. Returns None if invalid."""
    try:
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


@rate_limited("pubchem", max_per_second=5)
def _pubchem_get_cids(identifier: str, namespace: str = "name") -> list[int]:
    """Rate-limited PubChem CID lookup."""
    import pubchempy as pcp

    if not identifier or not identifier.strip():
        return []

    try:
        return pcp.get_cids(identifier, namespace=namespace)
    except (pcp.BadRequestError, ValueError):
        return []


@rate_limited("pubchem", max_per_second=5)
def _pubchem_get_compound(cid: int) -> dict | None:
    """Rate-limited PubChem compound property fetch."""
    import pubchempy as pcp

    try:
        compounds = pcp.get_compounds(cid, namespace="cid")
        if compounds:
            c = compounds[0]
            return {
                "cid": c.cid,
                "canonical_smiles": c.connectivity_smiles,
                "isomeric_smiles": c.smiles,
                "inchikey": c.inchikey,
                "iupac_name": c.iupac_name,
            }
    except Exception:
        pass
    return None


_CHEMBL_API_BASE = "https://www.ebi.ac.uk/chembl/api/data"


@rate_limited("chembl")
def _chembl_search_by_name(name: str) -> dict | None:
    """Search ChEMBL for a molecule by name. Returns first hit with structures, or None."""
    try:
        resp = requests.get(
            f"{_CHEMBL_API_BASE}/molecule/search.json",
            params={"q": name, "limit": 5},
            headers={"Accept": "application/json"},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        for mol in data.get("molecules", []):
            if mol.get("molecule_structures") is not None:
                return mol
    except Exception:
        pass
    return None


def _resolve_chembl_fallback(name: str, cleaned: str) -> MoleculeResolution | None:
    """Try ChEMBL as a fallback when PubChem finds nothing."""
    mol = _chembl_search_by_name(cleaned)
    if mol is None and cleaned != name.strip():
        mol = _chembl_search_by_name(name.strip())

    if mol is None:
        return None

    chembl_id = mol.get("molecule_chembl_id")
    pref_name = mol.get("pref_name")
    structures = mol.get("molecule_structures", {}) or {}
    raw_smiles = structures.get("canonical_smiles")
    inchi_key = structures.get("standard_inchi_key")

    canon_smiles = None
    if raw_smiles:
        canon_smiles = canonicalize_smiles(raw_smiles) or raw_smiles

    return MoleculeResolution(
        input_value=name,
        resolved_value=pref_name or cleaned,
        confidence=0.85,
        source="chembl",
        chembl_id=chembl_id,
        canonical_smiles=canon_smiles,
        inchi_key=inchi_key,
    )


def _resolve_single_smiles(smiles: str) -> MoleculeResolution:
    """Resolve a single SMILES string."""
    # Canonicalize first
    canonical = canonicalize_smiles(smiles)
    lookup_smiles = canonical or smiles

    # PubChem lookup by SMILES
    cids = _pubchem_get_cids(lookup_smiles, namespace="smiles")
    if not cids:
        # Still have a valid canonical SMILES even without PubChem
        if canonical:
            return MoleculeResolution(
                input_value=smiles,
                resolved_value=canonical,
                confidence=0.5,
                source="rdkit",
                canonical_smiles=canonical,
            )
        return MoleculeResolution(
            input_value=smiles,
            resolved_value=None,
            confidence=0.0,
            source="none",
        )

    cid = cids[0]
    compound_data = _pubchem_get_compound(cid)
    result_smiles = canonical or lookup_smiles

    if compound_data:
        return MoleculeResolution(
            input_value=smiles,
            resolved_value=compound_data.get("canonical_smiles") or result_smiles,
            confidence=0.9,
            source="pubchem",
            pubchem_cid=cid,
            canonical_smiles=compound_data.get("canonical_smiles") or result_smiles,
            inchi_key=compound_data.get("inchikey"),
            iupac_name=compound_data.get("iupac_name"),
        )
    else:
        return MoleculeResolution(
            input_value=smiles,
            resolved_value=result_smiles,
            confidence=0.7,
            source="pubchem",
            pubchem_cid=cid,
            canonical_smiles=result_smiles,
        )


def _resolve_single_cid(cid_str: str) -> MoleculeResolution:
    """Resolve a single PubChem CID (passed as string)."""
    try:
        cid = int(cid_str)
    except ValueError:
        return MoleculeResolution(
            input_value=cid_str,
            resolved_value=None,
            confidence=0.0,
            source="none",
        )

    compound_data = _pubchem_get_compound(cid)
    if compound_data is None:
        return MoleculeResolution(
            input_value=cid_str,
            resolved_value=None,
            confidence=0.0,
            source="none",
        )

    canon_smiles = compound_data.get("canonical_smiles")
    if canon_smiles:
        rdkit_canon = canonicalize_smiles(canon_smiles)
        if rdkit_canon:
            canon_smiles = rdkit_canon

    return MoleculeResolution(
        input_value=cid_str,
        resolved_value=compound_data.get("iupac_name") or str(cid),
        confidence=0.95,
        source="pubchem",
        pubchem_cid=cid,
        canonical_smiles=canon_smiles,
        inchi_key=compound_data.get("inchikey"),
        iupac_name=compound_data.get("iupac_name"),
    )


# ---------------------------------------------------------------------------
# Pipeline stages: name lane
# ---------------------------------------------------------------------------


def _clean_key(value: str, ctx: ResolverContext) -> str:
    """Preprocess: salt-stripped, lowercased name used as the synonym lookup key."""
    return clean_compound_name(value).lower()


class ControlCompoundFallback:
    """Prescan short-circuit: known negative controls resolve to themselves."""

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> MoleculeResolution | None:
        if is_control_compound(original):
            return MoleculeResolution(
                input_value=original,
                resolved_value=original.strip().upper(),
                confidence=1.0,
                source="control_detection",
            )
        return None


class PubChemNameFallback:
    """Fallback: resolve a name via PubChem (cleaned, then raw)."""

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> MoleculeResolution | None:
        cleaned = clean_compound_name(original)
        cids = _pubchem_get_cids(cleaned, namespace="name")
        if not cids and cleaned != original.strip():
            cids = _pubchem_get_cids(original.strip(), namespace="name")
        if not cids:
            return None  # let the ChEMBL fallback try

        cid = cids[0]
        compound_data = _pubchem_get_compound(cid)
        if compound_data is None:
            return MoleculeResolution(
                input_value=original,
                resolved_value=cleaned,
                confidence=0.7,
                source="pubchem",
                pubchem_cid=cid,
            )

        canon_smiles = compound_data.get("canonical_smiles")
        if canon_smiles:
            canon_smiles = canonicalize_smiles(canon_smiles) or canon_smiles
        return MoleculeResolution(
            input_value=original,
            resolved_value=compound_data.get("iupac_name") or cleaned,
            confidence=0.9,
            source="pubchem",
            pubchem_cid=cid,
            canonical_smiles=canon_smiles,
            inchi_key=compound_data.get("inchikey"),
            iupac_name=compound_data.get("iupac_name"),
        )


class ChemblFallback:
    """Fallback: resolve a name via ChEMBL when PubChem finds nothing."""

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> MoleculeResolution | None:
        return _resolve_chembl_fallback(original, clean_compound_name(original))


class SmilesFallback:
    """SMILES input: RDKit canonicalize + PubChem (always returns a resolution)."""

    def try_resolve(self, key: str, original: str, ctx: ResolverContext) -> MoleculeResolution:
        return _resolve_single_smiles(original)


class CidFallback:
    """CID input: PubChem property fetch (always returns a resolution)."""

    def try_resolve(self, key: str, original: str, ctx: ResolverContext) -> MoleculeResolution:
        return _resolve_single_cid(original)


molecule_name_pipeline: ResolverPipeline[MoleculeResolution] = ResolverPipeline(
    tool="resolve_molecules",
    result_builder=pubchem_tables.ResultBuilder(
        lambda result, row: row["synonym_original"], canonicalize_smiles
    ),
    preprocessor=_clean_key,
    prescan_fallbacks=[ControlCompoundFallback()],
    local_lookup=pubchem_tables.SynonymLookup(),
    disambiguator=pubchem_tables.synonym_disambiguator,
    enricher=pubchem_tables.CompoundEnricher(canonicalize_smiles),
    fallbacks=[PubChemNameFallback(), ChemblFallback()],
)

molecule_smiles_pipeline: ResolverPipeline[MoleculeResolution] = ResolverPipeline(
    tool="resolve_molecules",
    result_builder=pubchem_tables.ResultBuilder(
        lambda result, row: result.canonical_smiles, canonicalize_smiles
    ),
    preprocessor=pubchem_tables.smiles_key,
    local_lookup=pubchem_tables.CompoundLookup("inchi_key"),
    disambiguator=pubchem_tables.inchi_key_disambiguator,
    fallbacks=[SmilesFallback()],
)

molecule_cid_pipeline: ResolverPipeline[MoleculeResolution] = ResolverPipeline(
    tool="resolve_molecules",
    result_builder=pubchem_tables.ResultBuilder(
        lambda result, row: result.iupac_name or str(row["pubchem_cid"]), canonicalize_smiles
    ),
    preprocessor=pubchem_tables.cid_key,
    local_lookup=pubchem_tables.CompoundLookup("pubchem_cid"),
    disambiguator=pubchem_tables.cid_disambiguator,
    fallbacks=[CidFallback()],
)

_PIPELINES_BY_INPUT_TYPE = {
    "name": molecule_name_pipeline,
    "smiles": molecule_smiles_pipeline,
    "cid": molecule_cid_pipeline,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _builtin_resolve_molecules(
    values: list[str],
    *,
    input_type: Literal["name", "smiles", "cid"] = "name",
    snapshot: str | None = None,
) -> ResolutionReport:
    """Built-in backend: the PubChem tables, then live PubChem (and ChEMBL for
    names) for what they miss."""
    extras = pubchem_tables.extras(snapshot) if values else {}
    return _PIPELINES_BY_INPUT_TYPE[input_type].resolve(values, extras=extras)


register_builtin(
    Backend(
        tool="resolve_molecules",
        resolve=_builtin_resolve_molecules,
        description=(
            "PubChem tables (hf://datasets/epiblastai/polycomb-pubchem): names by "
            "title or synonym, SMILES by InChIKey (needs RDKit), CIDs directly. "
            "Misses: live PubChem, then ChEMBL for names."
        ),
        options=frozenset({"snapshot"}),
    )
)


def resolve_molecules(
    values: list[str],
    input_type: Literal["name", "smiles", "cid"] = "name",
    **options,
) -> ResolutionReport:
    """Resolve small molecule identifiers to canonical structures.

    The work is done by the active backend for this tool (see
    ``polycomb.resolvers.backends``).

    Parameters
    ----------
    values
        Compound names, SMILES strings, or PubChem CID strings.
    input_type
        Type of input: ``"name"``, ``"smiles"``, or ``"cid"``.
    **options
        Backend-specific options. The built-in backend accepts ``snapshot``, a
        build of the PubChem tables to pin to, e.g. ``"pubchem-2026-12-14"``.
        Default: the latest build.

    Returns
    -------
    ResolutionReport
        One ``MoleculeResolution`` per input value.
    """
    if input_type not in _PIPELINES_BY_INPUT_TYPE:
        raise ValueError(
            f"input_type must be one of {tuple(_PIPELINES_BY_INPUT_TYPE)}, got {input_type!r}"
        )
    return run_backend("resolve_molecules", values, options, input_type=input_type)
