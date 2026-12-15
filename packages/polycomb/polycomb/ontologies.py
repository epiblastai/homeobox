"""Ontology term resolution through the EMBL-EBI Ontology Lookup Service (OLS4).

``resolve_ontology_terms(values, ontology)`` resolves free text against any
ontology OLS serves, named by its OLS id or CURIE prefix in any case: ``"CL"``,
``"UBERON"``, ``"NCBITaxon"``, ``"HsapDv"``, ... (see
:mod:`polycomb.ols_ontologies`). A schema's ``OntologyAlignedField`` names the
ontology, so it is all a query needs.

Each distinct value is resolved by the first of:

1. A CURIE of the ontology (``UBERON:0000948``) — looked up directly
   (confidence 1.0, source ``ols_curie``).
2. An exact OLS search within the ontology, keeping only terms the ontology
   defines (not those it imports). A label match wins (1.0, ``ols``), then an
   exact synonym (0.9, ``ols_synonym``); OLS's ranking breaks ties.
3. Otherwise unresolved.

Every result, resolved or not, records the release of the ontology OLS served
(``ontology_release``, ``ontology_release_iri``), fetched once per call. It is
``None`` if OLS could not report it.

Cell lines are not in OLS: see :mod:`polycomb.cell_lines`.
"""

from polycomb.ols import (
    OLSOntology,
    OLSRelease,
    OLSTerm,
    get_ols_children,
    get_ols_ontology,
    get_ols_parents,
    get_ols_release,
    get_ols_term,
    search_ols,
)
from polycomb.resolvers import Disambiguation, ResolverContext, ResolverPipeline
from polycomb.resolvers.backends import Backend, register_builtin, run_backend
from polycomb.types import OntologyResolution, ResolutionReport

# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def _strip_lower(value: str, ctx: ResolverContext) -> str:
    """Preprocess: ontology values are matched case-insensitively, trimmed."""
    return value.strip().lower()


class UnresolvedOntologyBuilder:
    """Build the unresolved stub for a value OLS could not resolve.

    The pipeline has no local lookup, so the builder only ever sees misses.
    """

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> OntologyResolution:
        release: OLSRelease | None = ctx.extras.get("release")
        return OntologyResolution(
            input_value=original,
            resolved_value=None,
            confidence=0.0,
            source="none",
            ontology_name=ctx.extras["ontology"].label,
            ontology_release=release.version if release else None,
            ontology_release_iri=release.version_iri if release else None,
        )


def _defined_by(term: OLSTerm, ontology: OLSOntology) -> bool:
    """Whether ``ontology`` defines ``term`` rather than importing it."""
    if term.is_defining_ontology is not None:
        return term.is_defining_ontology
    prefix = term.obo_id.split(":", 1)[0].lower()
    return ontology.prefix is not None and prefix == ontology.prefix.lower()


class OLSLookup:
    """Resolve one value by CURIE, else by exact label or synonym, within one ontology."""

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> OntologyResolution | None:
        ontology: OLSOntology = ctx.extras["ontology"]
        release: OLSRelease | None = ctx.extras.get("release")
        text = original.strip()

        curie_result = self._resolve_curie(original, ontology, release)
        if curie_result is not None:
            return curie_result

        try:
            candidates = search_ols(text, ontology=ontology.ontology_id, exact=True, rows=10)
        except Exception:
            return None
        candidates = [
            term
            for term in candidates
            if term.obo_id and term.label and not term.is_obsolete and _defined_by(term, ontology)
        ]
        for term in candidates:
            if term.label.strip().lower() == key:
                return _resolution(original, term, 1.0, "ols", ontology, release)
        for term in candidates:
            if key in {syn.strip().lower() for syn in term.synonyms}:
                return _resolution(original, term, 0.9, "ols_synonym", ontology, release)
        return None

    def _resolve_curie(
        self, original: str, ontology: OLSOntology, release: OLSRelease | None
    ) -> OntologyResolution | None:
        text = original.strip()
        if ":" not in text or ontology.prefix is None:
            return None
        if text.split(":", 1)[0].lower() != ontology.prefix.lower():
            return None
        try:
            term = get_ols_term(text)
        except Exception:
            return None
        if term is None or term.is_obsolete:
            return None
        return _resolution(original, term, 1.0, "ols_curie", ontology, release)


def _resolution(
    original: str,
    term: OLSTerm,
    confidence: float,
    source: str,
    ontology: OLSOntology,
    release: OLSRelease | None,
) -> OntologyResolution:
    return OntologyResolution(
        input_value=original,
        resolved_value=term.label,
        confidence=confidence,
        source=source,
        ontology_term_id=term.obo_id,
        ontology_name=ontology.label,
        ontology_release=release.version if release else None,
        ontology_release_iri=release.version_iri if release else None,
    )


ontology_term_pipeline: ResolverPipeline[OntologyResolution] = ResolverPipeline(
    tool="resolve_ontology_terms",
    result_builder=UnresolvedOntologyBuilder(),
    preprocessor=_strip_lower,
    fallbacks=[OLSLookup()],
)


def _release(ontology: str, values: list[str]) -> OLSRelease | None:
    """The release OLS serves, fetched once per call; ``None`` if unavailable."""
    if not values:
        return None
    try:
        return get_ols_release(get_ols_ontology(ontology).ontology_id)
    except Exception:
        return None


def _builtin_resolve_ontology_terms(values: list[str], *, ontology: str) -> ResolutionReport:
    """Built-in backend: OLS4."""
    extras = {"ontology": get_ols_ontology(ontology), "release": _release(ontology, values)}
    return ontology_term_pipeline.resolve(values, tool="resolve_ontology_terms", extras=extras)


register_builtin(
    Backend(
        tool="resolve_ontology_terms",
        resolve=_builtin_resolve_ontology_terms,
        description=(
            "OLS4: CURIEs looked up directly, else an exact label or synonym match "
            "among the terms the ontology defines."
        ),
    )
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_ontology_terms(values: list[str], ontology: str, **options) -> ResolutionReport:
    """Resolve free-text values to terms of one ontology served by OLS4.

    Parameters
    ----------
    values
        Free-text metadata values, or CURIEs of the ontology.
    ontology
        OLS ontology id or CURIE prefix, any case: e.g. ``"CL"``, ``"UBERON"``,
        ``"MONDO"``, ``"NCBITaxon"``, ``"EFO"``, ``"HsapDv"``, ``"MmusDv"``,
        ``"HANCESTRO"``, ``"PATO"``. Raises ``ValueError`` if OLS does not serve it.
    **options
        Backend-specific options. The built-in backend accepts none.

    Returns
    -------
    ResolutionReport
        One ``OntologyResolution`` per input value, its ``ontology_name`` the
        ontology's CURIE prefix (its OLS id if it has none).
    """
    ontology_id = get_ols_ontology(ontology).ontology_id
    return run_backend("resolve_ontology_terms", values, options, ontology=ontology_id)


def get_ontology_term_id(value: str, ontology: str) -> str | None:
    """Convenience: resolve a single value and return just its ontology term ID."""
    result = resolve_ontology_terms([value], ontology).results[0]
    if isinstance(result, OntologyResolution):
        return result.ontology_term_id
    return None


# ---------------------------------------------------------------------------
# Ontology hierarchy navigation (OLS4, ``is_a`` edges)
# ---------------------------------------------------------------------------


def _require_term(term_id: str) -> None:
    """Raise ``ValueError`` unless OLS knows ``term_id``."""
    if ":" not in term_id:
        raise ValueError(
            f"Invalid ontology term ID '{term_id}' — expected CURIE format (e.g. 'CL:0000540')"
        )
    if get_ols_term(term_id) is None:
        raise ValueError(f"Term '{term_id}' not found in OLS")


def _walk(term_id: str, step, max_depth: int | None) -> list[tuple[str, str]]:
    """Breadth-first walk from ``term_id`` along ``step``, closest terms first."""
    found: list[tuple[str, str]] = []
    visited: set[str] = {term_id}
    frontier = [term_id]
    depth = 0
    while frontier and (max_depth is None or depth < max_depth):
        next_frontier: list[str] = []
        for current in frontier:
            for term in step(current):
                if not term.obo_id or term.obo_id in visited:
                    continue
                visited.add(term.obo_id)
                found.append((term.obo_id, term.label))
                next_frontier.append(term.obo_id)
        frontier = next_frontier
        depth += 1
    return found


def get_ontology_ancestors(term_id: str, max_depth: int | None = None) -> list[tuple[str, str]]:
    """Walk up the ontology hierarchy and return ancestors (closest first).

    Each term visited costs one OLS request: bound large walks with ``max_depth``.

    Parameters
    ----------
    term_id
        Ontology term ID (e.g., ``"CL:0000540"``).
    max_depth
        Maximum number of hops upward. ``None`` means no limit.

    Returns
    -------
    list[tuple[str, str]]
        ``(ontology_id, name)`` pairs, closest ancestors first.

    Raises
    ------
    ValueError
        If *term_id* is not a CURIE OLS knows.
    """
    ancestors = _walk(term_id, get_ols_parents, max_depth)
    if not ancestors:
        _require_term(term_id)
    return ancestors


def get_ontology_descendants(term_id: str, max_depth: int | None = None) -> list[tuple[str, str]]:
    """Walk down the ontology hierarchy and return descendants (closest first).

    Each term visited costs one OLS request: bound large walks with ``max_depth``.

    Parameters
    ----------
    term_id
        Ontology term ID.
    max_depth
        Maximum number of hops downward. ``None`` means no limit.

    Returns
    -------
    list[tuple[str, str]]
        ``(ontology_id, name)`` pairs, closest descendants first.

    Raises
    ------
    ValueError
        If *term_id* is not a CURIE OLS knows.
    """
    descendants = _walk(term_id, get_ols_children, max_depth)
    if not descendants:
        _require_term(term_id)
    return descendants


def get_ontology_siblings(term_id: str) -> list[tuple[str, str]]:
    """Return siblings — other children of the same parent(s), excluding self.

    Parameters
    ----------
    term_id
        Ontology term ID.

    Returns
    -------
    list[tuple[str, str]]
        ``(ontology_id, name)`` pairs for sibling terms.

    Raises
    ------
    ValueError
        If *term_id* is not a CURIE OLS knows.
    """
    parents = get_ols_parents(term_id)
    if not parents:
        _require_term(term_id)
    siblings: dict[str, str] = {}
    for parent in parents:
        for child in get_ols_children(parent.obo_id):
            if child.obo_id and child.obo_id != term_id and child.obo_id not in siblings:
                siblings[child.obo_id] = child.label
    return list(siblings.items())
