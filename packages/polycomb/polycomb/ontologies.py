"""Ontology term resolution against local LanceDB reference tables.

Covers: cell_type (CL), tissue (UBERON), disease (MONDO), organism (NCBITaxon),
assay (EFO), development_stage (HsapDv/MmusDv), ethnicity (HANCESTRO),
sex (PATO), cell_line (Cellosaurus).

Resolution runs on the shared resolver pipeline (see
``specs/resolver-framework.md``) via three lanes dispatched by entity:

1. Standard ontology terms — in-memory name/synonym indices (exact name → 1.0,
   synonym → 0.9, else unresolved).
2. sex — hardcoded PATO terms.
3. cell_line — Cellosaurus name/synonym indices with an FTS fuzzy fallback (0.7).
"""

import functools
from collections import defaultdict
from enum import StrEnum

import polars as pl
from homeobox.util import sql_escape

from polycomb.metadata_table import (
    CELL_LINE_SYNONYMS_TABLE,
    CELL_LINES_TABLE,
    ONTOLOGY_TERMS_TABLE,
    open_reference_table_or_none,
)
from polycomb.ols import OLSTerm, get_ols_term, search_ols
from polycomb.resolvers import (
    Disambiguation,
    LookupHit,
    ResolverContext,
    ResolverPipeline,
)
from polycomb.resolvers.backends import Backend, register_builtin, run_backend
from polycomb.types import CellLineResolution, OntologyResolution, ResolutionReport


class OntologyEntity(StrEnum):
    """Supported ontology entity types for CELLxGENE-compatible resolution."""

    CELL_TYPE = "cell_type"
    CELL_LINE = "cell_line"
    TISSUE = "tissue"
    DISEASE = "disease"
    ORGANISM = "organism"
    ASSAY = "assay"
    DEVELOPMENT_STAGE = "development_stage"
    ETHNICITY = "ethnicity"
    SEX = "sex"


ENTITY_TO_PREFIXES: dict[OntologyEntity, list[str]] = {
    OntologyEntity.CELL_TYPE: ["CL"],
    OntologyEntity.TISSUE: ["UBERON"],
    OntologyEntity.DISEASE: ["MONDO"],
    OntologyEntity.ORGANISM: ["NCBITaxon"],
    OntologyEntity.ASSAY: ["EFO"],
    OntologyEntity.DEVELOPMENT_STAGE: ["HsapDv", "MmusDv"],
    OntologyEntity.ETHNICITY: ["HANCESTRO"],
}

ENTITY_TO_ONTOLOGY_NAME: dict[OntologyEntity, str] = {
    OntologyEntity.CELL_TYPE: "Cell Ontology",
    OntologyEntity.CELL_LINE: "Cellosaurus",
    OntologyEntity.TISSUE: "UBERON",
    OntologyEntity.DISEASE: "MONDO",
    OntologyEntity.ORGANISM: "NCBITaxon",
    OntologyEntity.ASSAY: "EFO",
    OntologyEntity.DEVELOPMENT_STAGE: "HsapDv",
    OntologyEntity.ETHNICITY: "HANCESTRO",
    OntologyEntity.SEX: "PATO",
}

DEVELOPMENT_STAGE_ORGANISM_PREFIX: dict[str, str] = {
    "human": "HsapDv",
    "homo_sapiens": "HsapDv",
    "mouse": "MmusDv",
    "mus_musculus": "MmusDv",
}

# Hard-coded sex terms (PATO terms are not in the OBO download)
_SEX_TERMS: dict[str, tuple[str, str]] = {
    "female": ("PATO:0000383", "female"),
    "male": ("PATO:0000384", "male"),
    "unknown": ("PATO:0000461", "unknown sex"),
    "other": ("PATO:0000461", "unknown sex"),
}

_ORGANISM_QUERY_ALIASES: dict[str, str] = {
    "human": "Homo sapiens",
    "homo sapiens": "Homo sapiens",
    "homo_sapiens": "Homo sapiens",
    "mouse": "Mus musculus",
    "mus musculus": "Mus musculus",
    "mus_musculus": "Mus musculus",
}


# ---------------------------------------------------------------------------
# Ontology data loading (cached)
# ---------------------------------------------------------------------------


def _get_prefixes(entity: OntologyEntity, organism: str | None = None) -> list[str]:
    """Get the ontology prefix(es) for an entity, considering organism for dev stage."""
    if entity == OntologyEntity.DEVELOPMENT_STAGE and organism:
        prefix = DEVELOPMENT_STAGE_ORGANISM_PREFIX.get(organism.lower())
        if prefix:
            return [prefix]
    prefixes = ENTITY_TO_PREFIXES.get(entity)
    if prefixes is None:
        raise ValueError(f"No ontology prefix mapping for entity {entity}")
    return prefixes


def _empty_ontology_terms_df() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "ontology_term_id": pl.Utf8,
            "name": pl.Utf8,
            "synonyms": pl.Utf8,
            "parent_ids": pl.List(pl.Utf8),
        }
    )


def _empty_cell_lines_df() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "cellosaurus_id": pl.Utf8,
            "cell_line_name": pl.Utf8,
            "species": pl.Utf8,
            "ncbi_taxonomy_id": pl.Int64,
            "disease": pl.Utf8,
            "sex": pl.Utf8,
            "category": pl.Utf8,
        }
    )


@functools.lru_cache(maxsize=32)
def _load_ontology_terms(prefix: str) -> pl.DataFrame:
    """Load all non-obsolete terms for a given ontology prefix. Cached."""
    table = open_reference_table_or_none(ONTOLOGY_TERMS_TABLE)
    if table is None:
        return _empty_ontology_terms_df()
    return (
        table.search()
        .where(
            f"ontology_prefix = '{sql_escape(prefix)}' AND is_obsolete = false",
            prefilter=True,
        )
        .select(["ontology_term_id", "name", "synonyms", "parent_ids"])
        .to_polars()
    )


@functools.lru_cache(maxsize=32)
def _build_name_index(prefix: str) -> dict[str, tuple[str, str]]:
    """Build lowercased name → (ontology_term_id, canonical_name) index."""
    df = _load_ontology_terms(prefix)
    index: dict[str, tuple[str, str]] = {}
    for row in df.iter_rows(named=True):
        key = row["name"].strip().lower()
        if key not in index:
            index[key] = (row["ontology_term_id"], row["name"])
    return index


@functools.lru_cache(maxsize=32)
def _build_synonym_index(prefix: str) -> dict[str, tuple[str, str, str]]:
    """Build lowercased synonym → (ontology_term_id, canonical_name, synonym_original) index."""
    df = _load_ontology_terms(prefix)
    index: dict[str, tuple[str, str, str]] = {}
    for row in df.iter_rows(named=True):
        synonyms = row["synonyms"]
        if not synonyms:
            continue
        for syn in synonyms.split(" | "):
            syn_stripped = syn.strip()
            key = syn_stripped.lower()
            if key not in index:
                index[key] = (row["ontology_term_id"], row["name"], syn_stripped)
    return index


@functools.lru_cache(maxsize=1)
def _load_cell_lines() -> pl.DataFrame:
    """Load all cell lines from the reference DB. Cached."""
    table = open_reference_table_or_none(CELL_LINES_TABLE)
    if table is None:
        return _empty_cell_lines_df()
    return (
        table.search()
        .select(
            [
                "cellosaurus_id",
                "cell_line_name",
                "species",
                "ncbi_taxonomy_id",
                "disease",
                "sex",
                "category",
            ]
        )
        .to_polars()
    )


@functools.lru_cache(maxsize=1)
def _build_cell_line_name_index() -> dict[str, str]:
    """Build lowercased cell line name → cellosaurus_id index."""
    df = _load_cell_lines()
    index: dict[str, str] = {}
    for row in df.iter_rows(named=True):
        key = row["cell_line_name"].strip().lower()
        if key not in index:
            index[key] = row["cellosaurus_id"]
    return index


@functools.lru_cache(maxsize=1)
def _build_cell_line_synonym_index() -> dict[str, str]:
    """Build lowercased synonym → cellosaurus_id index (non-primary names only)."""
    table = open_reference_table_or_none(CELL_LINE_SYNONYMS_TABLE)
    if table is None:
        return {}
    df = (
        table.search()
        .where("is_primary_name = false", prefilter=True)
        .select(["synonym", "cellosaurus_id"])
        .to_polars()
    )
    index: dict[str, str] = {}
    for row in df.iter_rows(named=True):
        key = row["synonym"]  # already lowercased at ingestion
        if key not in index:
            index[key] = row["cellosaurus_id"]
    return index


@functools.lru_cache(maxsize=1)
def _build_cell_line_record_lookup() -> dict[str, dict]:
    """Build cellosaurus_id → row dict for fast metadata retrieval."""
    df = _load_cell_lines()
    return {row["cellosaurus_id"]: row for row in df.iter_rows(named=True)}


def _make_cell_line_resolution(
    input_value: str,
    cellosaurus_id: str,
    confidence: float,
    source: str,
    record_lookup: dict[str, dict],
) -> CellLineResolution:
    """Build a CellLineResolution from a matched cellosaurus_id."""
    rec = record_lookup.get(cellosaurus_id, {})
    return CellLineResolution(
        input_value=input_value,
        resolved_value=rec.get("cell_line_name"),
        confidence=confidence,
        source=source,
        cellosaurus_id=cellosaurus_id,
        cell_line_name=rec.get("cell_line_name"),
        species=rec.get("species"),
        disease=rec.get("disease"),
        sex=rec.get("sex"),
        category=rec.get("category"),
    )


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def _strip_lower(value: str, ctx: ResolverContext) -> str:
    """Preprocess: ontology values are matched case-insensitively, trimmed."""
    return value.strip().lower()


class OntologyTermLookup:
    """In-memory name/synonym index lookup for a fixed entity (from ``ctx.extras``)."""

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        entity = ctx.extras["entity"]
        prefixes = _get_prefixes(entity, ctx.organism)

        name_index: dict[str, tuple[str, str]] = {}
        synonym_index: dict[str, tuple[str, str, str]] = {}
        for prefix in prefixes:
            name_index.update(_build_name_index(prefix))
            synonym_index.update(_build_synonym_index(prefix))

        hits: dict[str, LookupHit | None] = {}
        for key in keys:
            if key in name_index:
                term_id, canonical = name_index[key]
                candidate = {
                    "term_id": term_id,
                    "name": canonical,
                    "confidence": 1.0,
                    "source": "reference_db",
                }
                hits[key] = LookupHit(key=key, candidates=[candidate], source="reference_db")
            elif key in synonym_index:
                term_id, canonical, _syn_original = synonym_index[key]
                candidate = {
                    "term_id": term_id,
                    "name": canonical,
                    "confidence": 0.9,
                    "source": "reference_db_synonym",
                }
                hits[key] = LookupHit(
                    key=key, candidates=[candidate], source="reference_db_synonym"
                )
            else:
                hits[key] = None
        return hits


class SexLookup:
    """Hardcoded PATO sex terms."""

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        hits: dict[str, LookupHit | None] = {}
        for key in keys:
            if key in _SEX_TERMS:
                term_id, label = _SEX_TERMS[key]
                candidate = {
                    "term_id": term_id,
                    "name": label,
                    "confidence": 1.0,
                    "source": "pato_hardcoded",
                }
                hits[key] = LookupHit(key=key, candidates=[candidate], source="pato_hardcoded")
            else:
                hits[key] = None
        return hits


class OntologyResultBuilder:
    """Build an ``OntologyResolution`` (covers standard terms and sex)."""

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> OntologyResolution:
        entity = ctx.extras["entity"]
        ontology_name = ENTITY_TO_ONTOLOGY_NAME.get(entity, entity.value)
        if picked is None or picked.chosen is None:
            return OntologyResolution(
                input_value=original,
                resolved_value=None,
                confidence=0.0,
                source="none",
                ontology_name=ontology_name,
            )
        chosen = picked.chosen
        return OntologyResolution(
            input_value=original,
            resolved_value=chosen["name"],
            confidence=chosen["confidence"],
            source=chosen["source"],
            ontology_term_id=chosen["term_id"],
            ontology_name=ontology_name,
        )


class OLSFallback:
    """Fallback: exact OLS match for standard ontology terms."""

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> OntologyResolution | None:
        entity = ctx.extras["entity"]
        if not isinstance(entity, OntologyEntity):
            return None
        prefixes = _get_prefixes(entity, ctx.organism)
        ontology_name = ENTITY_TO_ONTOLOGY_NAME.get(entity, entity.value)

        curie_result = self._resolve_curie(original, prefixes, ontology_name)
        if curie_result is not None:
            return curie_result

        query = self._query_for_entity(key, original, entity)
        try:
            candidates = [
                term
                for prefix in prefixes
                for term in search_ols(query, ontology=prefix, exact=True, rows=10)
            ]
        except Exception:
            return None

        picked, source, confidence = self._pick_exact_match(candidates, key, original, query)
        if picked is None:
            return None
        return self._resolution(original, picked, confidence, source, ontology_name)

    def _resolve_curie(
        self, original: str, prefixes: list[str], ontology_name: str
    ) -> OntologyResolution | None:
        if ":" not in original:
            return None
        prefix = original.split(":", 1)[0]
        if prefix.lower() not in {allowed.lower() for allowed in prefixes}:
            return None
        try:
            term = get_ols_term(original)
        except Exception:
            return None
        if term is None or term.is_obsolete:
            return None
        return self._resolution(original, term, 1.0, "ols_curie", ontology_name)

    def _query_for_entity(self, key: str, original: str, entity: OntologyEntity) -> str:
        if entity == OntologyEntity.ORGANISM:
            return _ORGANISM_QUERY_ALIASES.get(key, original.strip())
        return original.strip()

    def _pick_exact_match(
        self, candidates: list[OLSTerm], key: str, original: str, query: str
    ) -> tuple[OLSTerm | None, str, float]:
        original_key = original.strip().lower()
        query_key = query.strip().lower()
        fallback_synonym_match: OLSTerm | None = None
        for term in candidates:
            if term.is_obsolete or not term.obo_id or not term.label:
                continue
            label_key = term.label.strip().lower()
            if label_key in {original_key, query_key}:
                return term, "ols", 1.0
            synonym_keys = {syn.strip().lower() for syn in term.synonyms}
            if original_key in synonym_keys:
                return term, "ols_synonym", 0.9
            if query_key in synonym_keys and fallback_synonym_match is None:
                fallback_synonym_match = term
        if fallback_synonym_match is not None:
            return fallback_synonym_match, "ols_synonym", 0.9
        return None, "", 0.0

    def _resolution(
        self,
        original: str,
        term: OLSTerm,
        confidence: float,
        source: str,
        ontology_name: str,
    ) -> OntologyResolution:
        return OntologyResolution(
            input_value=original,
            resolved_value=term.label,
            confidence=confidence,
            source=source,
            ontology_term_id=term.obo_id,
            ontology_name=ontology_name,
        )


class CellLineLookup:
    """Cellosaurus name (1.0) then synonym (0.9) index lookup."""

    def lookup(self, keys: list[str], ctx: ResolverContext) -> dict[str, LookupHit | None]:
        name_index = _build_cell_line_name_index()
        synonym_index = _build_cell_line_synonym_index()

        hits: dict[str, LookupHit | None] = {}
        for key in keys:
            if not key:
                hits[key] = None  # empty input: no lookup, no FTS (see fallback guard)
            elif key in name_index:
                candidate = {
                    "cellosaurus_id": name_index[key],
                    "confidence": 1.0,
                    "source": "reference_db",
                }
                hits[key] = LookupHit(key=key, candidates=[candidate], source="reference_db")
            elif key in synonym_index:
                candidate = {
                    "cellosaurus_id": synonym_index[key],
                    "confidence": 0.9,
                    "source": "reference_db_synonym",
                }
                hits[key] = LookupHit(
                    key=key, candidates=[candidate], source="reference_db_synonym"
                )
            else:
                hits[key] = None
        return hits


class CellLineFTSFallback:
    """Fallback: full-text fuzzy search over the synonym table (confidence 0.7)."""

    def try_resolve(
        self, key: str, original: str, ctx: ResolverContext
    ) -> CellLineResolution | None:
        if not original.strip():
            return None  # empty input stays unresolved
        record_lookup = _build_cell_line_record_lookup()
        fts_table = open_reference_table_or_none(CELL_LINE_SYNONYMS_TABLE)
        if fts_table is None:
            return None
        try:
            fts_results = fts_table.search(original.strip(), query_type="fts").limit(5).to_polars()
        except Exception:
            return None
        if fts_results.is_empty():
            return None
        top_id = fts_results.row(0, named=True)["cellosaurus_id"]
        return _make_cell_line_resolution(original, top_id, 0.7, "reference_db_fts", record_lookup)


class CellLineResultBuilder:
    """Build a ``CellLineResolution`` from a matched cellosaurus_id, or a stub."""

    def build(
        self, key: str, original: str, picked: Disambiguation | None, ctx: ResolverContext
    ) -> CellLineResolution:
        if picked is None or picked.chosen is None:
            return CellLineResolution(
                input_value=original, resolved_value=None, confidence=0.0, source="none"
            )
        chosen = picked.chosen
        return _make_cell_line_resolution(
            original,
            chosen["cellosaurus_id"],
            chosen["confidence"],
            chosen["source"],
            _build_cell_line_record_lookup(),
        )


ontology_term_pipeline: ResolverPipeline[OntologyResolution] = ResolverPipeline(
    tool="resolve_ontology_terms",
    result_builder=OntologyResultBuilder(),
    preprocessor=_strip_lower,
    local_lookup=OntologyTermLookup(),
    fallbacks=[OLSFallback()],
)

sex_pipeline: ResolverPipeline[OntologyResolution] = ResolverPipeline(
    tool="resolve_ontology_terms",
    result_builder=OntologyResultBuilder(),
    preprocessor=_strip_lower,
    local_lookup=SexLookup(),
)

cell_line_pipeline: ResolverPipeline[CellLineResolution] = ResolverPipeline(
    tool="resolve_cell_lines",
    result_builder=CellLineResultBuilder(),
    preprocessor=_strip_lower,
    local_lookup=CellLineLookup(),
    fallbacks=[CellLineFTSFallback()],
)


# ---------------------------------------------------------------------------
# Built-in backends, one per entity tool
# ---------------------------------------------------------------------------


# One public tool per entity. Its backend is looked up by this name, so an
# override applies whether callers use the wrapper or resolve_ontology_terms.
ENTITY_TO_TOOL: dict[OntologyEntity, str] = {
    OntologyEntity.CELL_TYPE: "resolve_cell_types",
    OntologyEntity.CELL_LINE: "resolve_cell_lines",
    OntologyEntity.TISSUE: "resolve_tissues",
    OntologyEntity.DISEASE: "resolve_diseases",
    OntologyEntity.ORGANISM: "resolve_organisms",
    OntologyEntity.ASSAY: "resolve_assays",
    OntologyEntity.DEVELOPMENT_STAGE: "resolve_development_stages",
    OntologyEntity.ETHNICITY: "resolve_ethnicities",
    OntologyEntity.SEX: "resolve_sexes",
}

_ENTITY_DESCRIPTIONS: dict[OntologyEntity, str] = {
    OntologyEntity.SEX: "Hardcoded PATO sex terms.",
    OntologyEntity.CELL_LINE: (
        "Reference DB Cellosaurus names and synonyms, then full-text search (0.7)."
    ),
}


def _register_builtin_ontology_backend(entity: OntologyEntity) -> None:
    tool = ENTITY_TO_TOOL[entity]
    if entity == OntologyEntity.SEX:
        pipeline: ResolverPipeline = sex_pipeline
    elif entity == OntologyEntity.CELL_LINE:
        pipeline = cell_line_pipeline
    else:
        pipeline = ontology_term_pipeline

    def resolve(values: list[str], *, organism: str | None = None) -> ResolutionReport:
        return pipeline.resolve(values, tool=tool, organism=organism, extras={"entity": entity})

    prefixes = "/".join(ENTITY_TO_PREFIXES.get(entity, []))
    description = _ENTITY_DESCRIPTIONS.get(
        entity, f"Reference DB {prefixes} names and synonyms, then OLS."
    )
    register_builtin(Backend(tool=tool, resolve=resolve, description=description))


for _entity in OntologyEntity:
    _register_builtin_ontology_backend(_entity)


def _run_ontology_backend(
    entity: OntologyEntity, values: list[str], options: dict, organism: str | None = None
) -> ResolutionReport:
    arguments = {"organism": organism} if organism is not None else {}
    return run_backend(ENTITY_TO_TOOL[entity], values, options, **arguments)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def resolve_ontology_terms(
    values: list[str],
    entity: OntologyEntity,
    organism: str | None = None,
    min_similarity: float = 0.8,
    **options,
) -> ResolutionReport:
    """Resolve free-text values to ontology terms with CELLxGENE-compatible IDs.

    Dispatches to the entity's own tool (see ``ENTITY_TO_TOOL``), whose active
    backend does the work (see ``polycomb.resolvers.backends``). The report is
    labelled with that tool's name.

    Parameters
    ----------
    values
        Free-text metadata values.
    entity
        Which ontology entity to resolve against.
    organism
        Organism context. Used for development_stage, ignored for other entities.
    min_similarity
        Minimum fuzzy match score (0-1) to accept a match. Currently unused
        since resolution is exact name/synonym only, kept for API compatibility.
    **options
        Backend-specific options. The built-in backends accept none.

    Returns
    -------
    ResolutionReport
        One ``OntologyResolution`` per input value (``CellLineResolution`` for
        cell lines).
    """
    entity = OntologyEntity(entity)
    if entity != OntologyEntity.DEVELOPMENT_STAGE:
        organism = None
    return _run_ontology_backend(entity, values, options, organism=organism)


def get_ontology_term_id(
    value: str,
    entity: OntologyEntity,
    organism: str | None = None,
) -> str | None:
    """Convenience: resolve a single value and return just the ontology term ID."""
    report = resolve_ontology_terms([value], entity, organism)
    r = report.results[0]
    if isinstance(r, OntologyResolution):
        return r.ontology_term_id
    return None


# ---------------------------------------------------------------------------
# Per-entity tools
# ---------------------------------------------------------------------------


def resolve_cell_types(values: list[str], **options) -> ResolutionReport:
    """Resolve cell type names to Cell Ontology (CL) terms."""
    return _run_ontology_backend(OntologyEntity.CELL_TYPE, values, options)


def resolve_tissues(values: list[str], **options) -> ResolutionReport:
    """Resolve tissue names to UBERON terms."""
    return _run_ontology_backend(OntologyEntity.TISSUE, values, options)


def resolve_diseases(values: list[str], **options) -> ResolutionReport:
    """Resolve disease names to MONDO terms."""
    return _run_ontology_backend(OntologyEntity.DISEASE, values, options)


def resolve_organisms(values: list[str], **options) -> ResolutionReport:
    """Resolve organism names to NCBITaxon terms."""
    return _run_ontology_backend(OntologyEntity.ORGANISM, values, options)


def resolve_assays(values: list[str], **options) -> ResolutionReport:
    """Resolve assay names to EFO terms."""
    return _run_ontology_backend(OntologyEntity.ASSAY, values, options)


def resolve_cell_lines(values: list[str], **options) -> ResolutionReport:
    """Resolve cell line names to Cellosaurus cell line records."""
    return _run_ontology_backend(OntologyEntity.CELL_LINE, values, options)


def resolve_development_stages(
    values: list[str], organism: str | None = None, **options
) -> ResolutionReport:
    """Resolve development stages to HsapDv / MmusDv terms.

    Pass ``organism``: it selects HsapDv or MmusDv. Without it both are
    searched and wrong matches are possible.
    """
    return _run_ontology_backend(
        OntologyEntity.DEVELOPMENT_STAGE, values, options, organism=organism
    )


def resolve_ethnicities(values: list[str], **options) -> ResolutionReport:
    """Resolve self-reported ethnicity to HANCESTRO terms."""
    return _run_ontology_backend(OntologyEntity.ETHNICITY, values, options)


def resolve_sexes(values: list[str], **options) -> ResolutionReport:
    """Resolve sex labels to PATO terms."""
    return _run_ontology_backend(OntologyEntity.SEX, values, options)


# ---------------------------------------------------------------------------
# Ontology hierarchy navigation
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=32)
def _build_term_lookup(prefix: str) -> dict[str, dict]:
    """Build term_id → {name, parent_ids} lookup from cached terms."""
    df = _load_ontology_terms(prefix)
    lookup: dict[str, dict] = {}
    for row in df.iter_rows(named=True):
        lookup[row["ontology_term_id"]] = {
            "name": row["name"],
            "parent_ids": row["parent_ids"],
        }
    return lookup


@functools.lru_cache(maxsize=32)
def _build_children_index(prefix: str) -> dict[str, list[str]]:
    """Build reverse index: parent_id → [child_ids]."""
    lookup = _build_term_lookup(prefix)
    children: dict[str, list[str]] = defaultdict(list)
    for term_id, info in lookup.items():
        for pid in info["parent_ids"]:
            children[pid].append(term_id)
    return dict(children)


def _prefix_from_term_id(term_id: str) -> str:
    """Extract ontology prefix from a CURIE, e.g. 'CL:0000540' → 'CL'."""
    if ":" not in term_id:
        raise ValueError(
            f"Invalid ontology term ID '{term_id}' — expected CURIE format (e.g. 'CL:0000540')"
        )
    return term_id.split(":")[0]


def get_ontology_ancestors(
    term_id: str,
    entity: OntologyEntity,
    organism: str | None = None,
    max_depth: int | None = None,
) -> list[tuple[str, str]]:
    """Walk up the ontology hierarchy and return ancestors (closest first).

    Parameters
    ----------
    term_id
        Ontology term ID (e.g., ``"CL:0000540"``).
    entity
        Which ontology to query.
    organism
        Organism context (usually ``None``).
    max_depth
        Maximum number of hops upward. ``None`` means no limit.

    Returns
    -------
    list[tuple[str, str]]
        ``(ontology_id, name)`` pairs, closest ancestors first.

    Raises
    ------
    ValueError
        If *term_id* is not found in the ontology.
    """
    prefix = _prefix_from_term_id(term_id)
    lookup = _build_term_lookup(prefix)
    if term_id not in lookup:
        raise ValueError(f"Term '{term_id}' not found in {entity.value} ontology")

    ancestors: list[tuple[str, str]] = []
    visited: set[str] = {term_id}
    frontier: list[str] = list(lookup[term_id]["parent_ids"])
    depth = 0

    while frontier:
        if max_depth is not None and depth >= max_depth:
            break
        next_frontier: list[str] = []
        for pid in frontier:
            if pid in visited or pid not in lookup:
                continue
            visited.add(pid)
            ancestors.append((pid, lookup[pid]["name"]))
            next_frontier.extend(lookup[pid]["parent_ids"])
        frontier = next_frontier
        depth += 1

    return ancestors


def get_ontology_descendants(
    term_id: str,
    entity: OntologyEntity,
    organism: str | None = None,
    max_depth: int | None = None,
) -> list[tuple[str, str]]:
    """Walk down the ontology hierarchy and return descendants (closest first).

    Parameters
    ----------
    term_id
        Ontology term ID.
    entity
        Which ontology to query.
    organism
        Organism context (usually ``None``).
    max_depth
        Maximum number of hops downward. ``None`` means no limit.

    Returns
    -------
    list[tuple[str, str]]
        ``(ontology_id, name)`` pairs, closest descendants first.

    Raises
    ------
    ValueError
        If *term_id* is not found in the ontology.
    """
    prefix = _prefix_from_term_id(term_id)
    lookup = _build_term_lookup(prefix)
    if term_id not in lookup:
        raise ValueError(f"Term '{term_id}' not found in {entity.value} ontology")

    children_index = _build_children_index(prefix)

    descendants: list[tuple[str, str]] = []
    visited: set[str] = {term_id}
    frontier: list[str] = children_index.get(term_id, [])
    depth = 0

    while frontier:
        if max_depth is not None and depth >= max_depth:
            break
        next_frontier: list[str] = []
        for cid in frontier:
            if cid in visited or cid not in lookup:
                continue
            visited.add(cid)
            descendants.append((cid, lookup[cid]["name"]))
            next_frontier.extend(children_index.get(cid, []))
        frontier = next_frontier
        depth += 1

    return descendants


def get_ontology_siblings(
    term_id: str,
    entity: OntologyEntity,
    organism: str | None = None,
) -> list[tuple[str, str]]:
    """Return siblings — other children of the same parent(s), excluding self.

    Parameters
    ----------
    term_id
        Ontology term ID.
    entity
        Which ontology to query.
    organism
        Organism context (usually ``None``).

    Returns
    -------
    list[tuple[str, str]]
        ``(ontology_id, name)`` pairs for sibling terms.

    Raises
    ------
    ValueError
        If *term_id* is not found in the ontology.
    """
    prefix = _prefix_from_term_id(term_id)
    lookup = _build_term_lookup(prefix)
    if term_id not in lookup:
        raise ValueError(f"Term '{term_id}' not found in {entity.value} ontology")

    children_index = _build_children_index(prefix)
    parents = lookup[term_id]["parent_ids"]

    siblings: dict[str, str] = {}
    for pid in parents:
        for cid in children_index.get(pid, []):
            if cid != term_id and cid not in siblings and cid in lookup:
                siblings[cid] = lookup[cid]["name"]

    return list(siblings.items())
