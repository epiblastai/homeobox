"""Cell line resolution against the Cellosaurus tables.

Cellosaurus is not served by OLS, so cell lines do not go through
:func:`polycomb.ontologies.resolve_ontology_terms`. The built-in backend reads
the Cellosaurus tables (``polycomb.cellosaurus_tables``): exact names,
accessions and synonyms, then punctuation-insensitive matches.
"""

from polycomb import cellosaurus_tables
from polycomb.resolvers import ResolverPipeline
from polycomb.resolvers.backends import Backend, register_builtin, run_backend
from polycomb.types import CellLineResolution, ResolutionReport

cell_line_pipeline: ResolverPipeline[CellLineResolution] = ResolverPipeline(
    tool="resolve_cell_lines",
    result_builder=cellosaurus_tables.ResultBuilder(),
    preprocessor=cellosaurus_tables.key,
    local_lookup=cellosaurus_tables.SynonymLookup(),
    disambiguator=cellosaurus_tables.CellLineDisambiguator(),
    enricher=cellosaurus_tables.CellLineEnricher(),
)


def _builtin_resolve_cell_lines(
    values: list[str], *, snapshot: str | None = None
) -> ResolutionReport:
    """Built-in backend: the Cellosaurus tables."""
    extras = cellosaurus_tables.extras(snapshot) if values else {}
    return cell_line_pipeline.resolve(values, tool="resolve_cell_lines", extras=extras)


register_builtin(
    Backend(
        tool="resolve_cell_lines",
        resolve=_builtin_resolve_cell_lines,
        description=(
            "Cellosaurus tables (hf://datasets/epiblastai/polycomb-cellosaurus): names, "
            "accessions and synonyms, exactly, then with punctuation and spaces ignored."
        ),
        options=frozenset({"snapshot"}),
    )
)


def resolve_cell_lines(values: list[str], **options) -> ResolutionReport:
    """Resolve cell line names to Cellosaurus cell line records.

    The built-in backend reads the Cellosaurus tables (see
    ``polycomb.cellosaurus_tables``) and accepts ``snapshot``, a build of them
    to pin to, e.g. ``"cellosaurus-57.0"``. Default: the latest build.
    """
    return run_backend("resolve_cell_lines", values, options)
