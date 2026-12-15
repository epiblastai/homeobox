"""Shared resolver framework (see ``specs/resolver-framework.md``)."""

from polycomb.resolvers.pipeline import (
    Disambiguation,
    Disambiguator,
    Enricher,
    Fallback,
    LocalLookup,
    LookupHit,
    PipelineState,
    Preprocessor,
    ResolverContext,
    ResolverPipeline,
    ResultBuilder,
)

__all__ = [
    "Disambiguation",
    "Disambiguator",
    "Enricher",
    "Fallback",
    "LocalLookup",
    "LookupHit",
    "PipelineState",
    "Preprocessor",
    "ResolverContext",
    "ResolverPipeline",
    "ResultBuilder",
]
