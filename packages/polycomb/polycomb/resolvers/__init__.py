"""Shared resolver framework (see ``specs/resolver-framework.md``)."""

from polycomb.resolvers.pipeline import (
    CacheSink,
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
    "CacheSink",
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
