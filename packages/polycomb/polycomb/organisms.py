"""Organism names given as NCBITaxon CURIEs.

Ontology-aligned ``organism`` columns hold NCBITaxon CURIEs (``NCBITaxon:9606``),
while the resolvers know organisms by name. :func:`organism_name` maps the CURIEs
of the organisms they know by name onto those names.
"""

TAXON_NAMES = {"9606": "human", "10090": "mouse"}


def organism_name(organism: str) -> str:
    """``"human"`` for ``"NCBITaxon:9606"`` (any case), ``"mouse"`` for
    ``"NCBITaxon:10090"``; any other value is returned unchanged."""
    prefix, sep, local = organism.strip().partition(":")
    if sep and prefix.lower() == "ncbitaxon":
        return TAXON_NAMES.get(local.strip(), organism)
    return organism
