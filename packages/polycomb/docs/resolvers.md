# Resolvers

Harmonization repeatedly needs to turn messy, free-text values into canonical identifiers: a gene symbol like `brca2` into an Ensembl ID, a cell-type string into a Cell Ontology term, a compound name into a PubChem CID, a guide sequence into genomic coordinates. The **resolver pipeline** is the shared machinery that does this. Every resolver follows the same staged flow — normalize, look up locally, disambiguate, enrich, fall back to external APIs — so all entity types behave consistently.

Resolvers never mutate your tables. They return a `ResolutionReport`; the [curation](curation.md) layer is what applies the resulting changes under audit.

## Contracts and backends

Each public `resolve_*` function is a **contract**: it fixes the arguments, validates them (an unknown `input_type` raises `ValueError`), and promises a `ResolutionReport` with one result of the tool's `Resolution` subtype per input. The work is done by the tool's active **backend**, looked up by tool name when the function is called (`polycomb.resolvers.backends`). Every caller — `RESOLVER_TOOLS`, `apply_resolution_pass.py`, and direct imports — goes through the same backend.

polycomb registers a **built-in** backend for every tool; those are the pipelines described below. An installed package can replace any of them by exposing an entry point in the `polycomb.backends` group:

```toml
[project.entry-points."polycomb.backends"]
bowtie = "my_package.polycomb_plugin:backends"
```

The entry point is a zero-argument function returning a list of `Backend`s. A `Backend` names its `tool`, supplies a `resolve` function that receives the tool's own arguments (`resolve(values, organism=..., input_type=...)`), and declares any backend-specific `options` callers may pass as extra keyword arguments. `Backend.from_pipeline(tool, pipeline)` wraps a single `ResolverPipeline`; a backend that handles only some inputs can hand the rest to `get_builtin(tool)`.

- **Installing activates it.** Plugins load on the first resolver call. Uninstalling restores the built-ins. Two plugins claiming one tool, or a plugin that fails to import, raise an error rather than silently falling back.
- **Checked results.** A backend must return one result per input; passing an option the active backend does not declare raises `TypeError`.
- **See what is active** with `polycomb backends` (`--json` for machine-readable output): every tool, its source (`builtin` or the plugin's entry-point name), description, and accepted options.
- **Same output, different evidence.** A plugin returns the same result fields, but confidence, `source` values and which inputs resolve can differ from the built-in. The ontology hierarchy helpers (`get_ontology_ancestors` and friends) always query OLS, so a backend built on a different ontology release can disagree with them.

## The pipeline

`ResolverPipeline` composes a fixed sequence of stages. Each built-in backend wires up the stages appropriate to its entity (some route inputs to several pipelines, e.g. gene symbols vs. Ensembl IDs) and calls `resolve(values, ...)`. A request flows through:

1. **Preprocess** — normalize each input value (case, whitespace, simple cleanup) into a lookup key.
2. **Deduplicate** — collapse duplicate keys, keeping a map back to the caller's original strings and order.
3. **Prescan fallbacks** — short-circuit values that should never hit the database (e.g. perturbation controls, hardcoded conventions).
4. **Local lookup** — a single batched query against local reference tables (e.g. the Ensembl, PubChem or Cellosaurus tables).
5. **Disambiguate & build** — pick the best candidate among matches and build a typed resolution object; canonical aliases win over non-canonical.
6. **Enrich** — a batch second pass that fills secondary fields (e.g. attaching a symbol or protein metadata to an ID).
7. **Fallbacks** — for local misses only, cascade to external APIs in order.
8. **Re-expand & report** — map unique results back to the caller's input order and aggregate statistics into a `ResolutionReport`.

The stages are defined as small protocols — `Preprocessor`, `LocalLookup`, `Disambiguator`, `ResultBuilder`, `Enricher`, `Fallback` — so a new entity type is assembled from these parts rather than written from scratch. The framework lives in `polycomb.resolvers`.

A resolution carries the chosen identifier, a `confidence` (1.0 for an exact local hit, lower for fuzzy or API matches, 0.0 for unresolved), a `source` recording provenance (`lancedb`, `pubchem`, `cellosaurus_tables:synonym`, …), and `alternatives` — viable candidates not chosen. A result is **ambiguous** when `alternatives` is non-empty. Unresolved inputs are returned as stubs (`resolved_value=None`, `confidence=0.0`, `source="none"`) rather than dropped, so every input maps to an output.

## Local reference tables

Genes, proteins and molecules resolve against their own prebuilt tables, published to Hugging Face (see the table below). Cell lines resolve against the Cellosaurus tables instead (`cellosaurus_cell_lines` / `cellosaurus_synonyms`, built monthly and published to the Hugging Face dataset `epiblastai/polycomb-cellosaurus`; see `polycomb.cellosaurus_tables`). Ontology terms have no local table: they resolve through OLS. Any of the Ensembl, PubChem and Cellosaurus tables can be read from a local copy or other LanceDB URI instead of Hugging Face: see `polycomb references` (`polycomb.references`).

For organisms other than human and mouse, the gget lanes need Ensembl's species name (`danio_rerio`). A scientific name is used as given; a common name such as `zebrafish` is looked up in Ensembl's species list (`/info/species`, fetched once per process), and where several genomes share a name the reference genome wins.

## Fallback APIs

When a value misses the local tables, the built-in backends cascade to external services in a defined order. Calls are wrapped by `polycomb._rate_limit` (a per-endpoint token bucket with exponential-backoff retry on HTTP 429/503):

| Entity | Local source | Fallback order |
|--------|-------------|----------------|
| Genes, human and mouse | Ensembl tables (`ensembl_gene_aliases`, on Hugging Face) | *(none — local only)* |
| Genes (symbol), other organisms | *(none)* | Ensembl via `gget.search` |
| Genes (Ensembl ID), other organisms | *(none)* | `gget.info` |
| Proteins, human and mouse | UniProt tables (`uniprot_protein_aliases`, on Hugging Face) | *(none — local only)* |
| Proteins (name), other organisms | *(none)* | `gget.search` → `gget.info` |
| Proteins (accession), other organisms | *(none)* | *(none — unresolved)* |
| Molecules (name) | PubChem tables (`pubchem_synonyms`, on Hugging Face) | PubChem → ChEMBL |
| Molecules (smiles) | PubChem tables (`pubchem_compounds` by InChIKey, needs RDKit) | RDKit canonicalize → PubChem |
| Molecules (cid) | PubChem tables (`pubchem_compounds`) | PubChem |
| Guide RNAs | *(none)* | UCSC BLAT → Ensembl overlap annotation (slow, see below) |
| Cell lines | Cellosaurus tables (`cellosaurus_synonyms`, on Hugging Face): exact, then ignoring punctuation and spaces | *(none — local only)* |
| Ontology terms | *(none)* | OLS: CURIE lookup, else exact label/synonym search within the ontology |

Default rate limits are set per endpoint (e.g. PubChem 5/s, Ensembl 15/s, UniProt 10/s, mygene 10/s, OLS 10/s, NCBI 3/s, UCSC BLAT 1/s). External libraries used include `pubchempy`, `gget` (BLAT), `mygene`, and REST calls to Ensembl, ChEMBL, and OLS.

**Guide RNAs: use the bowtie plugin for real libraries.** The built-in guide backend aligns every distinct sequence with UCSC BLAT, one request at a time. UCSC rate limits programmatic BLAT severely, and nothing is cached between runs, so a genome-scale library is impractical. The [metadata-servers](https://github.com/epiblastai/metadata-servers) repository provides a bowtie mapping server on Modal and a `polycomb.backends` plugin that replaces the built-in. It maps a whole library in one request, supports older design assemblies (hg19, mm10) and lifts the results to the latest build. Install it into the environment that runs polycomb, then check `polycomb backends`.

## Resolver entrypoints

Each function takes a `list[str]` of values and returns a `ResolutionReport`. All of them also accept backend-specific keyword options; the built-ins accept none unless noted. The notes describe the built-in backends:

| Function | Resolves to | Notes |
|----------|-------------|-------|
| `resolve_genes(values, organism="human", input_type="auto")` | Ensembl gene ID (+ symbol, NCBI ID) | `input_type` routes symbol vs. Ensembl-ID lanes; `auto` detects per value. |
| `resolve_proteins(values, organism="human", input_type="auto")` | UniProt ID (+ name, gene, sequence) | `input_type` routes name vs. UniProt-accession lanes; `auto` detects per value. Outside human and mouse, accessions come back unresolved (gget cannot look them up). |
| `resolve_molecules(values, input_type="name")` | PubChem CID (+ SMILES, InChIKey, …) | `input_type` is `name`, `smiles`, or `cid`. |
| `resolve_guide_sequences(sequences, organism="human")` | Genomic coordinates + intended gene | UCSC BLAT + Ensembl overlap; severely rate limited. Replace with the bowtie plugin from metadata-servers for anything beyond a handful of guides. |
| `resolve_ontology_terms(values, ontology)` | Term of `ontology` (label + CURIE) | `ontology` is any OLS ontology, by OLS id or CURIE prefix in any case: `CL`, `UBERON`, `MONDO`, `NCBITaxon`, `EFO`, `HsapDv`, `HANCESTRO`, `PATO`, …. A CURIE or exact label scores 1.0, an exact synonym 0.9; terms the ontology only imports are skipped. Every result records the ontology release OLS served (`ontology_release`, `ontology_release_iri`), fetched once per call. |
| `resolve_cell_lines(values)` | Cellosaurus ID (+ species, disease, …) | Option `snapshot` pins a build, e.g. `cellosaurus-57.0`. Flags problematic lines in `problematic`. |

The ontologies OLS serves are listed in `polycomb/ols_ontologies.py`, committed to the repository; regenerate it with `scripts/update_ols_ontologies.py` when OLS adds one. `get_ols_ontology(name)` looks one up and raises `ValueError` for a name OLS does not serve.

## Registries

`polycomb/registry.py` defines the **authorities** that resolution targets and binds each one to the resolver that fills it:

- **Ontologies** — any ontology OLS serves. `parse_ontology(name)` returns the `OLSOntology` a schema's `ontology_name` names, and `ontology_binding(ontology)` binds it to `resolve_ontology_terms` with `ontology=<its OLS id>`.
- **`CrossReferenceDbRegistry`** — external identifier authorities: `ENSEMBL`, `GENCODE`, `NCBI Gene`, `UniProt`, `PubChem`, `Cellosaurus`, `ChEMBL`, `InChI`, plus reference-only ones (`DOI`, `PubMed`, `GenBank`, `RefSeq`, …) that have no resolver.

These map a schema field's declared authority to the right resolution behavior. A `ResolverBinding` says which resolver `tool` to call, which result field holds the identifier, extra resolver kwargs (e.g. `input_type="ensembl_id"` for `ENSEMBL`, `ontology="cl"` for `CL`), and the resolution `mode` (`single` for automatic one-column passes, `none` for authorities with no resolver); `CROSSREF_BINDINGS` holds one per cross-reference authority. `RESOLVER_TOOLS` is the registry of callable resolver functions (the contracts above) keyed by name.

This binding is what lets harmonization auto-discover resolvable fields from a schema: the `apply_resolution_pass.py --from-schema` mode reads a table's `OntologyAlignedField` / `CrossReferenceField` markers, looks up each field's authority in these bindings, and runs the bound resolver — one pass per resolvable field. See [Curation](curation.md) for how the resulting resolutions become audited table mutations.
