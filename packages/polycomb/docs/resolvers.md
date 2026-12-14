# Resolvers

Harmonization repeatedly needs to turn messy, free-text values into canonical identifiers: a gene symbol like `brca2` into an Ensembl ID, a cell-type string into a Cell Ontology term, a compound name into a PubChem CID, a guide sequence into genomic coordinates. The **resolver pipeline** is the shared machinery that does this. Every resolver follows the same staged flow — normalize, look up locally, disambiguate, enrich, fall back to external APIs, cache — so all entity types behave consistently and cache to the same LanceDB reference database.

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
- **Same output, different evidence.** A plugin returns the same result fields, but confidence, `source` values and which inputs resolve can differ from the built-in. The ontology hierarchy helpers (`get_ontology_ancestors` and friends) always read the reference DB, so a backend built on a different ontology release can disagree with them.

## The pipeline

`ResolverPipeline` composes a fixed sequence of stages. Each built-in backend wires up the stages appropriate to its entity (some route inputs to several pipelines, e.g. gene symbols vs. Ensembl IDs) and calls `resolve(values, ...)`. A request flows through:

1. **Preprocess** — normalize each input value (case, whitespace, simple cleanup) into a lookup key.
2. **Deduplicate** — collapse duplicate keys, keeping a map back to the caller's original strings and order.
3. **Prescan fallbacks** — short-circuit values that should never hit the database (e.g. perturbation controls, hardcoded conventions).
4. **Local lookup** — a single batched query against the LanceDB reference tables (the cache).
5. **Disambiguate & build** — pick the best candidate among matches and build a typed resolution object; canonical aliases win over non-canonical.
6. **Enrich** — a batch second pass that fills secondary fields (e.g. attaching a symbol or protein metadata to an ID).
7. **Fallbacks** — for cache misses only, cascade to external APIs in order.
8. **Cache write** — persist freshly resolved values back into LanceDB so the next run is a local hit.
9. **Re-expand & report** — map unique results back to the caller's input order and aggregate statistics into a `ResolutionReport`.

The stages are defined as small protocols — `Preprocessor`, `LocalLookup`, `Disambiguator`, `ResultBuilder`, `Enricher`, `Fallback`, `CacheSink` — so a new entity type is assembled from these parts rather than written from scratch. The framework lives in `polycomb.resolvers`.

A resolution carries the chosen identifier, a `confidence` (1.0 for an exact local hit, lower for fuzzy or API matches, 0.0 for unresolved), a `source` recording provenance (`lancedb`, `pubchem`, `cellosaurus_tables:synonym`, …), and `alternatives` — viable candidates not chosen. A result is **ambiguous** when `alternatives` is non-empty. Unresolved inputs are returned as stubs (`resolved_value=None`, `confidence=0.0`, `source="none"`) rather than dropped, so every input maps to an output.

## The reference database (LanceDB cache)

Resolution is backed by a LanceDB **reference database** — a set of tables that double as the lookup source and the cache. Local lookup is a single batched query against these tables (chunked into ~500-key `IN` queries), which is why bulk resolution is fast and mostly offline. The tables include:

| Table | Holds |
|-------|-------|
| `organisms` | Organism metadata (common/scientific name, Ensembl prefix) |
| `ontology_terms` | Unified ontology terms (cell types, tissues, diseases, …) |
| `guide_rnas` | Guide-RNA resolution cache |

Ontology lookups load their table into in-memory name/synonym indices (cached with `lru_cache`); the others query LanceDB directly. Cell lines resolve against the Cellosaurus tables instead (`cellosaurus_cell_lines` / `cellosaurus_synonyms`, built monthly and published to the Hugging Face dataset `epiblastai/polycomb-cellosaurus`; see `polycomb.cellosaurus_tables`).

The `guide_rnas` table is a true **read-write cache**, including a negative cache: guide resolution runs an expensive BLAT alignment, so both successful coordinates **and** misses (`resolved_value=None`) are written back, so a sequence is never aligned twice. After any resolution with external fallbacks, newly resolved values are written back to the reference DB via the pipeline's cache-write stage; a `CacheSink` returning `None` for a record skips persisting it.

## Fallback APIs

When a value misses the local cache, the built-in backends cascade to external services in a defined order, then cache the result. Calls are wrapped by `polycomb._rate_limit` (a per-endpoint token bucket with exponential-backoff retry on HTTP 429/503):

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
| Guide RNAs | `guide_rnas` cache | UCSC BLAT → Ensembl overlap annotation |
| Cell lines | Cellosaurus tables (`cellosaurus_synonyms`, on Hugging Face): exact, then ignoring punctuation and spaces | *(none — local only)* |
| Ontology terms | `ontology_terms` indices | OLS |

Default rate limits are set per endpoint (e.g. PubChem 5/s, Ensembl 15/s, UniProt 10/s, mygene 10/s, OLS 10/s, NCBI 3/s, UCSC BLAT 1/s). External libraries used include `pubchempy`, `gget` (BLAT), `mygene`, and REST calls to Ensembl, ChEMBL, and OLS.

## Resolver entrypoints

Each function takes a `list[str]` of values and returns a `ResolutionReport`. All of them also accept backend-specific keyword options; the built-ins accept none. The notes describe the built-in backends:

| Function | Resolves to | Notes |
|----------|-------------|-------|
| `resolve_genes(values, organism="human", input_type="auto")` | Ensembl gene ID (+ symbol, NCBI ID) | `input_type` routes symbol vs. Ensembl-ID lanes; `auto` detects per value. |
| `resolve_proteins(values, organism="human", input_type="auto")` | UniProt ID (+ name, gene, sequence) | `input_type` routes name vs. UniProt-accession lanes; `auto` detects per value. Outside human and mouse, accessions come back unresolved (gget cannot look them up). |
| `resolve_molecules(values, input_type="name")` | PubChem CID (+ SMILES, InChIKey, …) | `input_type` is `name`, `smiles`, or `cid`. |
| `resolve_guide_sequences(sequences, organism="human")` | Genomic coordinates + intended gene | BLAT + Ensembl overlap, cached in `guide_rnas`. |
| `resolve_cell_types(values)` | `CL:` term | |
| `resolve_tissues(values)` | `UBERON:` term | |
| `resolve_diseases(values)` | `MONDO:` term | |
| `resolve_organisms(values)` | `NCBITaxon:` term | |
| `resolve_assays(values)` | `EFO:` term | |
| `resolve_cell_lines(values)` | Cellosaurus ID (+ species, disease, …) | Option `snapshot` pins a build, e.g. `cellosaurus-57.0`. Flags problematic lines in `problematic`. |
| `resolve_development_stages(values, organism=None)` | `HsapDv:` / `MmusDv:` term | Pass `organism` to pick the ontology. |
| `resolve_ethnicities(values)` | `HANCESTRO:` term | |
| `resolve_sexes(values)` | `PATO:` term | Hardcoded terms. |

There is one tool per `OntologyEntity` (`ENTITY_TO_TOOL`). `resolve_ontology_terms(values, entity, organism=None)` dispatches to the entity's tool, so an override of e.g. `resolve_cell_types` applies however the entity is resolved, and its report is labelled with that tool's name. `organism` only reaches development-stage backends.

## Registries

`polycomb/registry.py` defines the **authorities** that resolution targets and binds each one to the resolver that fills it. Two enums name the authorities:

- **`OntologyRegistry`** — ontology prefixes that share the unified `ontology_terms` table: `CL` (cell types), `UBERON` (tissues), `MONDO` (diseases), `NCBITaxon` (organisms), `EFO` (assays), `HANCESTRO` (ancestry), `HsapDv`/`MmusDv` (developmental stage).
- **`CrossReferenceDbRegistry`** — external identifier authorities: `ENSEMBL`, `GENCODE`, `NCBI Gene`, `UniProt`, `PubChem`, `Cellosaurus`, `ChEMBL`, `InChI`, plus reference-only ones (`DOI`, `PubMed`, `GenBank`, `RefSeq`, …) that have no resolver.

These map a schema field's declared authority to the right resolution behavior. `ONTOLOGY_BINDINGS` and `CROSSREF_BINDINGS` associate each registry value with a `ResolverBinding` — which resolver `tool` to call, which result field holds the identifier, extra resolver kwargs (e.g. `input_type="ensembl_id"` for `ENSEMBL`), whether organism context is required, and the resolution `mode` (`single` for automatic one-column passes, `custom` for manual handling, `none` for authorities with no resolver). `RESOLVER_TOOLS` is the registry of callable resolver functions (the contracts above) keyed by name; `resolve_development_stages`, `resolve_ethnicities` and `resolve_sexes` are not registered yet, so their authorities stay `custom`.

This binding is what lets harmonization auto-discover resolvable fields from a schema: the `apply_resolution_pass.py --from-schema` mode reads a table's `OntologyAlignedField` / `CrossReferenceField` markers, looks up each field's authority in these bindings, and runs the bound resolver — one pass per resolvable field. See [Curation](curation.md) for how the resulting resolutions become audited table mutations.
