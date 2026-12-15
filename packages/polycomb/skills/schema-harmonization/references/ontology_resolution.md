# Ontology resolution

Resolve free-text biological metadata to ontology term **CURIEs** (`CL:0000084`, `NCBITaxon:9606`). These values live in obs / cell-index tables whose fields are marked `OntologyAlignedField` (or `CrossReferenceField` for cell lines) in the target schema — typically `cell_type`, `tissue`, `disease`, `organism`, `assay`, `development_stage`, `ethnicity`, `sex`, `cell_line`.

## Task description

The expected input is a LanceDB URL and table name along with a target homeobox schema YAML IR. The table name must correspond to one of the schema classes, modulo any feature-space suffixes.

A schema marks an ontology field with `OntologyAlignedField.declare(ontology_name="CL")` (or `CrossReferenceField.declare(database_name="Cellosaurus")` for cell lines). The column holds the term's CURIE, and only terms of that one ontology. There is no separate label column, so resolution is an **in-place canonicalization**: raw value → CURIE in the same column. The original labels stay in the earlier table versions, since curation ops only append new versions; a CURIE's label is one OLS lookup away (`polycomb.ols.get_ols_term`).

Every ontology field resolves with one tool, `resolve_ontology_terms(values, ontology)`, which searches the named ontology on the EMBL-EBI Ontology Lookup Service (OLS4). `ontology` is the schema marker's `ontology_name`: any ontology OLS serves, by OLS id or CURIE prefix in any case (`CL`, `UBERON`, `MONDO`, `NCBITaxon`, `EFO`, `HsapDv`, `MmusDv`, `HANCESTRO`, `PATO`, …; the full list is `polycomb/ols_ontologies.py`). Cell lines are not in OLS: they resolve with `resolve_cell_lines` against the Cellosaurus tables, and the `cell_line` column holds the Cellosaurus accession (`CVCL_0030`, `--resolution-field-name cellosaurus_id`). An accession resolves to itself, so re-running the pass changes nothing.

| Schema field | Ontology / authority | Resolver tool |
|---|---|---|
| `cell_type` | CL | `resolve_ontology_terms`, `ontology="CL"` |
| `tissue` | UBERON | `resolve_ontology_terms`, `ontology="UBERON"` |
| `disease` | MONDO | `resolve_ontology_terms`, `ontology="MONDO"` |
| `organism` | NCBITaxon | `resolve_ontology_terms`, `ontology="NCBITaxon"` |
| `assay` | EFO | `resolve_ontology_terms`, `ontology="EFO"` |
| `development_stage` | HsapDv / MmusDv | `resolve_ontology_terms`, `ontology="HsapDv"` or `"MmusDv"` |
| `ethnicity` | HANCESTRO | `resolve_ontology_terms`, `ontology="HANCESTRO"` |
| `sex` | PATO | `resolve_ontology_terms`, `ontology="PATO"` |
| `cell_line` | Cellosaurus | `resolve_cell_lines` |

Each tool runs its active backend; `polycomb backends` shows which. The matching described here is the built-in backends'.

## Resolution Strategy

Each entry maps onto the single-column script exactly like gene symbols: one column, one `--resolution-field-name ontology_term_id`, one `ReplaceValue` pass.

1. **Resolution succeeds** (`ontology_term_id` is not None) → write the term's CURIE into the same column. A CURIE of the ontology (`UBERON:0000948`) or an exact label match scores 1.0, an exact synonym 0.9 (`human` → `NCBITaxon:9606`, `European` → `HANCESTRO:0005`). A column that already holds CURIEs resolves to itself, so re-running a pass changes nothing. Only terms the ontology defines count, not those it imports from other ontologies. Every result records the release OLS served (`ontology_release`, e.g. `2026-11-13`, and `ontology_release_iri`); OLS reloads ontologies daily, so record it alongside the pass if reproducibility matters.
2. **Resolution fails** (`ontology_term_id` is None) → keep the original value in the column, so a partly resolved column mixes CURIEs and raw text. The script reports the unresolved values. No-op pairs (CURIE already equals the distinct raw value) emit no `ReplaceValue` op.
3. **No value** → leave the cell null. Dataset-specific labels (cluster IDs, `"Unknown"`, `"Other"`) are not ontology terms and stay as-is, unresolved.

## Rules

- **Canonicalize in place.** The schema column holds the CURIE; resolve raw → CURIE in the same `--column` with `--resolution-field-name ontology_term_id`. No label column, no `_ontology_id` suffix.
- **Organism as a taxon CURIE.** `organism` holds `NCBITaxon:9606` / `NCBITaxon:10090`, not `"human"` or `"Homo sapiens"`. The gene, protein, guide and assembly helpers accept those two CURIEs as `organism`.
- **One ontology per column.** A column only holds terms of the ontology its marker names. A value from elsewhere stays as it is, unresolved.
- **The schema picks the ontology.** `development_stage` declares `HsapDv` or `MmusDv`; there is no organism argument. A mixed-organism table needs its rows split by organism, or explicit ops for the other organism's stages.
- **Matching is exact.** No fuzzy matching: near-misses come back unresolved for you to fix with explicit ops.
- **Review fuzzy cell-line matches.** Cell lines match the Cellosaurus tables: exact name or accession (1.0) → exact synonym (0.9) → the same with punctuation and spaces ignored (0.8); several lines tying for best get 0.7 and list the rest in `alternatives`. Spot-check anything below 0.9, and check `problematic`: Cellosaurus flags misidentified or contaminated lines there.
- **Assay rarely matches EFO verbatim.** GEO assay strings (`"Smart-seq2"`, `"10x v3"`) often miss EFO terms. Investigate failures and normalize near-misses with an explicit `ReplaceValue`/`SetColumn` before re-resolving, rather than accepting a low resolution rate.
- **Healthy is not a disease.** `normal` / `healthy` are not MONDO terms, so a MONDO pass leaves them unresolved, and they stay as they are. Do not map them to a term of another ontology (such as CELLxGENE's `PATO:0000461`).
- **Don't touch control fields.** `is_negative_control` / `negative_control_type` are perturbation-level concepts owned by the perturbation resolvers — never derive them from ontology columns.
- **Hierarchy navigation for near-misses.** Use `get_ontology_descendants` / `get_ontology_ancestors` / `get_ontology_siblings` (OLS, one request per term visited: pass `max_depth`) to locate the correct term when a label is close but not exact, then encode the fix as a `ReplaceValue` to its CURIE.

## Running from the schema (script)

`--from-schema` plans one pass per ontology-aligned or cross-referenced field of the table, each searching the ontology its marker names, and skips schema fields the table has no column for:

```bash
python skills/schema-harmonization/scripts/apply_resolution_pass.py \
  <path/to/lance_db> --table CellIndex --schema schema.yaml --from-schema --dry-run
```

`--organism` / `--input-type` reach only the tools that take them (genes, proteins, guides); ontology passes ignore them.

## Running one field (script)

```bash
python skills/schema-harmonization/scripts/apply_resolution_pass.py \
  <path/to/lance_db> \
  --table <table> \
  --tool resolve_ontology_terms \
  --ontology CL \
  --column cell_type \
  --resolution-field-name ontology_term_id \
  --reason "canonicalize cell types to Cell Ontology CURIEs" \
  --dry-run
```

Repeat per field, swapping `--ontology`/`--column`. Each is its own logical step; they may share one transaction only if you build the ops in Python (the script applies one pass at a time). The script prints resolved/unresolved counts and a sample of unresolved values — review those before re-running without `--dry-run`.

## Running in Python

```python
import lancedb
from polycomb import (
    resolve_ontology_terms,
    CurationApplicator,
    CurationTransaction,
    default_audit_db_path,
)

lance_path = "<path/to/lance_db>"
table_name = "<table>"
column = "development_stage"
table = lancedb.connect(lance_path).open_table(table_name)

distinct = list(dict.fromkeys(v for v in table.to_arrow().column(column).to_pylist() if v))
report = resolve_ontology_terms(distinct, "HsapDv")
ops = report.propose_column_replacements(
    distinct,
    column=column,
    reason="canonicalize development stage to HsapDv",
    resolution_field_name="ontology_term_id",
)

applicator = CurationApplicator(lance_path, audit_db_path=default_audit_db_path(lance_path))
try:
    result = applicator.apply(
        CurationTransaction(table_name=table_name, changes=ops),
        allowed_columns={column},
    )
finally:
    applicator.close()
```

To look a term up by hand, `search_ols` in `polycomb.ols` queries OLS4 directly, fuzzy by default: search the ontology for the raw label, then feed the chosen term's CURIE (`obo_id`) into explicit `ReplaceValue`/`SetColumn` ops.

```python
from polycomb.ols import search_ols

hits = search_ols("activated T cell", ontology="cl")  # ontology=None searches all ontologies
for term in hits:  # ranked by OLS4 relevance; is_defining_ontology=False marks imports
    print(term.obo_id, term.label)
```

## Sequencing

- **Align before resolving.** The script resolves and writes back within the **same** `--column`, so first bring each raw label column to its schema field name with a `schema_align` `RenameColumn` transaction, then run the pass on the schema column.
- **Near-misses are explicit ops, not script fallbacks.** `ReplaceValue` maps one `old_value` to one `new_value`. For abbreviations (`"T-cell"` → `"T cell"`), qualifier stripping (`"CD4+ T cell (activated)"`), or assay normalization, add explicit `ReplaceValue`/`SetColumn` ops — before the pass to fix the input, or after to correct a stubborn label — so every normalization lands in the audit trail. A fix after the pass writes the CURIE.
- **Leftover raw columns are dropped at finalization.** Any raw column that maps to no schema field is removed by `DropColumn` in the finalization step, not during resolution.
