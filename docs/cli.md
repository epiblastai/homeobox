# Command Line

`hox` is a read-only command line interface for inspecting homeobox atlases. It is installed with `homeobox`.

```
hox info my_atlas
hox show my_atlas CellIndex --where "cell_line = 'Jurkat'" --columns uid,cell_line
hox schema my_atlas --full > schema.yaml
```

No command writes to an atlas or reads array data from zarr.

## Choosing an atlas

Every navigation command takes an optional `ATLAS` argument first. It is resolved in this order:

1. A name added with `hox add`.
2. Otherwise, a local path or a URI (`./atlas`, `s3://bucket/atlas`, `az://container/atlas`), opened with no stored credentials. `lance_db` is appended if missing.

If `ATLAS` is omitted, `HOX_ATLAS` is used:

```
export HOX_ATLAS=my_atlas
hox tables
hox show CellIndex
```

For commands with an optional second argument (`hox tables [ATLAS] [PATTERN]`, `hox relations [ATLAS] [TABLE]`), a single argument is taken as the atlas if it names a configured atlas or looks like a path or URI, and otherwise as the pattern or table.

## Configuration

```
hox add NAME URI [--endpoint URL] [--region REGION] [--anonymous]
                 [--option KEY=VALUE ...] [--secret-from-env KEY=ENV_VAR ...]
                 [--secret KEY ...] [--no-verify] [--force]
hox remove NAME
hox atlases
```

`--option` values are passed to LanceDB as storage options, so any provider setting works:

```
# Azure, authenticated through the Azure CLI or a managed identity
hox add perturb az://epiblast/polycomb/atlas \
  --option azure_storage_account_name=epiblast --option azure_use_azure_cli=true

# S3-compatible storage with keys read from the environment on each run
hox add r2 s3://bucket/atlas --endpoint https://<account>.r2.cloudflarestorage.com \
  --secret-from-env aws_access_key_id=R2_KEY_ID \
  --secret-from-env aws_secret_access_key=R2_SECRET

# A public bucket
hox add public s3://some-bucket/atlas --region us-east-2 --anonymous
```

Secrets are never accepted as plain flag values. `--secret-from-env` stores the name of an environment variable, and `--secret KEY` prompts for a value. `hox add` tests the connection before writing unless `--no-verify` is given.

Entries are stored in `~/.hox/config` (or `$HOX_CONFIG_DIR/config`), a TOML file written with mode `0600`. `hox atlases` masks secret values.

## Navigation

| Command | Shows |
| --- | --- |
| `hox info [ATLAS]` | Snapshot, uncommitted changes, obs/dataset tables, feature spaces and registries |
| `hox versions [ATLAS] [-n 10]` | Snapshots, newest first |
| `hox diff [ATLAS] --from N --to M` | Tables added, removed or pinned to a different Lance version between two snapshots |
| `hox tables [ATLAS] [PATTERN] [--names-only]` | Tables with role, row count and the version read |
| `hox schema [ATLAS] [-t TABLE \| --enum NAME \| --full] [--arrow]` | Schema IR summary, or YAML for one table, one enum or the whole atlas |
| `hox relations [ATLAS] [TABLE] [--in \| --out]` | Pointer, registry key, polymorphic and summary links between tables |
| `hox indexes [ATLAS] [TABLE] [--details]` | Search indexes with type, columns, indexed and unindexed rows, and size |
| `hox show [ATLAS] TABLE` | Rows (first 5 by default) |
| `hox count [ATLAS] TABLE [--where EXPR]` | Row count |
| `hox values [ATLAS] TABLE COLUMN [-n 20] [--where EXPR]` | Distinct values with counts, and unused enum values |

`hox show` options: `--head N`, `--tail N`, `--offset N`, `--where EXPR` (a SQL filter), `--columns a,b,c` and `--all-columns`.

Common navigation options (`versions` and `diff` accept only the output options):

- `--version N`: read snapshot `N`.
- `--live`: read the current table heads.
- `--format table|json|tsv`
- `--no-truncate`: show full cell values.

## Snapshots

Run `hox diff my_atlas --from 2 --to 3 --format json` to compare the table versions
recorded in snapshots 2 and 3. Each row names a table and its change. The `before`
and `after` fields give its Lance versions, with `null` for an absent table.
The command reads the snapshot records alone and skips unchanged pins. A new
Lance version can reflect maintenance such as compaction, even when row contents
are identical.

Reads go through the latest snapshot. Obs, dataset, registry and `_feature_layouts` tables are read at the versions that snapshot recorded. Other tables are not versioned by snapshots and are read live, labeled `live, not snapshotted`.

An atlas with no snapshots can only be read with `--live`; otherwise commands stop with an error. When reading the latest snapshot, `hox` reports tables that changed since it on stderr:

```
hox: uncommitted changes since snapshot 3: CellIndex (+12,408 rows)
```

## Output size

Output is kept small unless you ask for more:

- Listings have default limits, and a footer says what was left out and how to see it: `rows 1–5 of 408,429 · 12 of 33 columns (use --head N, ...)`.
- Strings are cut to 60 characters, lists to 3 items, and pointers are shown as `<zarr_group [start:end]>`.
- `hox show` displays at most 12 columns unless `--columns` or `--all-columns` is given.
- JSON and TSV output use the same limits. In JSON the footer becomes a `truncated` object; in TSV, titles and footers go to stderr.

Exit codes: `0` success, `1` usage or user error, `2` connection or storage error. Set `HOX_DEBUG=1` to see tracebacks.
