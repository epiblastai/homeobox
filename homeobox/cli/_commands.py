"""Implementations of the ``hox`` subcommands."""

import dataclasses
import fnmatch
import getpass
import os
import re
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from homeobox.cli._atlas import (
    VERSION_TABLE,
    AtlasRef,
    AtlasView,
    connect,
    db_uri_for,
    list_table_names,
    pointer_feature_spaces,
    snapshot_table_versions,
)
from homeobox.cli._config import NAME_RE, AtlasEntry, config_path, load_config, save_config
from homeobox.cli._errors import EXIT_STORAGE, HoxError, unknown
from homeobox.cli._render import MAX_COLUMNS, Output, Truncation
from homeobox.schema.ir import KIND_SECTIONS, SchemaModel, TableDef, dump_yaml, model_to_dict
from homeobox.schema.reconcile import StoredSchema

# ---------------------------------------------------------------------------
# Configuration commands
# ---------------------------------------------------------------------------


def _key_value(text: str, flag: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise HoxError(f"{flag} expects KEY=VALUE, got {text!r}")
    return key, value


def cmd_add(args, out: Output) -> int:
    if not NAME_RE.match(args.name):
        raise HoxError(f"Atlas names may only use letters, digits, '_' and '-': {args.name!r}")
    entries = load_config()
    if args.name in entries and not args.force:
        raise HoxError(f"Atlas {args.name!r} already exists; use --force to replace it.")

    uri = args.uri
    if "://" not in uri:
        uri = os.path.abspath(os.path.expanduser(uri))
    options: dict[str, str] = {}
    if args.endpoint:
        options["endpoint"] = args.endpoint
    if args.region:
        options["region"] = args.region
    if args.anonymous:
        options["skip_signature"] = "true"
    for item in args.option or []:
        key, value = _key_value(item, "--option")
        options[key] = value
    env = dict(_key_value(item, "--secret-from-env") for item in args.secret_from_env or [])
    secrets = {key: getpass.getpass(f"{key}: ") for key in args.secret or []}
    entry = AtlasEntry(name=args.name, uri=uri, options=options, env=env, secrets=secrets)

    if not args.no_verify:
        ref = AtlasRef(args.name, db_uri_for(uri), entry.storage_options())
        try:
            db = connect(ref)
            if VERSION_TABLE not in list_table_names(db):
                raise HoxError(
                    f"{ref.db_uri} has no {VERSION_TABLE} table; is it a homeobox atlas?"
                )
            db.open_table(VERSION_TABLE).count_rows()
        except HoxError:
            raise
        except Exception as e:
            raise HoxError(
                f"Could not open {ref.db_uri}: {e}\nUse --no-verify to add it anyway.",
                EXIT_STORAGE,
            ) from e

    entries[args.name] = entry
    save_config(entries)
    out.text(f"Added {args.name!r} -> {uri} ({config_path()})")
    return 0


def cmd_remove(args, out: Output) -> int:
    entries = load_config()
    if args.name not in entries:
        raise unknown("atlas", args.name, entries)
    del entries[args.name]
    save_config(entries)
    out.text(f"Removed {args.name!r}")
    return 0


def cmd_atlases(args, out: Output) -> int:
    entries = load_config()
    rows = [[e.name, e.uri, e.describe_options()] for e in entries.values()]
    out.rows(["name", "uri", "options"], rows)
    return 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ir_table_for(stored: StoredSchema, lance_or_ir_name: str) -> TableDef | None:
    for table in stored.model.emit_order():
        if lance_or_ir_name in (table.name, stored.lance_table_name(table.name)):
            return table
    return None


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _enums_used(model: SchemaModel, tables: list[TableDef]) -> list:
    names = {n for t in tables for f in t.fields for n in _IDENT.findall(f.type)}
    return [e for e in model.enums if e.name in names]


def _sub_model(model: SchemaModel, table: TableDef) -> SchemaModel:
    section = KIND_SECTIONS[table.base]
    value: Any = table if section == "dataset_table" else (table,)
    return SchemaModel(
        name=model.name, enums=tuple(_enums_used(model, [table])), **{section: value}
    )


def _type_str(t: pa.DataType) -> str:
    if pa.types.is_dictionary(t):
        return f"dictionary<{_type_str(t.value_type)}>"
    if pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t):
        return f"list<{_type_str(t.value_type)}>"
    if pa.types.is_struct(t):
        return "struct<" + ", ".join(f"{f.name}: {_type_str(f.type)}" for f in t) + ">"
    return str(t)


def _arrow_fields(schema: pa.Schema) -> list[dict]:
    out = []
    for f in schema:
        meta = {k.decode(): v.decode() for k, v in (f.metadata or {}).items()}
        out.append(
            {"name": f.name, "type": _type_str(f.type), "nullable": f.nullable, "metadata": meta}
        )
    return out


def _arrow_text(name: str, schema: pa.Schema) -> str:
    lines = [f"{name}:"]
    for f in _arrow_fields(schema):
        line = f"  {f['name']}: {f['type']}"
        if not f["nullable"]:
            line += " not null"
        if f["metadata"]:
            line += "  {" + ", ".join(f"{k}={v}" for k, v in f["metadata"].items()) + "}"
        lines.append(line)
    return "\n".join(lines)


def _count(view: AtlasView, name: str) -> int | None:
    if name not in view.table_names:
        return None
    return view.open(name).count_rows()


def _column_or_error(schema: pa.Schema, name: str) -> pa.Field:
    if name not in schema.names:
        raise unknown("column", name, schema.names)
    return schema.field(name)


# ---------------------------------------------------------------------------
# info / versions / tables
# ---------------------------------------------------------------------------


def _aligned(rows: list[list[str]], indent: str = "  ") -> list[str]:
    if not rows:
        return []
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return [
        indent + "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()
        for r in rows
    ]


def cmd_info(args, view: AtlasView, out: Output) -> int:
    row = view.snapshot_row
    latest = view.latest_row
    roles = view.roles
    changed = view.uncommitted()
    stored = view.stored_schema

    obs = []
    for name in roles.obs:
        if name in view.table_names:
            table = view.open(name)
            spaces = sorted(set(pointer_feature_spaces(table.schema).values()))
            obs.append({"table": name, "rows": table.count_rows(), "feature_spaces": spaces})
    registries = [
        {"feature_space": fs, "table": t, "rows": _count(view, t)}
        for fs, t in sorted(roles.registries.items())
    ] + [
        {"feature_space": None, "table": t, "rows": _count(view, t)}
        for t in roles.unmapped_registries
    ]
    dataset = (
        {"table": roles.dataset, "rows": _count(view, roles.dataset)} if roles.dataset else None
    )
    other = [n for n in view.table_names if roles.of(n) == "other"]
    document = {
        "atlas": view.ref.label,
        "uri": view.ref.db_uri,
        "snapshot": None
        if row is None
        else {
            "version": row["version"],
            "created_at": row["created_at"],
            "total_rows": row["total_rows"],
        },
        "latest_snapshot": latest["version"] if latest else None,
        "uncommitted_changes": [{"table": t, "row_delta": d} for t, d in changed]
        if view.is_latest_snapshot
        else None,
        "schema_ir": None
        if stored is None
        else {"tables": len(stored.model.emit_order()), "enums": len(stored.model.enums)},
        "obs_tables": obs,
        "dataset_table": dataset,
        "feature_spaces": registries,
        "other_tables": len(other),
    }
    if out.fmt == "json":
        out.json(document)
        return 0

    lines = []
    label = view.ref.label
    head = [
        ["atlas", view.ref.db_uri if label in view.ref.db_uri else f"{label}  ({view.ref.db_uri})"]
    ]
    if row is None:
        where = f"latest snapshot: {latest['version']}" if latest else "atlas has no snapshot"
        head.append(["snapshot", f"none, reading live tables ({where})"])
    else:
        text = f"{row['version']} · {row['created_at']} · {row['total_rows']:,} rows"
        if not view.is_latest_snapshot:
            text += f"  (latest is {latest['version']})"
        head.append(["snapshot", text])
    if view.is_latest_snapshot:
        head.append(["changes", view.describe_uncommitted(changed) if changed else "none"])
    if stored is None:
        head.append(["schema", "not stored"])
    else:
        head.append(
            [
                "schema",
                f"stored · {len(stored.model.emit_order())} tables · {len(stored.model.enums)} enums",
            ]
        )
    lines += _aligned(head, indent="")
    lines.append("")
    lines.append("obs tables")
    lines += _aligned(
        [[o["table"], f"{o['rows']:,} rows", ", ".join(o["feature_spaces"])] for o in obs]
    )
    lines.append("dataset table")
    if dataset:
        rows = "missing" if dataset["rows"] is None else f"{dataset['rows']:,} rows"
        lines += _aligned([[dataset["table"], rows]])
    else:
        lines.append("  none")
    lines.append("feature spaces")
    lines += _aligned(
        [
            [
                r["feature_space"] or "(unknown)",
                r["table"],
                "missing" if r["rows"] is None else f"{r['rows']:,} rows",
            ]
            for r in registries
        ]
    ) or ["  none"]
    lines.append(f"other tables: {len(other)} (see `hox tables`)")
    out.text("\n".join(lines))
    return 0


def cmd_versions(args, view: AtlasView, out: Output) -> int:
    all_rows = view.version_rows
    shown = all_rows[: args.n]
    rows = [
        [r["version"], r["created_at"], r["total_rows"], bool(r.get("schema_ir"))] for r in shown
    ]
    out.rows(
        ["version", "created_at", "total_rows", "schema_ir"],
        rows,
        truncation=Truncation(len(shown), len(all_rows), "versions", "use -n N"),
        notes=[] if all_rows else ["The atlas has no snapshots."],
    )
    return 0


def cmd_diff(args, view: AtlasView, out: Output) -> int:
    before = snapshot_table_versions(view.snapshot_at(args.from_version))
    after = snapshot_table_versions(view.snapshot_at(args.to_version))
    rows = []
    for name in sorted(before.keys() | after.keys()):
        if name not in before:
            change = "added"
        elif name not in after:
            change = "removed"
        elif before[name] != after[name]:
            change = "changed"
        else:
            continue
        rows.append([name, change, before.get(name), after.get(name)])
    out.rows(
        ["table", "change", "before", "after"],
        rows,
        meta={"from": args.from_version, "to": args.to_version},
        notes=[] if rows else ["No table version changes."],
    )
    return 0


def cmd_tables(args, view: AtlasView, out: Output) -> int:
    names = view.table_names
    if args.pattern:
        names = [n for n in names if fnmatch.fnmatchcase(n, args.pattern)]
    if args.names_only:
        if out.fmt == "json":
            out.json(names)
        else:
            out.text("\n".join(names))
        return 0
    roles = view.roles
    rows = [[n, roles.of(n), view.open(n).count_rows(), view.source(n)] for n in names]
    out.rows(["table", "role", "rows", "read_at"], rows)
    view.report_uncommitted(names)
    return 0


# ---------------------------------------------------------------------------
# schema / relations
# ---------------------------------------------------------------------------


def cmd_schema(args, view: AtlasView, out: Output) -> int:
    if args.arrow:
        names = [args.table] if args.table else view.table_names
        schemas = {}
        for name in names:
            view.require_table(name)
            schemas[name] = view.open(name).schema
        if out.fmt == "json":
            out.json({n: _arrow_fields(s) for n, s in schemas.items()})
        else:
            out.text("\n\n".join(_arrow_text(n, s) for n, s in schemas.items()))
        return 0

    stored = view.stored_schema
    if stored is None:
        if args.table or args.enum or args.full:
            raise HoxError(
                "The atlas has no stored schema IR; use --arrow to see the Lance schema."
            )
        roles = view.roles
        rows = [
            [n, roles.of(n), len(view.open(n).schema), view.open(n).count_rows()]
            for n in view.table_names
        ]
        out.rows(
            ["table", "role", "columns", "rows"],
            rows,
            notes=["No schema IR stored; summary built from Arrow schemas (see --arrow)."],
        )
        return 0

    model = stored.model
    if args.full:
        _emit_model(model, out)
        return 0
    if args.enum:
        enum = next((e for e in model.enums if e.name == args.enum), None)
        if enum is None:
            raise unknown("enum", args.enum, [e.name for e in model.enums])
        _emit_model(SchemaModel(name=model.name, enums=(enum,)), out)
        return 0
    if args.table:
        table = _ir_table_for(stored, args.table)
        if table is None:
            known = [
                n for t in model.emit_order() for n in {t.name, stored.lance_table_name(t.name)}
            ]
            raise unknown("schema table", args.table, known)
        _emit_model(_sub_model(model, table), out)
        return 0

    rows = []
    described = set()
    ordered = [
        *model.obs_tables,
        *([model.dataset_table] if model.dataset_table else []),
        *model.feature_registry_tables,
        *model.fk_registry_tables,
        *model.other_tables,
    ]
    for table in ordered:
        lance = stored.lance_table_name(table.name)
        described.add(lance)
        n = _count(view, lance)
        rows.append(
            [table.name, lance, table.base, len(table.fields), "missing" if n is None else n]
        )
    notes = []
    if model.enums:
        names = [e.name for e in model.enums]
        listed = ", ".join(names) if len(names) <= 10 else f"{', '.join(names[:10])}, …"
        notes.append(f"{len(names)} enums: {listed}")
    undescribed = [
        n for n in view.table_names if n not in described and view.roles.of(n) != "internal"
    ]
    if undescribed:
        notes.append(f"Not in schema IR: {', '.join(undescribed)}")
    notes.append("Use -t TABLE, --enum NAME or --full for YAML.")
    out.rows(["table", "lance_table", "kind", "fields", "rows"], rows, notes=notes)
    return 0


def _emit_model(model: SchemaModel, out: Output) -> None:
    if out.fmt == "json":
        out.json(model_to_dict(model))
    else:
        out.text(dump_yaml(model))


@dataclasses.dataclass(frozen=True)
class Relation:
    source: str
    field: str
    target: str
    target_field: str | None
    kind: str
    detail: str | None = None

    def row(self) -> list:
        return [self.source, self.field, self.target, self.target_field, self.kind, self.detail]


RELATION_COLUMNS = ["source", "field", "target", "target_field", "kind", "detail"]


def _relations(view: AtlasView) -> tuple[list[Relation], bool]:
    rels: list[Relation] = []
    roles = view.roles
    for obs in roles.obs:
        if obs not in view.table_names:
            continue
        for field, fs in pointer_feature_spaces(view.open(obs).schema).items():
            target = roles.registries.get(fs, "(no registry)")
            rels.append(Relation(obs, field, target, None, "pointer", f"feature_space={fs}"))

    stored = view.stored_schema
    if stored is None:
        return rels, False
    lance = stored.lance_table_name
    for table in stored.model.emit_order():
        for f in table.fields:
            m = f.markers
            if "registry_key" in m:
                p = m["registry_key"]
                rels.append(
                    Relation(
                        lance(table.name),
                        f.name,
                        lance(p["target_schema"]),
                        p.get("target_field", "uid"),
                        "registry_key",
                    )
                )
            if "polymorphic_registry_key" in m:
                p = m["polymorphic_registry_key"]
                for type_value, target in p["variants"].items():
                    rels.append(
                        Relation(
                            lance(table.name),
                            f.name,
                            lance(target),
                            p.get("target_field", "uid"),
                            "polymorphic",
                            f"{p['type_field']}={type_value}",
                        )
                    )
            if "summary" in m:
                p = m["summary"]
                rels.append(
                    Relation(
                        lance(table.name),
                        f.name,
                        lance(p["target_schema"]),
                        p["target_field"],
                        "summary",
                        f"op={p['op']}",
                    )
                )
    return rels, True


def cmd_indexes(args, view: AtlasView, out: Output) -> int:
    if args.table:
        view.require_table(args.table)
    names = [args.table] if args.table else view.table_names
    columns = ["table", "name", "type", "columns", "indexed_rows", "unindexed_rows", "size_bytes"]
    if args.details:
        columns.append("details")
    rows = []
    for name in names:
        for index in view.open(name).list_indices():
            row = [
                name,
                index.name,
                index.index_type,
                ", ".join(index.columns),
                getattr(index, "num_indexed_rows", None),
                getattr(index, "num_unindexed_rows", None),
                getattr(index, "size_bytes", None),
            ]
            if args.details:
                row.append(getattr(index, "index_details", None) or None)
            rows.append(row)
    notes = []
    stale = [f"{r[0]}.{r[1]}" for r in rows if r[5]]
    if stale:
        notes.append(
            f"Unindexed rows in: {', '.join(stale)}. Queries scan those rows until "
            "the table is optimized."
        )
    if not rows:
        notes.append(f"No indexes on {args.table}." if args.table else "No indexes.")
    out.rows(columns, rows, notes=notes, null="")
    view.report_uncommitted(names)
    return 0


def cmd_relations(args, view: AtlasView, out: Output) -> int:
    rels, from_ir = _relations(view)
    if args.table:
        known = set(view.table_names) | {r.source for r in rels} | {r.target for r in rels}
        if args.table not in known:
            raise unknown("table", args.table, known)
        if args.direction == "in":
            rels = [r for r in rels if r.target == args.table]
        elif args.direction == "out":
            rels = [r for r in rels if r.source == args.table]
        else:
            rels = [r for r in rels if args.table in (r.source, r.target)]
    elif args.direction:
        raise HoxError("--in/--out need a TABLE.")
    notes = [] if from_ir else ["No schema IR stored; only pointer relations are shown."]
    out.rows(RELATION_COLUMNS, [r.row() for r in rels], notes=notes, null="")
    return 0


# ---------------------------------------------------------------------------
# show / count / values
# ---------------------------------------------------------------------------


def _default_columns(schema: pa.Schema) -> list[str]:
    flags = [f.name for f in schema if f.name.startswith("has_") and pa.types.is_boolean(f.type)]
    return [n for n in schema.names if n not in flags] + flags


def cmd_show(args, view: AtlasView, out: Output) -> int:
    table = view.open(args.table)
    schema = table.schema
    if args.columns:
        columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        for c in columns:
            _column_or_error(schema, c)
    else:
        columns = _default_columns(schema)
        if not args.all_columns:
            columns = columns[:MAX_COLUMNS]

    if args.tail is not None and args.offset:
        raise HoxError("--offset cannot be combined with --tail.")
    n = args.tail if args.tail is not None else (args.head if args.head is not None else 5)
    total: int | None = None
    offset = args.offset or 0
    if args.tail is not None:
        total = table.count_rows(args.where)
        offset = max(total - n, 0)

    query = table.search()
    if args.where:
        query = query.where(args.where)
    data = query.select(columns).offset(offset).limit(n).to_arrow() if n else None
    records = data.to_pylist() if data is not None else []
    if total is None and (len(records) == n or offset):
        total = table.count_rows(args.where)
    if total is None:
        total = len(records)

    truncation = Truncation(
        shown=len(records),
        total=total,
        hint="use --head N, --tail N, --columns a,b or --all-columns",
        columns_shown=None if args.columns else len(columns),
        columns_total=len(schema),
        first=offset + 1,
    )
    out.rows(
        columns,
        [[r[c] for c in columns] for r in records],
        title=f"{args.table} · {view.source(args.table)}",
        truncation=truncation,
        meta={"table": args.table, "read_at": view.source(args.table)},
    )
    view.report_uncommitted([args.table])
    return 0


def cmd_count(args, view: AtlasView, out: Output) -> int:
    n = view.open(args.table).count_rows(args.where)
    source = view.source(args.table)
    if out.fmt == "json":
        out.json({"table": args.table, "read_at": source, "rows": n})
    elif out.fmt == "tsv":
        out.text(str(n))
    else:
        out.text(f"{args.table}: {n:,} rows ({source})")
    view.report_uncommitted([args.table])
    return 0


def cmd_values(args, view: AtlasView, out: Output) -> int:
    table = view.open(args.table)
    field = _column_or_error(table.schema, args.column)
    if pa.types.is_struct(field.type):
        raise HoxError(f"{args.column} is a struct column; `values` needs a scalar or list column.")
    query = table.search()
    if args.where:
        query = query.where(args.where)
    column = query.select([args.column]).to_arrow().column(args.column)
    is_list = pa.types.is_list(column.type) or pa.types.is_large_list(column.type)
    if is_list:
        column = pc.list_flatten(column)
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    counts = (
        pl.from_arrow(pa.table({"value": column}))
        .group_by("value")
        .len("count")
        .sort(["count", "value"], descending=[True, False], nulls_last=True)
    )
    total = counts.height
    shown = counts.head(args.n)
    rows = [[v, c] for v, c in shown.iter_rows()]

    notes = []
    meta: dict[str, Any] = {
        "table": args.table,
        "column": args.column,
        "read_at": view.source(args.table),
    }
    if is_list:
        notes.append("List column: items are counted.")
    stored = view.stored_schema
    ir_table = _ir_table_for(stored, args.table) if stored else None
    ir_field = (
        next((f for f in ir_table.fields if f.name == args.column), None) if ir_table else None
    )
    if ir_field is not None:
        for enum in _enums_used(stored.model, [dataclasses.replace(ir_table, fields=(ir_field,))]):
            seen = set(counts["value"].drop_nulls().cast(pl.String).to_list())
            unused = [v for v in enum.values.values() if v not in seen]
            meta["enum"] = enum.name
            meta["unused_enum_values"] = unused
            if unused:
                notes.append(f"Unused values of enum {enum.name}: {', '.join(unused)}")
    out.rows(
        ["value", "count"],
        rows,
        title=f"{args.table}.{args.column} · {view.source(args.table)}",
        truncation=Truncation(len(rows), total, "values", "use -n N"),
        notes=notes,
        meta=meta,
    )
    view.report_uncommitted([args.table])
    return 0
