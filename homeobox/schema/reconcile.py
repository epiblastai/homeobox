"""Reconcile a declared schema IR against the live Arrow schemas of an atlas.

An atlas stores its schema IR in each ``atlas_versions`` snapshot row. Only part
of the IR can be recomputed from LanceDB: field names, order and types come
from the Arrow schemas, pointer feature spaces from Arrow field metadata, and
the feature-space -> registry mapping from the snapshot record. Everything else
(docs, enums, foreign keys, ontology / cross-reference markers, summaries,
computed fields, constraints, defaults, table kinds, tables that were never
materialised) has no Arrow representation and must be carried forward from the
declared IR.

:func:`reconcile_schema` merges the two. Structure is taken from Arrow, so the
result describes the tables as they are actually stored, not as they were
originally declared. Annotations are joined back onto fields by name.
:func:`enum_value_errors` checks the data side: every value stored in an
enum-typed column must be one of the enum's allowed values.

The functions here are pure with respect to the atlas: they take Arrow schemas
and table handles, so they can be exercised without a ``RaggedAtlas``.
"""

import dataclasses
import json
import re
from collections.abc import Mapping
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from homeobox.schema.definitions import (
    POINTER_FEATURE_SPACE_METADATA_KEY,
    STABLE_UID_METADATA_KEY,
    DatasetSchema,
    FeatureBaseSchema,
    HoxBaseSchema,
    RegistryBaseSchema,
    _infer_pointer_type_from_struct_fields,
)
from homeobox.schema.ir import (
    POINTER_TYPE_NAMES,
    REQUIRED,
    ConstraintDef,
    FieldDef,
    SchemaModel,
    TableDef,
    model_from_dict,
    model_to_dict,
)

# Version of the JSON payload stored in ``AtlasVersionRecord.schema_ir``.
SCHEMA_IR_FORMAT_VERSION = 1

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# IR base kind -> names of the fields the base class contributes. The IR omits
# inherited fields, so these Arrow columns are skipped during reconciliation.
_BASE_FIELD_NAMES: dict[str, frozenset[str]] = {
    "obs": frozenset(HoxBaseSchema.model_fields),
    "dataset": frozenset(DatasetSchema.model_fields),
    "feature_registry": frozenset(FeatureBaseSchema.model_fields),
    "registry": frozenset(RegistryBaseSchema.model_fields),
    "table": frozenset(),
}


# Atlas table role (as passed in ``managed_tables``) -> base-class field names.
_ROLE_BASE_FIELDS: dict[str, frozenset[str]] = {
    "obs": _BASE_FIELD_NAMES["obs"],
    "dataset": _BASE_FIELD_NAMES["dataset"],
    "registry": _BASE_FIELD_NAMES["feature_registry"],
}


class SchemaReconciliationWarning(UserWarning):
    """A non-fatal discrepancy between a declared schema IR and the atlas tables."""


@dataclasses.dataclass(frozen=True)
class StoredSchema:
    """A schema IR plus the IR-table-name -> Lance-table-name mapping it needs.

    IR tables are named by schema class (``GenomicFeatureSchema``) while Lance
    tables may be named differently (``genomic_feature_schema_registry``).
    ``table_names`` holds only the entries that differ; any IR table missing
    from it is assumed to share its Lance table's name.
    """

    model: SchemaModel
    table_names: dict[str, str] = dataclasses.field(default_factory=dict)

    def lance_table_name(self, ir_table_name: str) -> str:
        return self.table_names.get(ir_table_name, ir_table_name)

    def to_json(self) -> str:
        return json.dumps(
            {
                "format": SCHEMA_IR_FORMAT_VERSION,
                "schema": model_to_dict(self.model),
                "table_names": dict(sorted(self.table_names.items())),
            },
            sort_keys=False,
        )

    @classmethod
    def from_json(cls, text: str) -> "StoredSchema":
        payload = json.loads(text)
        fmt = payload.get("format")
        if fmt != SCHEMA_IR_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported stored schema IR format {fmt!r}; this homeobox reads "
                f"format {SCHEMA_IR_FORMAT_VERSION}."
            )
        return cls(
            model=model_from_dict(payload["schema"]),
            table_names=dict(payload.get("table_names") or {}),
        )


@dataclasses.dataclass(frozen=True)
class ReconcileResult:
    """Outcome of :func:`reconcile_schema`.

    ``errors`` make the result unfit to store (a snapshot must refuse);
    ``warnings`` describe information that was dropped or changed.
    """

    schema: StoredSchema
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Arrow -> IR types
# ---------------------------------------------------------------------------


def _arrow_base_type(data_type: pa.DataType) -> str | None:
    """IR type string for an Arrow type, ignoring nullability, or None if unsupported."""
    if pa.types.is_dictionary(data_type):
        return _arrow_base_type(data_type.value_type)
    if pa.types.is_string(data_type) or pa.types.is_large_string(data_type):
        return "str"
    if hasattr(pa.types, "is_string_view") and pa.types.is_string_view(data_type):
        return "str"
    if pa.types.is_boolean(data_type):
        return "bool"
    if pa.types.is_integer(data_type):
        return "int"
    if pa.types.is_floating(data_type):
        return "float"
    if pa.types.is_timestamp(data_type) or pa.types.is_date(data_type):
        return "datetime"
    if pa.types.is_binary(data_type) or pa.types.is_large_binary(data_type):
        return "bytes"
    if (
        pa.types.is_list(data_type)
        or pa.types.is_large_list(data_type)
        or pa.types.is_fixed_size_list(data_type)
    ):
        inner = _arrow_base_type(data_type.value_type)
        return None if inner is None else f"list[{inner}]"
    if pa.types.is_struct(data_type):
        sub_names = {data_type.field(i).name for i in range(data_type.num_fields)}
        pointer_type = _infer_pointer_type_from_struct_fields(sub_names)
        return None if pointer_type is None else pointer_type.__name__
    return None


def _referenced_names(type_str: str) -> set[str]:
    return set(_IDENTIFIER.findall(type_str))


def _normalize_type(type_str: str) -> str:
    return type_str.replace(" ", "")


def _derive_field_type(
    arrow_field: pa.Field,
    declared: FieldDef | None,
    enum_names: frozenset[str],
    context: str,
) -> tuple[str | None, str | None]:
    """Return ``(ir_type, error)`` for an Arrow field.

    A declared enum reference is substituted for the derived ``str``: Arrow
    stores enum values as plain or dictionary-encoded strings, so the enum name
    is only recoverable from the declaration.
    """
    base = _arrow_base_type(arrow_field.type)
    if base is None:
        return None, None
    if declared is not None:
        enums = _referenced_names(declared.type) & enum_names
        if len(enums) > 1:
            return None, f"{context}: declared type {declared.type!r} references several enums"
        if enums:
            (enum_name,) = enums
            if base == "str":
                base = enum_name
            elif base == "list[str]":
                base = f"list[{enum_name}]"
            else:
                return None, (
                    f"{context}: declared as enum {enum_name!r} but stored as "
                    f"Arrow {arrow_field.type}, which is not a string column"
                )
    return (f"{base} | None" if arrow_field.nullable else base), None


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------


def _reconcile_table(
    table: TableDef,
    arrow_schema: pa.Schema,
    *,
    enum_names: frozenset[str],
    feature_space_registry: Mapping[str, str],
    warnings: list[str],
    errors: list[str],
) -> TableDef:
    """Rebuild one declared table from its Arrow schema, carrying annotations forward."""
    declared = {f.name: f for f in table.fields}
    skip = set(_BASE_FIELD_NAMES[table.base])

    fields: list[FieldDef] = []
    pointer_names: list[str] = []
    for arrow_field in arrow_schema:
        name = arrow_field.name
        if name in skip:
            continue
        context = f"{table.name}.{name}"
        decl = declared.get(name)
        type_str, error = _derive_field_type(arrow_field, decl, enum_names, context)
        if error is not None:
            errors.append(error)
            continue
        if type_str is None:
            if decl is not None:
                warnings.append(
                    f"{context}: Arrow type {arrow_field.type} has no IR equivalent; "
                    f"keeping declared type {decl.type!r}"
                )
                type_str = decl.type
            else:
                warnings.append(
                    f"{context}: Arrow type {arrow_field.type} has no IR equivalent; "
                    f"column left out of the schema IR"
                )
                continue
        if decl is not None and _normalize_type(type_str) != _normalize_type(decl.type):
            warnings.append(
                f"{context}: stored type {type_str!r} differs from declared type "
                f"{decl.type!r}; using the stored type"
            )

        markers: dict[str, Any] = {}
        if decl is not None:
            markers.update(decl.markers)
        markers.pop("pointer", None)
        metadata = arrow_field.metadata or {}
        feature_space = metadata.get(POINTER_FEATURE_SPACE_METADATA_KEY)
        if feature_space is not None:
            fs = feature_space.decode("utf-8")
            pointer: dict[str, Any] = {"feature_space": fs}
            registry = feature_space_registry.get(fs)
            if registry is not None:
                pointer["feature_registry_schema"] = registry
            markers = {"pointer": pointer, **markers}
            pointer_names.append(name)
        if metadata.get(STABLE_UID_METADATA_KEY) == b"true":
            markers["stable_uid"] = True

        fields.append(
            FieldDef(
                name=name,
                type=type_str,
                default=decl.default if decl is not None else REQUIRED,
                doc=decl.doc if decl is not None else None,
                markers=markers,
                computed=decl.computed if decl is not None else None,
            )
        )

    # Presence-flag columns are generated, not declared: drop them once the
    # pointer fields are known.
    if table.presence_flags:
        flags = {f"has_{name}" for name in pointer_names}
        fields = [f for f in fields if f.name not in flags]

    present = {f.name for f in fields}
    for name in declared:
        if name not in present and not any(e.startswith(f"{table.name}.{name}:") for e in errors):
            warnings.append(
                f"{table.name}.{name}: declared field is not in the stored table; "
                f"dropping it and its annotations"
            )

    constraints: list[ConstraintDef] = []
    for constraint in table.constraints:
        missing = [f for f in constraint.fields if f not in present]
        if missing:
            warnings.append(
                f"{table.name}: dropping {constraint.kind} constraint on "
                f"{list(constraint.fields)} (missing field(s) {missing})"
            )
        else:
            constraints.append(constraint)

    for i, field in enumerate(fields):
        if field.computed is not None and field.computed.args.get("source") not in present:
            warnings.append(
                f"{table.name}.{field.name}: computed source "
                f"{field.computed.args.get('source')!r} is missing; dropping the computation"
            )
            fields[i] = dataclasses.replace(field, computed=None)

    if table.base == "obs" and not pointer_names:
        errors.append(
            f"{table.name}: obs table has no pointer field carrying "
            f"'{POINTER_FEATURE_SPACE_METADATA_KEY.decode()}' metadata"
        )

    return dataclasses.replace(table, fields=tuple(fields), constraints=tuple(constraints))


def _check_references(model: SchemaModel, errors: list[str]) -> None:
    """Every enum, foreign key and summary in the reconciled IR must resolve."""
    tables = {t.name: t for t in model.emit_order()}
    enum_names = {e.name for e in model.enums}
    known_types = (
        {"str", "int", "float", "bool", "bytes", "datetime", "list", "None"}
        | enum_names
        | set(POINTER_TYPE_NAMES)
    )

    def field_names(table_name: str) -> set[str] | None:
        table = tables.get(table_name)
        if table is None:
            return None
        return {f.name for f in table.fields} | set(_BASE_FIELD_NAMES[table.base])

    for table in tables.values():
        own = {f.name for f in table.fields}
        for field in table.fields:
            context = f"{table.name}.{field.name}"
            unknown = _referenced_names(field.type) - known_types
            if unknown:
                errors.append(
                    f"{context}: type {field.type!r} references unknown {sorted(unknown)}"
                )

            fk = field.markers.get("registry_key")
            if fk is not None:
                targets = field_names(fk["target_schema"])
                if targets is None:
                    errors.append(f"{context}: registry_key target {fk['target_schema']!r} unknown")
                elif fk.get("target_field", "uid") not in targets:
                    errors.append(
                        f"{context}: registry_key target field "
                        f"{fk['target_schema']}.{fk.get('target_field', 'uid')} unknown"
                    )

            poly = field.markers.get("polymorphic_registry_key")
            if poly is not None:
                if poly["type_field"] not in own:
                    errors.append(
                        f"{context}: polymorphic type_field {poly['type_field']!r} is not "
                        f"a field of {table.name}"
                    )
                for variant, target in poly["variants"].items():
                    if target not in tables:
                        errors.append(
                            f"{context}: polymorphic variant {variant!r} targets unknown "
                            f"table {target!r}"
                        )

            summary = field.markers.get("summary")
            if summary is not None:
                targets = field_names(summary["target_schema"])
                if targets is None:
                    errors.append(f"{context}: summary target {summary['target_schema']!r} unknown")
                elif summary["target_field"] not in targets:
                    errors.append(
                        f"{context}: summary target field "
                        f"{summary['target_schema']}.{summary['target_field']} unknown"
                    )


def reconcile_schema(
    declared: StoredSchema,
    arrow_schemas: Mapping[str, pa.Schema],
    *,
    registry_table_names: Mapping[str, str],
    managed_tables: Mapping[str, str] | None = None,
) -> ReconcileResult:
    """Merge a declared schema IR with the Arrow schemas of the stored tables.

    Parameters
    ----------
    declared:
        The schema to reconcile: the IR carried forward from the previous
        snapshot, or a newly supplied one.
    arrow_schemas:
        ``{lance_table_name: pa.Schema}`` for every table that exists. Declared
        tables absent from this mapping keep their declared definition (with a
        warning), so tables that were declared but never materialised survive.
    registry_table_names:
        ``{feature_space: lance_table_name}`` from the snapshot record. Used to
        fill each pointer's ``feature_registry_schema``.
    managed_tables:
        Optional ``{lance_table_name: role}`` of tables the atlas itself manages
        (obs, dataset, registry). Any that the declared IR does not describe
        produce a warning.
    """
    model = declared.model
    warnings: list[str] = []
    errors: list[str] = []
    enum_names = frozenset(e.name for e in model.enums)

    lance_to_ir = {declared.lance_table_name(t.name): t.name for t in model.emit_order()}
    feature_space_registry = {
        fs: lance_to_ir.get(table_name, table_name)
        for fs, table_name in registry_table_names.items()
    }
    for fs, table_name in registry_table_names.items():
        if table_name not in lance_to_ir:
            warnings.append(
                f"feature space {fs!r}: registry table {table_name!r} is not described by "
                f"the schema IR"
            )

    def reconcile(table: TableDef) -> TableDef:
        lance_name = declared.lance_table_name(table.name)
        arrow_schema = arrow_schemas.get(lance_name)
        if arrow_schema is None:
            warnings.append(
                f"{table.name}: table {lance_name!r} does not exist in the atlas; keeping "
                f"its declared definition"
            )
            return table
        return _reconcile_table(
            table,
            arrow_schema,
            enum_names=enum_names,
            feature_space_registry=feature_space_registry,
            warnings=warnings,
            errors=errors,
        )

    reconciled = dataclasses.replace(
        model,
        obs_tables=tuple(reconcile(t) for t in model.obs_tables),
        dataset_table=(reconcile(model.dataset_table) if model.dataset_table is not None else None),
        feature_registry_tables=tuple(reconcile(t) for t in model.feature_registry_tables),
        fk_registry_tables=tuple(reconcile(t) for t in model.fk_registry_tables),
        other_tables=tuple(reconcile(t) for t in model.other_tables),
    )

    for lance_name, role in (managed_tables or {}).items():
        if lance_name in lance_to_ir:
            continue
        if role == "registry" and lance_name in registry_table_names.values():
            continue  # already reported per feature space above
        arrow_schema = arrow_schemas.get(lance_name)
        own = set(arrow_schema.names if arrow_schema is not None else ()) - _ROLE_BASE_FIELDS.get(
            role, frozenset()
        )
        if own:
            # A table with only base-class columns (e.g. a plain DatasetSchema)
            # has nothing for the IR to describe.
            warnings.append(f"{role} table {lance_name!r} is not described by the schema IR")

    _check_references(reconciled, errors)

    return ReconcileResult(
        schema=StoredSchema(model=reconciled, table_names=dict(declared.table_names)),
        warnings=tuple(dict.fromkeys(warnings)),
        errors=tuple(dict.fromkeys(errors)),
    )


# ---------------------------------------------------------------------------
# Data checks
# ---------------------------------------------------------------------------


def _distinct_strings(column: pa.ChunkedArray) -> set[str]:
    if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
        column = pc.list_flatten(column)
    if pa.types.is_dictionary(column.type):
        column = column.cast(column.type.value_type)
    return {v for v in pc.unique(column).to_pylist() if v is not None}


def enum_value_errors(stored: StoredSchema, tables: Mapping[str, Any]) -> list[str]:
    """Check that enum-typed columns only hold values their enum allows.

    ``tables`` maps Lance table names to objects exposing ``to_lance()``
    (LanceDB tables); only the enum-typed columns are read.
    """
    model = stored.model
    enums = {e.name: set(e.values.values()) for e in model.enums}
    errors: list[str] = []
    for table in model.emit_order():
        handle = tables.get(stored.lance_table_name(table.name))
        if handle is None:
            continue
        columns = {
            f.name: name for f in table.fields for name in _referenced_names(f.type) & set(enums)
        }
        if not columns:
            continue
        data = handle.to_lance().to_table(columns=list(columns))
        for column, enum_name in columns.items():
            bad = _distinct_strings(data.column(column)) - enums[enum_name]
            if bad:
                errors.append(
                    f"{table.name}.{column}: value(s) {sorted(bad)} are not in enum "
                    f"{enum_name} (allowed: {sorted(enums[enum_name])})"
                )
    return errors


def infer_table_names(
    model: SchemaModel,
    *,
    obs_tables: list[str],
    dataset_table: str,
    registry_tables: Mapping[str, str],
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Infer the IR-table -> Lance-table mapping for an atlas.

    Feature registries are matched through the obs pointers' feature spaces,
    the dataset table by role, and the obs table by role when the atlas and IR
    each have exactly one. Other tables keep their IR name. ``overrides`` wins.
    Only entries whose names differ are returned.
    """
    mapping: dict[str, str] = {}
    for fs, registry_schema in model.registry_schemas().items():
        if fs in registry_tables:
            mapping[registry_schema] = registry_tables[fs]
    if model.dataset_table is not None:
        mapping[model.dataset_table.name] = dataset_table
    if len(model.obs_tables) == 1 and len(obs_tables) == 1:
        mapping[model.obs_tables[0].name] = obs_tables[0]
    mapping.update(overrides or {})
    return {ir: lance for ir, lance in mapping.items() if ir != lance}


__all__ = [
    "SCHEMA_IR_FORMAT_VERSION",
    "ReconcileResult",
    "SchemaReconciliationWarning",
    "StoredSchema",
    "enum_value_errors",
    "infer_table_names",
    "reconcile_schema",
]
