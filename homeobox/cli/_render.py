"""Output formatting: cell truncation, plain tables, TSV and JSON."""

import dataclasses
import datetime
import json
import math
import sys
from typing import Any

MAX_STR = 60
MAX_LIST_ITEMS = 3
MAX_LIST_ITEM_STR = 20
MAX_COLUMNS = 12

FORMATS = ("table", "json", "tsv")


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _is_pointer(value: dict) -> bool:
    return "zarr_group" in value


def _pointer_text(value: dict) -> str | None:
    if all(v is None for v in value.values()):
        return None
    group = value.get("zarr_group")
    if "start" in value and "end" in value:
        return f"<{group} [{value['start']}:{value['end']}]>"
    if "position" in value:
        return f"<{group} @{value['position']}>"
    if "min_corner" in value:
        return f"<{group} {value.get('min_corner')}:{value.get('max_corner')}>"
    rest = " ".join(f"{k}={v}" for k, v in value.items() if k != "zarr_group")
    return f"<{group} {rest}>"


def format_cell(value: Any, truncate: bool = True, limit: int = MAX_STR) -> str:
    """A single-line text rendering of a cell value."""
    if value is None:
        return "null"
    if isinstance(value, str):
        text = value.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
        return _cut(text, limit) if truncate else text
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6g}"
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, list):
        shown = value[:MAX_LIST_ITEMS] if truncate else value
        items = [format_cell(v, truncate, MAX_LIST_ITEM_STR) for v in shown]
        if len(value) > len(shown):
            items.append(f"…(+{len(value) - len(shown)})")
        return "[" + ", ".join(items) + "]"
    if isinstance(value, dict):
        if _is_pointer(value):
            text = _pointer_text(value)
            return "null" if text is None else text
        text = "{" + ", ".join(f"{k}: {format_cell(v, truncate)}" for k, v in value.items()) + "}"
        return _cut(text, limit) if truncate else text
    return str(value)


def json_cell(value: Any, truncate: bool = True) -> Any:
    """A JSON-safe cell value, truncated like :func:`format_cell`."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, str):
        return _cut(value, MAX_STR) if truncate else value
    if isinstance(value, datetime.datetime | datetime.date):
        return value.isoformat()
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, list):
        shown = value[:MAX_LIST_ITEMS] if truncate else value
        out = [json_cell(v, truncate) for v in shown]
        if len(value) > len(shown):
            out.append(f"…(+{len(value) - len(shown)})")
        return out
    if isinstance(value, dict):
        return {k: json_cell(v, truncate) for k, v in value.items()}
    return str(value)


@dataclasses.dataclass
class Truncation:
    """What a listing left out, and how to get it."""

    shown: int
    total: int
    noun: str = "rows"
    hint: str | None = None
    columns_shown: int | None = None
    columns_total: int | None = None
    first: int | None = None  # 1-based index of the first row shown

    @property
    def cut(self) -> bool:
        rows_cut = self.shown < self.total
        cols_cut = self.columns_shown is not None and self.columns_shown < self.columns_total
        return rows_cut or cols_cut

    def text(self) -> str:
        if self.first is not None and self.shown and self.shown < self.total:
            first, last = self.first, self.first + self.shown - 1
            parts = [f"rows {first:,}–{last:,} of {self.total:,}"]
        else:
            parts = [f"{self.shown:,} of {self.total:,} {self.noun}"]
        if self.columns_shown is not None and self.columns_shown < self.columns_total:
            parts.append(f"{self.columns_shown} of {self.columns_total} columns")
        text = " · ".join(parts)
        return f"{text} ({self.hint})" if self.hint else text

    def to_dict(self) -> dict:
        out: dict[str, Any] = {f"{self.noun}_shown": self.shown, f"{self.noun}_total": self.total}
        if self.first is not None:
            out["first_row"] = self.first
        if self.columns_shown is not None:
            out["columns_shown"] = self.columns_shown
            out["columns_total"] = self.columns_total
        if self.hint:
            out["hint"] = self.hint
        return out


def render_table(columns: list[str], rows: list[list[str]]) -> str:
    """Left-aligned columns separated by two spaces, with a dashed header rule."""
    widths = [len(c) for c in columns]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths, strict=True)).rstrip()]
    lines.append("  ".join("-" * w for w in widths))
    for row in rows:
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip())
    return "\n".join(lines)


class Output:
    """Writes command results in the selected format."""

    def __init__(self, fmt: str = "table", truncate: bool = True):
        self.fmt = fmt
        self.truncate = truncate

    def _out(self, text: str) -> None:
        print(text, file=sys.stdout)

    def _side(self, text: str) -> None:
        """Titles and footers: stdout for tables, stderr for json/tsv."""
        print(text, file=sys.stdout if self.fmt == "table" else sys.stderr)

    def rows(
        self,
        columns: list[str],
        rows: list[list[Any]],
        *,
        title: str | None = None,
        truncation: Truncation | None = None,
        notes: list[str] | None = None,
        meta: dict | None = None,
        null: str = "null",
    ) -> None:
        """A list of records; ``null`` is the text shown for missing values."""
        if truncation is not None and not truncation.cut:
            truncation = None
        if self.fmt == "json":
            document = dict(meta or {})
            document["columns"] = columns
            document["rows"] = [
                {c: json_cell(v, self.truncate) for c, v in zip(columns, row, strict=True)}
                for row in rows
            ]
            document["truncated"] = truncation.to_dict() if truncation else None
            if notes:
                document["notes"] = notes
            self.json(document)
            return
        cells = [
            [null if v is None else format_cell(v, self.truncate) for v in row] for row in rows
        ]
        if title:
            self._side(title)
        if self.fmt == "tsv":
            self._out("\t".join(columns))
            for row in cells:
                self._out("\t".join(row))
        else:
            self._out(render_table(columns, cells))
        for note in notes or []:
            self._side(note)
        if truncation:
            self._side(truncation.text())

    def json(self, document: Any) -> None:
        self._out(json.dumps(document, indent=2, default=str, ensure_ascii=False))

    def text(self, text: str) -> None:
        self._out(text.rstrip("\n"))
