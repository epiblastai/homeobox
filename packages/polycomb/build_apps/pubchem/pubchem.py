"""PubChem's bulk compound files: download them and stream them as CID-sorted frames.

PubChem regenerates the files in ``Compound/Extras`` in place, so a build names
its snapshot after the files' modification date and checks each download
against the ``.md5`` file published beside it.

Every file lists one CID per line, in ascending CID order, so tables are joined
by walking the files side by side, a chunk at a time, in bounded memory.
"""

from __future__ import annotations

import gzip
import hashlib
import io
from collections.abc import Iterator
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path

import polars as pl

from ..download import download, session

BASE_URL = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"


@dataclass(frozen=True)
class Source:
    filename: str
    columns: tuple[str, ...]  # after the CID; the last takes the rest of the line
    keep: tuple[str, ...]  # columns kept from the file


TITLES = Source("CID-Title.gz", ("title",), ("title",))
SYNONYMS = Source("CID-Synonym-filtered.gz", ("synonym_original",), ("synonym_original",))
SMILES = Source("CID-SMILES.gz", ("smiles",), ("smiles",))
# CID, InChI, InChIKey: the InChI itself is large and not kept.
INCHI_KEYS = Source("CID-InChI-Key.gz", ("inchi", "inchi_key"), ("inchi_key",))
IUPAC_NAMES = Source("CID-IUPAC.gz", ("iupac_name",), ("iupac_name",))
SOURCES = (TITLES, SYNONYMS, SMILES, INCHI_KEYS, IUPAC_NAMES)

# Bytes of text per chunk: a few million rows.
CHUNK_BYTES = 128 << 20


def last_modified(filename: str) -> str:
    """The time PubChem last regenerated ``filename``, as an ISO timestamp."""
    response = session().head(BASE_URL + filename, timeout=60)
    response.raise_for_status()
    return parsedate_to_datetime(response.headers["Last-Modified"]).isoformat()


def release(sources: tuple[Source, ...] = SOURCES) -> str:
    """The release the files make up: the date the newest one was regenerated."""
    return max(last_modified(s.filename) for s in sources)[:10]


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def fetch(source: Source, directory: Path) -> Path:
    """Download ``source`` into ``directory`` (reusing a verified copy) and check its md5."""
    directory.mkdir(parents=True, exist_ok=True)
    expected = session().get(BASE_URL + source.filename + ".md5", timeout=60)
    expected.raise_for_status()
    checksum = expected.text.split()[0]
    path = directory / source.filename
    if not (path.exists() and _md5(path) == checksum):
        download(BASE_URL + source.filename, path)
        if _md5(path) != checksum:
            # PubChem replaced the file while it downloaded; a retry gets the new one.
            path.unlink()
            raise RuntimeError(f"{source.filename}: md5 mismatch")
    return path


def _blocks(path: Path, chunk_bytes: int) -> Iterator[bytes]:
    """The decompressed file in blocks of about ``chunk_bytes``, cut at line ends."""
    with gzip.open(path, "rb") as f:
        rest = b""
        while block := f.read(chunk_bytes):
            block = rest + block
            cut = block.rfind(b"\n") + 1
            if cut == 0:  # no line end yet: keep reading
                rest = block
                continue
            rest = block[cut:]
            yield block[:cut]
        if rest:
            yield rest


def read(source: Source, path: Path, chunk_bytes: int = CHUNK_BYTES) -> Iterator[pl.DataFrame]:
    """Stream a gzipped CID file as frames of ``pubchem_cid`` and the source's kept columns.

    Lines are split on their first tabs only: names occasionally contain a tab.
    Lines without a numeric CID are skipped, and invalid UTF-8 is replaced.
    """
    # Not pyarrow's streaming CSV reader: two of them read side by side, as the
    # joins do, hold on to memory until the build runs out of it.
    names = ("pubchem_cid", *source.columns)
    for block in _blocks(path, chunk_bytes):
        lines = pl.read_csv(
            io.BytesIO(block),
            has_header=False,
            new_columns=["line"],
            # One column per line: no separator or quote occurs in the data.
            separator="\x1f",
            quote_char=None,
            infer_schema=False,
            encoding="utf8-lossy",
        )
        frame = (
            lines.select(pl.col("line").str.splitn("\t", len(names)).struct.rename_fields(names))
            .unnest("line")
            .with_columns(pl.col("pubchem_cid").cast(pl.Int64, strict=False))
            .drop_nulls(["pubchem_cid", *source.keep])
            .select("pubchem_cid", *source.keep)
        )
        if frame.height:
            yield frame


# Polars' string columns share their character buffers across slices, filters
# and concatenations, so leftover rows are only ever cut from the newest frame:
# a leftover cut from a concatenation would keep every earlier frame alive.


class Cursor:
    """Hands out a CID-sorted stream of frames one CID range at a time."""

    def __init__(self, frames: Iterator[pl.DataFrame]):
        self._frames = frames
        self._pending: pl.DataFrame | None = None  # the unread rows of one frame

    def through(self, cid: int) -> pl.DataFrame | None:
        """Every row up to and including ``cid`` not handed out yet, or None if none."""
        taken = []
        while True:
            frame = self._pending if self._pending is not None else next(self._frames, None)
            self._pending = None
            if frame is None:
                break
            split = frame["pubchem_cid"].search_sorted(cid, side="right")
            if split < frame.height:
                self._pending = frame[split:]
                taken.append(frame[:split])
                break
            taken.append(frame)
        taken = [frame for frame in taken if frame.height]
        return pl.concat(taken) if taken else None

    def rest(self) -> Iterator[pl.DataFrame]:
        if self._pending is not None:
            yield self._pending
            self._pending = None
        yield from self._frames


def whole_cids(frames: Iterator[pl.DataFrame]) -> Iterator[pl.DataFrame]:
    """Re-chunk a CID-sorted stream so no CID's rows are split across two frames."""
    carry: pl.DataFrame | None = None
    for frame in frames:
        split = frame["pubchem_cid"].search_sorted(frame["pubchem_cid"][-1], side="left")
        if split == 0:
            # One CID fills the frame: carry it all.
            carry = frame if carry is None else pl.concat([carry, frame])
            continue
        head = frame[:split] if carry is None else pl.concat([carry, frame[:split]])
        carry = frame[split:]
        yield head
    if carry is not None and carry.height:
        yield carry


def compounds(
    titles: Iterator[pl.DataFrame], **columns: Iterator[pl.DataFrame]
) -> Iterator[pl.DataFrame]:
    """Rows of ``pubchem_compounds``: every titled CID, left-joined to each other
    file. Each keyword names a stream of ``pubchem_cid`` and a column of that name."""
    cursors = {name: Cursor(frames) for name, frames in columns.items()}
    for chunk in titles:
        last = chunk["pubchem_cid"][-1]
        chunk = chunk.unique("pubchem_cid", keep="first", maintain_order=True)
        for name, cursor in cursors.items():
            part = cursor.through(last)
            if part is None:
                chunk = chunk.with_columns(pl.lit(None, pl.String).alias(name))
                continue
            part = part.unique("pubchem_cid", keep="first", maintain_order=True)
            chunk = chunk.join(part, on="pubchem_cid", how="left", maintain_order="left")
        yield chunk


def _synonym_rows(frame: pl.DataFrame, name: str, is_title: bool) -> pl.DataFrame:
    return frame.select(
        synonym=pl.col(name).str.strip_chars().str.to_lowercase(),
        synonym_original=pl.col(name),
        pubchem_cid="pubchem_cid",
        is_title=pl.lit(is_title),
    )


def _dedupe(rows: pl.DataFrame) -> pl.DataFrame:
    # Titles come first, so a synonym repeating the title keeps the title row.
    return rows.filter(pl.col("synonym") != "").unique(
        ["pubchem_cid", "synonym"], keep="first", maintain_order=True
    )


def synonyms(
    titles: Iterator[pl.DataFrame], synonyms: Iterator[pl.DataFrame]
) -> Iterator[pl.DataFrame]:
    """Rows of ``pubchem_synonyms``: each CID's title, then its synonyms, deduplicated."""
    title_cursor = Cursor(titles)
    for chunk in whole_cids(synonyms):
        rows = [_synonym_rows(chunk, "synonym_original", False)]
        title_rows = title_cursor.through(chunk["pubchem_cid"][-1])
        if title_rows is not None:
            rows.insert(0, _synonym_rows(title_rows, "title", True))
        yield _dedupe(pl.concat(rows))
    for title_rows in title_cursor.rest():
        yield _dedupe(_synonym_rows(title_rows, "title", True))
