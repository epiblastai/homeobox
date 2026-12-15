"""Where each set of reference tables is read from.

The Ensembl, PubChem and Cellosaurus tables are published to Hugging Face and
read in place over ``hf://`` by default. Each can be pointed elsewhere,
typically at a local download of its dataset (``polycomb references download``),
to avoid Hugging Face rate limits and hub errors. The location of a reference,
first match wins:

1. its environment variables (e.g. ``POLYCOMB_ENSEMBL_DB`` and
   ``POLYCOMB_ENSEMBL_DB_STORAGE_OPTIONS``, a JSON object);
2. its entry under ``references`` in ``~/.polycomb/config.json``, written by
   ``polycomb references set``;
3. its Hugging Face dataset.

The tables are static, so a reference is only ever read; nothing is written
back or maintained.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_PATH = Path("~/.polycomb/config.json").expanduser()


@dataclass(frozen=True)
class Reference:
    name: str
    repo_id: str  # the Hugging Face dataset
    uri_var: str
    storage_options_var: str

    @property
    def default_uri(self) -> str:
        return f"hf://datasets/{self.repo_id}"


REFERENCES: dict[str, Reference] = {
    ref.name: ref
    for ref in [
        Reference(
            "ensembl",
            "epiblastai/polycomb-ensembl",
            "POLYCOMB_ENSEMBL_DB",
            "POLYCOMB_ENSEMBL_DB_STORAGE_OPTIONS",
        ),
        Reference(
            "pubchem",
            "epiblastai/polycomb-pubchem",
            "POLYCOMB_PUBCHEM_DB",
            "POLYCOMB_PUBCHEM_DB_STORAGE_OPTIONS",
        ),
        Reference(
            "cellosaurus",
            "epiblastai/polycomb-cellosaurus",
            "POLYCOMB_CELLOSAURUS_DB",
            "POLYCOMB_CELLOSAURUS_DB_STORAGE_OPTIONS",
        ),
    ]
}


@dataclass(frozen=True)
class Location:
    uri: str
    # A JSON object string (hashable, so connections can be cached on it).
    storage_options: str | None
    source: str  # "env", "config" or "default"


def _reference(name: str) -> Reference:
    try:
        return REFERENCES[name]
    except KeyError:
        raise ValueError(
            f"Unknown reference {name!r}; expected one of {sorted(REFERENCES)}"
        ) from None


def _read_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    with open(CONFIG_PATH) as f:
        return json.load(f)


def _write_config(config: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Owner-only: storage options can hold credentials.
    fd = os.open(CONFIG_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    os.chmod(CONFIG_PATH, 0o600)  # a file written before this rule keeps its old mode


def location(name: str) -> Location:
    """Where reference ``name`` is read from: environment, then config, then default."""
    ref = _reference(name)
    env_uri = os.environ.get(ref.uri_var)
    if env_uri:
        return Location(env_uri, os.environ.get(ref.storage_options_var) or None, "env")
    entry = _read_config().get("references", {}).get(name)
    if entry and entry.get("uri"):
        options = entry.get("storage_options")
        return Location(
            entry["uri"], json.dumps(options, sort_keys=True) if options else None, "config"
        )
    return Location(ref.default_uri, None, "default")


def set_location(name: str, uri: str, storage_options: dict[str, Any] | None = None) -> None:
    """Record ``uri`` (and LanceDB storage options) as the location of ``name``."""
    _reference(name)
    if "://" not in uri:
        uri = str(Path(uri).expanduser().resolve())
    entry: dict[str, Any] = {"uri": uri}
    if storage_options:
        entry["storage_options"] = storage_options
    config = _read_config()
    config.setdefault("references", {})[name] = entry
    _write_config(config)


def unset_location(name: str) -> bool:
    """Drop the config entry for ``name``; False if there was none."""
    _reference(name)
    config = _read_config()
    references = config.get("references", {})
    if name not in references:
        return False
    del references[name]
    _write_config(config)
    return True


def download(name: str, local_dir: str | Path) -> Path:
    """Download reference ``name``'s Hugging Face dataset into ``local_dir``.

    The whole repository is fetched, version history and tags included, so the
    ``snapshot`` option keeps working against the copy. Returns the directory.
    """
    from huggingface_hub import snapshot_download

    ref = _reference(name)
    local_dir = Path(local_dir).expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(ref.repo_id, repo_type="dataset", local_dir=local_dir)
    return local_dir
