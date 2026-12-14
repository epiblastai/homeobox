"""Reading and writing ``~/.hox/config``."""

import dataclasses
import json
import os
import re
import tempfile
from pathlib import Path

import tomllib

from homeobox.cli._errors import HoxError

NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")

# Option keys whose literal values are masked when listing atlases, even when
# they were not entered through ``--secret``.
_SECRET_KEY_RE = re.compile(r"secret|password|token|sas|account_key|access_key", re.IGNORECASE)


def config_dir() -> Path:
    """``$HOX_CONFIG_DIR`` if set, else ``~/.hox``."""
    override = os.environ.get("HOX_CONFIG_DIR")
    return Path(override) if override else Path.home() / ".hox"


def config_path() -> Path:
    return config_dir() / "config"


@dataclasses.dataclass
class AtlasEntry:
    name: str
    uri: str
    options: dict[str, str] = dataclasses.field(default_factory=dict)
    env: dict[str, str] = dataclasses.field(default_factory=dict)
    secrets: dict[str, str] = dataclasses.field(default_factory=dict)

    def storage_options(self) -> dict[str, str] | None:
        """Literal options, prompted secrets and environment-backed values, merged."""
        resolved = {**self.options, **self.secrets}
        missing = []
        for key, var in self.env.items():
            value = os.environ.get(var)
            if value is None:
                missing.append(var)
            else:
                resolved[key] = value
        if missing:
            raise HoxError(
                f"Atlas {self.name!r} reads credentials from unset environment "
                f"variable(s): {', '.join(missing)}"
            )
        return resolved or None

    def describe_options(self) -> str:
        """Options for display: secret values masked, env-backed shown as ``$VAR``."""
        parts = []
        for key, value in self.options.items():
            shown = "***" if _SECRET_KEY_RE.search(key) else value
            parts.append(f"{key}={shown}")
        parts.extend(f"{key}=***" for key in self.secrets)
        parts.extend(f"{key}=${var}" for key, var in self.env.items())
        return ", ".join(parts)


def _str_table(table: object, context: str) -> dict[str, str]:
    if not isinstance(table, dict) or not all(isinstance(v, str) for v in table.values()):
        raise HoxError(f"{config_path()}: {context} must be a table of strings")
    return dict(table)


def load_config() -> dict[str, AtlasEntry]:
    path = config_path()
    if not path.exists():
        return {}
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise HoxError(f"{path}: invalid TOML: {e}") from e
    entries: dict[str, AtlasEntry] = {}
    for name, raw in (document.get("atlas") or {}).items():
        if not isinstance(raw, dict) or not isinstance(raw.get("uri"), str):
            raise HoxError(f"{path}: [atlas.{name}] needs a `uri` string")
        entries[name] = AtlasEntry(
            name=name,
            uri=raw["uri"],
            options=_str_table(raw.get("options", {}), f"[atlas.{name}.options]"),
            env=_str_table(raw.get("env", {}), f"[atlas.{name}.env]"),
            secrets=_str_table(raw.get("secrets", {}), f"[atlas.{name}.secrets]"),
        )
    return entries


def _key(key: str) -> str:
    return key if NAME_RE.match(key) else _value(key)


def _value(value: str) -> str:
    # TOML rejects JSON surrogate pairs and requires DEL to be escaped.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def dump_config(entries: dict[str, AtlasEntry]) -> str:
    blocks = []
    for entry in entries.values():
        lines = [f"[atlas.{_key(entry.name)}]", f"uri = {_value(entry.uri)}"]
        for section in ("options", "env", "secrets"):
            values = getattr(entry, section)
            if values:
                lines.append("")
                lines.append(f"[atlas.{_key(entry.name)}.{section}]")
                lines.extend(f"{_key(k)} = {_value(v)}" for k, v in values.items())
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def save_config(entries: dict[str, AtlasEntry]) -> None:
    """Write the config atomically with mode 0600."""
    path = config_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".config.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(dump_config(entries))
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
