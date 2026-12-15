"""Command line interface for Polycomb: resolver backends and reference table locations."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from polycomb import references


def _cmd_backends(args: argparse.Namespace) -> int:
    import polycomb  # noqa: F401  (registers the built-in backends)
    from polycomb.resolvers.backends import list_backends

    backends = list_backends()  # raises if an installed plugin fails to load
    rows = [
        {
            "tool": tool,
            "source": backend.source,
            "options": sorted(backend.options),
            "description": backend.description,
        }
        for tool, backend in backends.items()
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    width = max(len(row["tool"]) for row in rows)
    for row in rows:
        print(f"{row['tool']:<{width}}  {row['source']}")
        print(f"{'':<{width}}  {row['description']}")
        if row["options"]:
            print(f"{'':<{width}}  options: {', '.join(row['options'])}")
    return 0


def _load_storage_options(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.storage_options_json is not None:
        value = json.loads(args.storage_options_json)
    elif args.storage_options_file is not None:
        with open(args.storage_options_file) as f:
            value = json.load(f)
    else:
        return None
    if not isinstance(value, dict):
        raise ValueError("storage options must be a JSON object")
    return value


def _cmd_references_show(args: argparse.Namespace) -> int:
    rows = []
    for name in references.REFERENCES:
        where = references.location(name)
        rows.append(
            {
                "name": name,
                "uri": where.uri,
                "source": where.source,
                "storage_options": (
                    json.loads(where.storage_options) if where.storage_options else None
                ),
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    width = max(len(row["name"]) for row in rows)
    for row in rows:
        print(f"{row['name']:<{width}}  {row['uri']}  ({row['source']})")
        if row["storage_options"]:
            print(f"{'':<{width}}  storage options: {', '.join(row['storage_options'])}")
    return 0


def _shadowing_env_var(name: str) -> str | None:
    ref = references.REFERENCES[name]
    return ref.uri_var if references.location(name).source == "env" else None


def _cmd_references_set(args: argparse.Namespace) -> int:
    references.set_location(args.name, args.uri, _load_storage_options(args))
    where = references.location(args.name)
    print(f"{args.name}: {where.uri}  (written to {references.CONFIG_PATH})")
    if env_var := _shadowing_env_var(args.name):
        print(f"note: {env_var} is set and takes precedence over the config")
    return 0


def _cmd_references_unset(args: argparse.Namespace) -> int:
    if references.unset_location(args.name):
        print(f"{args.name}: removed from {references.CONFIG_PATH}")
    else:
        print(f"{args.name}: not in {references.CONFIG_PATH}")
    print(f"{args.name}: now {references.location(args.name).uri}")
    return 0


def _cmd_references_download(args: argparse.Namespace) -> int:
    ref = references.REFERENCES[args.name]
    print(f"Downloading {ref.repo_id} into {args.dir} ...")
    local_dir = references.download(args.name, args.dir)
    if args.no_set:
        print(f"Downloaded to {local_dir}")
        return 0
    references.set_location(args.name, str(local_dir))
    print(f"{args.name}: {local_dir}  (written to {references.CONFIG_PATH})")
    if env_var := _shadowing_env_var(args.name):
        print(f"note: {env_var} is set and takes precedence over the config")
    return 0


def _add_references_parser(subparsers) -> None:
    refs = subparsers.add_parser(
        "references",
        help="Show or change where the Ensembl, PubChem and Cellosaurus tables are read from",
    )
    commands = refs.add_subparsers(dest="references_command", required=True)
    names = sorted(references.REFERENCES)

    show = commands.add_parser(
        "show", help="Each reference's location and its source (env, config or default)"
    )
    show.add_argument("--json", action="store_true", help="Print JSON instead of text")
    show.set_defaults(func=_cmd_references_show)

    set_ = commands.add_parser(
        "set", help=f"Read a reference from URI from now on (saved in {references.CONFIG_PATH})"
    )
    set_.add_argument("name", choices=names)
    set_.add_argument("uri", help="LanceDB URI or local path holding the reference's tables")
    storage = set_.add_mutually_exclusive_group()
    storage.add_argument("--storage-options-json", help="LanceDB storage options, a JSON object")
    storage.add_argument("--storage-options-file", help="Path to a JSON file of storage options")
    set_.set_defaults(func=_cmd_references_set)

    unset = commands.add_parser("unset", help="Go back to reading a reference from Hugging Face")
    unset.add_argument("name", choices=names)
    unset.set_defaults(func=_cmd_references_unset)

    download = commands.add_parser(
        "download",
        help="Download a reference's Hugging Face dataset and read it from there from now on",
    )
    download.add_argument("name", choices=names)
    download.add_argument("dir", help="Directory to download into")
    download.add_argument(
        "--no-set", action="store_true", help="Download only; do not update the config"
    )
    download.set_defaults(func=_cmd_references_download)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="polycomb")
    subparsers = parser.add_subparsers(dest="command", required=True)

    backends = subparsers.add_parser(
        "backends",
        help="List the active backend for every resolver tool ('builtin' or a plugin name)",
    )
    backends.add_argument("--json", action="store_true", help="Print JSON instead of text")
    backends.set_defaults(func=_cmd_backends)

    _add_references_parser(subparsers)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
