"""Command line interface for Polycomb: list the active resolver backends."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="polycomb")
    subparsers = parser.add_subparsers(dest="command", required=True)

    backends = subparsers.add_parser(
        "backends",
        help="List the active backend for every resolver tool ('builtin' or a plugin name)",
    )
    backends.add_argument("--json", action="store_true", help="Print JSON instead of text")
    backends.set_defaults(func=_cmd_backends)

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
