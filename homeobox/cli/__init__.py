"""``hox``: a read-only command line interface for homeobox atlases.

See ``docs/cli.md`` for the user guide.
"""

import argparse
import os
import sys
from collections.abc import Sequence

from homeobox.cli import _commands as commands
from homeobox.cli._atlas import AtlasView, is_atlas_spec, resolve_atlas
from homeobox.cli._errors import EXIT_STORAGE, EXIT_USER, HoxError
from homeobox.cli._render import FORMATS, Output

# command -> (required positionals, optional positionals) after the atlas.
POSITIONALS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "info": ((), ()),
    "versions": ((), ()),
    "diff": ((), ()),
    "tables": ((), ("pattern",)),
    "schema": ((), ()),
    "relations": ((), ("table",)),
    "indexes": ((), ("table",)),
    "show": (("table",), ()),
    "count": (("table",), ()),
    "values": (("table", "column"), ()),
}

NAVIGATION = {
    "info": commands.cmd_info,
    "versions": commands.cmd_versions,
    "diff": commands.cmd_diff,
    "tables": commands.cmd_tables,
    "schema": commands.cmd_schema,
    "relations": commands.cmd_relations,
    "indexes": commands.cmd_indexes,
    "show": commands.cmd_show,
    "count": commands.cmd_count,
    "values": commands.cmd_values,
}

HISTORY_COMMANDS = {"versions", "diff"}

CONFIGURATION = {
    "add": commands.cmd_add,
    "remove": commands.cmd_remove,
    "atlases": commands.cmd_atlases,
}

EPILOG = """\
ATLAS is a name from ~/.hox/config, a local path or a URI. It may be omitted
when HOX_ATLAS is set. Reads are pinned to the latest snapshot unless
--version N or --live is given.

exit codes: 0 success, 1 usage or user error, 2 connection or storage error
"""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # usage errors exit 1, not argparse's 2
        self.print_usage(sys.stderr)
        self.exit(EXIT_USER, f"{self.prog}: error: {message}\n")


def _usage(cmd: str, extra: str = "") -> str:
    required, optional = POSITIONALS[cmd]
    parts = ["[ATLAS]", *(p.upper() for p in required), *(f"[{p.upper()}]" for p in optional)]
    return f"hox {cmd} {' '.join(parts)} [options]{extra}"


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="hox",
        description="Inspect homeobox atlases (read-only).",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", parser_class=_Parser)
    sub.required = True

    common = _Parser(add_help=False)
    group = common.add_argument_group("common options")
    group.add_argument("--format", choices=FORMATS, default="table", help="output format")
    group.add_argument(
        "--no-truncate", action="store_true", help="do not truncate cells (row limits remain)"
    )

    def nav(name: str, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(
            name, help=help_, description=help_, usage=_usage(name), parents=[common]
        )
        p.add_argument("positionals", nargs="*", help=argparse.SUPPRESS)
        history = name in HISTORY_COMMANDS
        pin = p.add_mutually_exclusive_group()
        pin.add_argument(
            "--version",
            type=int,
            metavar="N",
            help=argparse.SUPPRESS if history else "read snapshot N",
        )
        pin.add_argument(
            "--live",
            action="store_true",
            help=argparse.SUPPRESS if history else "read current table heads",
        )
        return p

    # -- configuration ------------------------------------------------------
    p = sub.add_parser("add", help="add an atlas to ~/.hox/config")
    p.add_argument("name")
    p.add_argument("uri", help="atlas root path or URI")
    p.add_argument("--endpoint", metavar="URL", help="custom endpoint (R2, MinIO, ...)")
    p.add_argument("--region", help="storage region")
    p.add_argument("--anonymous", action="store_true", help="unsigned requests for public buckets")
    p.add_argument("--option", action="append", metavar="KEY=VALUE", help="storage option")
    p.add_argument(
        "--secret-from-env",
        action="append",
        metavar="KEY=ENV_VAR",
        help="read option KEY from environment variable ENV_VAR on each run",
    )
    p.add_argument("--secret", action="append", metavar="KEY", help="prompt for option KEY")
    p.add_argument("--no-verify", action="store_true", help="skip the connection test")
    p.add_argument("--force", action="store_true", help="replace an existing entry")

    p = sub.add_parser("remove", help="remove an atlas from ~/.hox/config")
    p.add_argument("name")

    p = sub.add_parser("atlases", help="list configured atlases")
    p.add_argument("--format", choices=FORMATS, default="table", help="output format")

    # -- navigation ---------------------------------------------------------
    nav("info", "overview of an atlas")

    p = nav("versions", "list snapshots, newest first")
    p.add_argument("-n", type=int, default=10, metavar="N", help="versions to show (default 10)")

    p = nav("diff", "compare table versions recorded in two snapshots")
    p.usage = _usage("diff", " --from N --to M")
    p.add_argument(
        "--from", dest="from_version", type=int, required=True, metavar="N", help="base snapshot"
    )
    p.add_argument(
        "--to", dest="to_version", type=int, required=True, metavar="M", help="target snapshot"
    )

    p = nav("tables", "list tables with roles and row counts")
    p.add_argument("--names-only", action="store_true", help="bare table names, one per line")

    p = nav("schema", "schema IR summary, or YAML for a table, enum or the whole atlas")
    what = p.add_mutually_exclusive_group()
    what.add_argument("-t", dest="table", metavar="TABLE", help="YAML for one table")
    what.add_argument("--enum", metavar="NAME", help="YAML for one enum")
    what.add_argument("--full", action="store_true", help="the full schema IR as YAML")
    p.add_argument("--arrow", action="store_true", help="show Lance Arrow schemas instead")

    p = nav("relations", "links between tables")
    direction = p.add_mutually_exclusive_group()
    direction.add_argument(
        "--in",
        dest="direction",
        action="store_const",
        const="in",
        help="relations where other tables depend on TABLE",
    )
    direction.add_argument(
        "--out",
        dest="direction",
        action="store_const",
        const="out",
        help="relations where TABLE depends on other tables",
    )

    p = nav("indexes", "search indexes of a table, or of every table")
    p.add_argument("--details", action="store_true", help="include each index's settings")

    p = nav("show", "print rows from a table (first 5 by default)")
    ends = p.add_mutually_exclusive_group()
    ends.add_argument("--head", type=int, metavar="N", help="first N rows")
    ends.add_argument("--tail", type=int, metavar="N", help="last N rows")
    p.add_argument("--offset", type=int, metavar="N", help="skip N rows first")
    p.add_argument("--where", metavar="EXPR", help="SQL filter")
    p.add_argument("--columns", metavar="A,B,C", help="only these columns, in this order")
    p.add_argument("--all-columns", action="store_true", help="show every column")

    p = nav("count", "count rows")
    p.add_argument("--where", metavar="EXPR", help="SQL filter")

    p = nav("values", "distinct values of a column with counts")
    p.add_argument("-n", type=int, default=20, metavar="N", help="values to show (default 20)")
    p.add_argument("--where", metavar="EXPR", help="SQL filter")
    return parser


def split_positionals(cmd: str, values: list[str]) -> tuple[str, dict[str, str | None]]:
    """Separate the optional leading ATLAS from a command's other positionals.

    With every positional given, the first is the atlas. With one fewer, the
    atlas comes from ``HOX_ATLAS``, except when an optional positional makes
    that ambiguous: then the first value is the atlas if it names a configured
    atlas or looks like a path or URI (or ``HOX_ATLAS`` is unset).
    """
    required, optional = POSITIONALS[cmd]
    names = [*required, *optional]
    if len(values) > 1 + len(names):
        raise HoxError(f"Too many arguments; usage: {_usage(cmd)}")
    env = os.environ.get("HOX_ATLAS")
    if len(values) == 1 + len(names):
        atlas, rest = values[0], values[1:]
    elif len(values) > len(required) and (not env or is_atlas_spec(values[0])):
        atlas, rest = values[0], values[1:]
    else:
        if not env:
            raise HoxError(f"No ATLAS given and HOX_ATLAS is not set; usage: {_usage(cmd)}")
        atlas, rest = env, values
    if len(rest) < len(required):
        missing = ", ".join(n.upper() for n in required[len(rest) :])
        raise HoxError(f"Missing {missing}; usage: {_usage(cmd)}")
    return atlas, dict(zip(names, [*rest, *[None] * (len(names) - len(rest))], strict=True))


def _run(args: argparse.Namespace) -> int:
    out = Output(getattr(args, "format", "table"), truncate=not getattr(args, "no_truncate", False))
    if args.command in CONFIGURATION:
        return CONFIGURATION[args.command](args, out)
    atlas, named = split_positionals(args.command, args.positionals)
    for key, value in named.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    history = args.command in HISTORY_COMMANDS
    if history and (args.version is not None or args.live):
        raise HoxError(f"--version and --live do not apply to `hox {args.command}`.")
    view = AtlasView(resolve_atlas(atlas), version=args.version, live=args.live)
    if not history:
        _ = view.snapshot_row  # fail early when there is no snapshot to read
    return NAVIGATION[args.command](args, view, out)


def _short(message: str, limit: int = 400) -> str:
    """Library errors can embed long listings (e.g. every column); keep them brief."""
    return message if len(message) <= limit else message[: limit - 1] + "…"


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    debug = bool(os.environ.get("HOX_DEBUG"))
    try:
        return _run(args)
    except HoxError as e:
        print(f"hox: error: {e}", file=sys.stderr)
        return e.code
    except BrokenPipeError:
        # Output piped into e.g. `head`: stop quietly.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return 0
    except KeyboardInterrupt:
        return 130
    except ValueError as e:
        # LanceDB reports bad filters, unknown columns and missing tables as ValueError.
        if debug:
            raise
        print(f"hox: error: {_short(str(e))}", file=sys.stderr)
        return EXIT_USER
    except Exception as e:
        if debug:
            raise
        print(f"hox: storage error: {type(e).__name__}: {_short(str(e))}", file=sys.stderr)
        return EXIT_STORAGE


if __name__ == "__main__":
    sys.exit(main())
