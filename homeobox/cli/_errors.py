"""Error types that map to ``hox`` exit codes."""

import difflib
from collections.abc import Iterable

EXIT_USER = 1
EXIT_STORAGE = 2


class HoxError(Exception):
    """A user-facing error; ``code`` is the process exit code."""

    def __init__(self, message: str, code: int = EXIT_USER) -> None:
        super().__init__(message)
        self.code = code


def unknown(kind: str, name: str, known: Iterable[str], detail: str = "") -> HoxError:
    """``HoxError`` for an unknown name, suggesting close matches."""
    known = list(known)
    close = difflib.get_close_matches(name, known, n=3, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    return HoxError(f"Unknown {kind} {name!r}{detail}.{hint}")
