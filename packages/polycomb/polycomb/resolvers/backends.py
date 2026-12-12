"""Swappable implementations ("backends") behind the public ``resolve_*`` tools.

A public resolver such as ``resolve_genes`` is a contract: it fixes the
arguments, validates them, and promises a ``ResolutionReport`` of a given
``Resolution`` subtype with one result per input. The work is done by the
active backend for that tool, looked up by tool name at call time, so every
caller (``RESOLVER_TOOLS``, skill scripts, and direct imports) goes through the
same implementation.

A backend's ``resolve`` is called with the tool's own arguments, by keyword
except for the values: e.g. ``resolve(values, organism=..., input_type=...)``.
It owns everything after validation, including routing inputs to different
lookups. Backends built on a single ``ResolverPipeline`` can use
:meth:`Backend.from_pipeline`.

polycomb registers its built-in backends. Another installed package can replace
one by exposing an entry point in the ``polycomb.backends`` group::

    [project.entry-points."polycomb.backends"]
    bowtie = "my_package.polycomb_plugin:backends"

The entry point is a zero-argument callable that returns a list of
:class:`Backend`. Plugins are loaded once, on the first lookup. Installing the
package activates its backends; uninstalling it restores the built-ins. Two
plugins claiming the same tool is an error. A plugin that handles only some
inputs can hand the rest to :func:`get_builtin`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from importlib.metadata import entry_points
from typing import Any

from polycomb.resolvers.pipeline import ResolverPipeline
from polycomb.types import ResolutionReport

ENTRY_POINT_GROUP = "polycomb.backends"
BUILTIN_SOURCE = "builtin"


@dataclass(frozen=True)
class Backend:
    """One implementation of a public resolver tool.

    ``options`` names the backend-specific keyword arguments it accepts beyond
    the tool's own signature.
    """

    tool: str
    resolve: Callable[..., ResolutionReport]
    description: str = ""
    options: frozenset[str] = field(default_factory=frozenset)
    source: str = BUILTIN_SOURCE

    @classmethod
    def from_pipeline(cls, tool: str, pipeline: ResolverPipeline, **kwargs: Any) -> Backend:
        """Wrap one pipeline. ``organism`` goes to its context, other arguments to extras."""

        def resolve(
            values: list[str], *, organism: str | None = None, **extras: Any
        ) -> ResolutionReport:
            return pipeline.resolve(values, organism=organism, extras=extras)

        return cls(tool=tool, resolve=resolve, **kwargs)

    def check_options(self, options: dict[str, object]) -> None:
        unknown = sorted(set(options) - self.options)
        if unknown:
            accepted = ", ".join(sorted(self.options)) or "none"
            raise TypeError(
                f"{self.tool} backend {self.source!r} does not accept option(s) "
                f"{unknown}. Accepted options: {accepted}"
            )


_builtins: dict[str, Backend] = {}
_overrides: dict[str, Backend] = {}
_plugins_loaded = False


def register_builtin(backend: Backend) -> None:
    """Register polycomb's own implementation of a tool (called at import time)."""
    if backend.source != BUILTIN_SOURCE:
        raise ValueError(f"Built-in backend for {backend.tool!r} must use source 'builtin'")
    _builtins[backend.tool] = backend


def _load_plugins() -> None:
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True  # set first so a failing plugin is not retried per call
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            factory: Callable[[], list[Backend]] = ep.load()
            backends = factory()
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load polycomb backend plugin {ep.name!r} ({ep.value})"
            ) from exc
        for backend in backends:
            backend = replace(backend, source=ep.name)
            existing = _overrides.get(backend.tool)
            if existing is not None:
                raise RuntimeError(
                    f"Backend plugins {existing.source!r} and {ep.name!r} both "
                    f"override {backend.tool!r}; uninstall one of them"
                )
            _overrides[backend.tool] = backend


def get_backend(tool: str) -> Backend:
    """Return the active backend for ``tool``: a plugin override, else the built-in."""
    _load_plugins()
    backend = _overrides.get(tool) or _builtins.get(tool)
    if backend is None:
        raise KeyError(f"No backend registered for {tool!r}")
    return backend


def get_builtin(tool: str) -> Backend:
    """Return polycomb's own backend for ``tool``, whatever overrides it."""
    try:
        return _builtins[tool]
    except KeyError as exc:
        raise KeyError(f"No built-in backend registered for {tool!r}") from exc


def list_backends() -> dict[str, Backend]:
    """Return the active backend for every tool that has one, keyed by tool name."""
    _load_plugins()
    return {tool: get_backend(tool) for tool in sorted(_builtins.keys() | _overrides.keys())}


def run_backend(
    tool: str, values: list[str], options: dict[str, Any], **arguments: Any
) -> ResolutionReport:
    """Call the active backend for ``tool``: what a public ``resolve_*`` does after validating.

    ``arguments`` are the tool's own (validated) arguments; ``options`` are
    backend-specific and must be declared by the backend.
    """
    backend = get_backend(tool)
    backend.check_options(options)
    report = backend.resolve(values, **arguments, **options)
    if not isinstance(report, ResolutionReport):
        raise TypeError(f"{tool} backend {backend.source!r} did not return a ResolutionReport")
    if len(report.results) != len(values):
        raise ValueError(
            f"{tool} backend {backend.source!r} returned {len(report.results)} results "
            f"for {len(values)} inputs"
        )
    return report


@contextmanager
def use_backend(backend: Backend) -> Iterator[Backend]:
    """Temporarily make ``backend`` the active one for its tool (tests, notebooks)."""
    _load_plugins()
    previous = _overrides.get(backend.tool)
    _overrides[backend.tool] = backend
    try:
        yield backend
    finally:
        if previous is None:
            _overrides.pop(backend.tool, None)
        else:
            _overrides[backend.tool] = previous
