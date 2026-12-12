from types import SimpleNamespace

import pytest

from polycomb import guide_rna, resolve_guide_sequences
from polycomb.registry import RESOLVER_TOOLS
from polycomb.resolvers import backends
from polycomb.resolvers.backends import Backend, get_backend, list_backends, use_backend
from polycomb.resolvers.pipeline import ResolverContext, ResolverPipeline
from polycomb.types import GuideRnaResolution

TOOL = "resolve_guide_sequences"


class _EchoBuilder:
    """Resolve every key to itself and record the context it saw."""

    def __init__(self) -> None:
        self.contexts: list[ResolverContext] = []

    def build(self, key, original, picked, ctx):
        self.contexts.append(ctx)
        return GuideRnaResolution(
            input_value=original,
            resolved_value=key,
            confidence=1.0,
            source="fake",
            assembly=ctx.extras.get("assembly"),
        )


def _fake_backend(options=frozenset(), source="fake") -> tuple[Backend, _EchoBuilder]:
    builder = _EchoBuilder()
    pipeline = ResolverPipeline(tool=TOOL, result_builder=builder)
    return Backend(tool=TOOL, pipeline=pipeline, options=options, source=source), builder


@pytest.fixture
def isolated_plugins(monkeypatch):
    """Reset plugin state so each test controls which entry points exist."""
    monkeypatch.setattr(backends, "_overrides", {})
    monkeypatch.setattr(backends, "_plugins_loaded", False)

    def install(*eps):
        monkeypatch.setattr(backends, "entry_points", lambda group: list(eps))

    install()
    return install


def _entry_point(name, factory):
    return SimpleNamespace(name=name, value=f"tests:{name}", load=lambda: factory)


def test_builtin_guide_backend_is_registered(isolated_plugins) -> None:
    backend = get_backend(TOOL)
    assert backend.source == "builtin"
    assert backend.pipeline is guide_rna.guide_pipeline
    assert TOOL in list_backends()


def test_override_reaches_direct_import_and_registry(isolated_plugins) -> None:
    fake, _ = _fake_backend()
    with use_backend(fake):
        direct = resolve_guide_sequences(["acgt"])
        via_registry = RESOLVER_TOOLS[TOOL].fn(sequences=["acgt"])
    assert direct.results[0].source == "fake"
    assert via_registry.results[0].source == "fake"
    assert get_backend(TOOL).source == "builtin"


def test_declared_options_reach_pipeline_extras(isolated_plugins) -> None:
    fake, builder = _fake_backend(options=frozenset({"assembly"}))
    with use_backend(fake):
        report = resolve_guide_sequences(["ACGT"], organism="mouse", assembly="mm10")
    assert report.results[0].assembly == "mm10"
    assert builder.contexts[0].organism == "mouse"


def test_undeclared_option_is_rejected(isolated_plugins) -> None:
    with pytest.raises(TypeError, match="does not accept option"):
        resolve_guide_sequences(["ACGT"], assembly="hg19")


def test_builtin_rejects_unsupported_organism(isolated_plugins) -> None:
    with pytest.raises(ValueError, match="Unsupported organism"):
        resolve_guide_sequences(["ACGT"], organism="zebrafish")


def test_entry_point_plugin_overrides_builtin(isolated_plugins) -> None:
    fake, _ = _fake_backend(source="ignored")
    isolated_plugins(_entry_point("bowtie", lambda: [fake]))
    backend = get_backend(TOOL)
    assert backend.source == "bowtie"  # source comes from the entry point name
    assert resolve_guide_sequences(["ACGT"]).results[0].source == "fake"


def test_two_plugins_for_one_tool_is_an_error(isolated_plugins) -> None:
    first, _ = _fake_backend()
    second, _ = _fake_backend()
    isolated_plugins(_entry_point("a", lambda: [first]), _entry_point("b", lambda: [second]))
    with pytest.raises(RuntimeError, match="both override"):
        get_backend(TOOL)


def test_broken_plugin_fails_loudly(isolated_plugins) -> None:
    def boom():
        raise ImportError("missing modal")

    isolated_plugins(_entry_point("broken", boom))
    with pytest.raises(RuntimeError, match="broken"):
        get_backend(TOOL)
