from types import SimpleNamespace

import pytest

import polycomb
from polycomb import (
    OntologyEntity,
    resolve_genes,
    resolve_guide_sequences,
    resolve_molecules,
    resolve_ontology_terms,
    resolve_proteins,
)
from polycomb.ontologies import ENTITY_TO_TOOL
from polycomb.registry import RESOLVER_TOOLS
from polycomb.resolvers import backends
from polycomb.resolvers.backends import (
    Backend,
    get_backend,
    get_builtin,
    list_backends,
    use_backend,
)
from polycomb.resolvers.pipeline import ResolverContext, ResolverPipeline
from polycomb.types import GuideRnaResolution, Resolution, ResolutionReport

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
    backend = Backend.from_pipeline(TOOL, pipeline, options=options, source=source)
    return backend, builder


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
    assert backend is get_builtin(TOOL)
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


# ---------------------------------------------------------------------------
# Tools beyond guide RNAs
# ---------------------------------------------------------------------------

REGISTERED = sorted(RESOLVER_TOOLS)


class _Recorder:
    """A backend ``resolve`` that records its arguments and echoes the inputs."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict]] = []

    def __call__(self, values, **kwargs):
        self.calls.append((list(values), kwargs))
        results = [
            Resolution(input_value=v, resolved_value=v, confidence=1.0, source="fake")
            for v in values
        ]
        return ResolutionReport(
            tool="fake", total=len(results), resolved=len(results), unresolved=0,
            ambiguous=0, results=results,
        )  # fmt: skip


def test_every_tool_has_a_builtin_backend() -> None:
    tools = set(RESOLVER_TOOLS) | set(ENTITY_TO_TOOL.values())
    assert tools <= set(backends._builtins)
    assert set(ENTITY_TO_TOOL) == set(OntologyEntity)


@pytest.mark.parametrize("tool", REGISTERED)
def test_override_reaches_every_migrated_tool(isolated_plugins, tool) -> None:
    recorder = _Recorder()
    with use_backend(Backend(tool=tool, resolve=recorder, source="fake")):
        spec = RESOLVER_TOOLS[tool]
        via_registry = spec.fn(**{spec.values_param: ["x"]})
        direct = getattr(polycomb, tool)(["y"])
    assert [r.source for r in via_registry.results + direct.results] == ["fake", "fake"]
    assert [values for values, _ in recorder.calls] == [["x"], ["y"]]


def test_contract_arguments_reach_the_backend(isolated_plugins) -> None:
    recorder = _Recorder()
    with use_backend(Backend(tool="resolve_genes", resolve=recorder, source="fake")):
        resolve_genes(["TP53"], organism="mouse", input_type="symbol")
    assert recorder.calls == [(["TP53"], {"organism": "mouse", "input_type": "symbol"})]


@pytest.mark.parametrize(
    ("fn", "bad"),
    [(resolve_genes, "protein"), (resolve_proteins, "ensembl_id"), (resolve_molecules, "inchi")],
)
def test_contract_rejects_unknown_input_type(isolated_plugins, fn, bad) -> None:
    recorder = _Recorder()
    tool = fn.__name__
    with use_backend(Backend(tool=tool, resolve=recorder, source="fake")):
        with pytest.raises(ValueError, match="input_type"):
            fn(["x"], input_type=bad)
    assert recorder.calls == []


def test_backend_must_return_one_result_per_input(isolated_plugins) -> None:
    def short(values, **kwargs):
        return _Recorder()(values[:1])

    with use_backend(Backend(tool="resolve_genes", resolve=short, source="short")):
        with pytest.raises(ValueError, match="returned 1 results for 2 inputs"):
            resolve_genes(["A", "B"])


def test_plugin_can_delegate_to_builtin(isolated_plugins) -> None:
    builtin = get_builtin("resolve_genes")
    seen = []

    def partial(values, **kwargs):
        seen.append(values)
        return builtin.resolve(values, **kwargs)

    isolated_plugins(
        _entry_point("partial", lambda: [Backend(tool="resolve_genes", resolve=partial)])
    )
    assert get_backend("resolve_genes").source == "partial"
    assert get_builtin("resolve_genes") is builtin
    report = resolve_genes([], organism="human")
    assert seen == [[]] and report.total == 0


@pytest.mark.parametrize("entity", list(OntologyEntity))
def test_resolve_ontology_terms_reaches_the_entity_tool(isolated_plugins, entity) -> None:
    tool = ENTITY_TO_TOOL[entity]
    recorder = _Recorder()
    with use_backend(Backend(tool=tool, resolve=recorder, source="fake")):
        generic = resolve_ontology_terms(["x"], entity, organism="human")
        wrapper = getattr(polycomb, tool)(["y"])
    assert [r.source for r in generic.results + wrapper.results] == ["fake", "fake"]
    # organism only reaches the backend for development stages
    expected = {"organism": "human"} if entity == OntologyEntity.DEVELOPMENT_STAGE else {}
    assert recorder.calls[0] == (["x"], expected)


def test_development_stage_wrapper_passes_organism(isolated_plugins) -> None:
    recorder = _Recorder()
    tool = "resolve_development_stages"
    with use_backend(Backend(tool=tool, resolve=recorder, source="fake")):
        polycomb.resolve_development_stages(["adult"], organism="mouse")
    assert recorder.calls == [(["adult"], {"organism": "mouse"})]


def test_builtin_ontology_backend_labels_report_with_its_tool(isolated_plugins) -> None:
    report = resolve_ontology_terms(["female"], OntologyEntity.SEX)
    assert report.tool == "resolve_sexes"
    assert report.results[0].resolved_value is not None
