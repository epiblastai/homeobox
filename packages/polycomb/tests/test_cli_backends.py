import json

from polycomb.cli import main
from polycomb.registry import RESOLVER_TOOLS
from polycomb.resolvers.backends import Backend, use_backend


def _rows(capsys) -> dict[str, dict]:
    assert main(["backends", "--json"]) == 0
    return {row["tool"]: row for row in json.loads(capsys.readouterr().out)}


def test_backends_lists_every_tool_as_builtin(capsys) -> None:
    rows = _rows(capsys)
    assert set(RESOLVER_TOOLS) <= set(rows)
    assert {row["source"] for row in rows.values()} == {"builtin"}
    assert all(row["description"] for row in rows.values())


def test_backends_shows_an_override(capsys) -> None:
    fake = Backend(
        tool="resolve_genes",
        resolve=lambda values, **kwargs: None,
        description="fake gene server",
        options=frozenset({"release"}),
        source="fake",
    )
    with use_backend(fake):
        row = _rows(capsys)["resolve_genes"]
    assert row == {
        "tool": "resolve_genes",
        "source": "fake",
        "options": ["release"],
        "description": "fake gene server",
    }


def test_backends_text_output(capsys) -> None:
    assert main(["backends"]) == 0
    out = capsys.readouterr().out
    assert "resolve_guide_sequences" in out and "builtin" in out
