import pytest

from polycomb.resolvers import backends


@pytest.fixture(autouse=True)
def _builtin_backends_only(monkeypatch):
    """Test polycomb's own backends even when a backend plugin is installed."""
    monkeypatch.setattr(backends, "_overrides", {})
    monkeypatch.setattr(backends, "_plugins_loaded", True)
