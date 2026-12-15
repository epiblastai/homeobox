import pytest

from polycomb import cellosaurus_tables, ensembl_tables, genes, pubchem_tables, references
from polycomb.resolvers import backends
from tests.build_apps.ensembl_fixtures import DATABASE, ENTRIES, write_dump


@pytest.fixture(autouse=True)
def _builtin_backends_only(monkeypatch):
    """Test polycomb's own backends even when a backend plugin is installed."""
    monkeypatch.setattr(backends, "_overrides", {})
    monkeypatch.setattr(backends, "_plugins_loaded", True)


# A slice of Ensembl's /info/species: zebrafish, plus dog, whose reference
# genome shares its name with a breed.
ENSEMBL_SPECIES = [
    {
        "name": "danio_rerio",
        "common_name": "zebrafish",
        "display_name": "Zebrafish",
        "strain": None,
        "aliases": ["zebrafish", "danio rerio", "d_rerio"],
    },
    {
        "name": "canis_lupus_familiaris",
        "common_name": "dog",
        "display_name": "Dog",
        "strain": "reference",
        "aliases": ["dog", "canis familiaris"],
    },
    {
        "name": "canis_lupus_familiarisboxer",
        "common_name": "dog",
        "display_name": "Dog - Boxer",
        "strain": "boxer",
        "aliases": [],
    },
]


@pytest.fixture(autouse=True)
def _no_remote_ensembl_species(monkeypatch):
    """Serve organism-name lookups from ``ENSEMBL_SPECIES``, not Ensembl REST."""
    monkeypatch.setattr(genes, "_fetch_ensembl_species", lambda: ENSEMBL_SPECIES)
    monkeypatch.setattr(genes, "_ensembl_species_by_alias", None)


@pytest.fixture(autouse=True)
def _isolated_config(tmp_path, monkeypatch):
    """Keep tests off the user's ``~/.polycomb/config.json``."""
    monkeypatch.setattr(references, "CONFIG_PATH", tmp_path / ".polycomb" / "config.json")


@pytest.fixture(autouse=True)
def _no_remote_ensembl_tables(tmp_path, monkeypatch):
    """Keep the Ensembl reference tables off Hugging Face: a test that needs them
    uses ``ensembl_db``."""
    monkeypatch.setenv(ensembl_tables.URI_VAR, str(tmp_path / "no_ensembl_tables"))
    monkeypatch.delenv(ensembl_tables.STORAGE_OPTIONS_VAR, raising=False)


@pytest.fixture(autouse=True)
def _no_remote_pubchem_tables(tmp_path, monkeypatch):
    """Keep the PubChem tables off Hugging Face: a test that needs them uses
    ``pubchem_db``."""
    monkeypatch.setenv(pubchem_tables.URI_VAR, str(tmp_path / "no_pubchem_tables"))
    monkeypatch.delenv(pubchem_tables.STORAGE_OPTIONS_VAR, raising=False)


@pytest.fixture(autouse=True)
def _no_remote_cellosaurus_tables(tmp_path, monkeypatch):
    """Keep the Cellosaurus tables off Hugging Face: a test that needs them uses
    ``cellosaurus_db``."""
    monkeypatch.setenv(cellosaurus_tables.URI_VAR, str(tmp_path / "no_cellosaurus_tables"))
    monkeypatch.delenv(cellosaurus_tables.STORAGE_OPTIONS_VAR, raising=False)


@pytest.fixture
def dump(tmp_path):
    from build_apps.ensembl.ensembl import CoreDump

    return CoreDump(write_dump(tmp_path / DATABASE))


@pytest.fixture
def make_snapshot(dump):
    """Build a snapshot from the fixtures, optionally with some genes removed."""
    from build_apps.ensembl.build import organism_tables, snapshot_from

    def make(ensembl_release=116, uniprot_release="2026_04", drop_genes=()):
        tables = organism_tables(dump, ENTRIES, "homo_sapiens")
        genes = tables["ensembl_gene_aliases"]
        tables["ensembl_gene_aliases"] = genes.filter(
            ~genes["ensembl_gene_id"].is_in(list(drop_genes))
        )
        return snapshot_from(ensembl_release, uniprot_release, {"homo_sapiens": DATABASE}, [tables])

    return make


@pytest.fixture
def ensembl_db(tmp_path, make_snapshot, monkeypatch):
    """Ensembl reference tables holding the fixture snapshot, set in the environment."""
    from build_apps.ensembl import build

    uri = str(tmp_path / "ensembl_db")
    build.write(build.connect(uri), make_snapshot(), log=lambda _: None)
    monkeypatch.setenv(ensembl_tables.URI_VAR, uri)
    return uri


@pytest.fixture
def pubchem_db(tmp_path, monkeypatch):
    """PubChem tables holding the fixture release, set in the environment."""
    from build_apps.pubchem import build
    from tests.build_apps.pubchem_fixtures import RELEASE, table_rows

    uri = str(tmp_path / "pubchem_db")
    build.write(build.connect(uri), RELEASE, table_rows(), log=lambda *_: None)
    monkeypatch.setenv(pubchem_tables.URI_VAR, uri)
    return uri


@pytest.fixture
def cellosaurus_db(tmp_path, monkeypatch):
    """Cellosaurus tables holding the fixture entries (release 57.0), set in the environment."""
    from build_apps.cellosaurus import build
    from tests.build_apps.cellosaurus_fixtures import write_file

    uri = str(tmp_path / "cellosaurus_db")
    release, tables, meta = build.build(write_file(tmp_path / "cellosaurus.txt"))
    build.write(build.connect(uri), release, tables, meta, log=lambda *_: None)
    monkeypatch.setenv(cellosaurus_tables.URI_VAR, uri)
    return uri
