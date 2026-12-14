"""polycomb's built-in molecule backend against the PubChem tables."""

import pytest

from build_apps.pubchem import build, tables
from polycomb import molecules, pubchem_tables
from polycomb.molecules import resolve_molecules
from tests.build_apps.pubchem_fixtures import ASPIRIN_KEY, CAFFEINE_KEY, RELEASE, table_rows

SMILES_KEYS = {"aspirin-smiles": ASPIRIN_KEY, "caffeine-smiles": CAFFEINE_KEY}
ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"
# What results report for aspirin's SMILES: canonicalized when RDKit is installed.
ASPIRIN_CANONICAL = molecules.canonicalize_smiles(ASPIRIN) or ASPIRIN


@pytest.fixture
def live(monkeypatch):
    """Record calls to live PubChem and ChEMBL, which find nothing."""
    calls = []

    def record(name, result):
        def fake(*args, **kwargs):
            calls.append((name, args))
            return result

        monkeypatch.setattr(molecules, name, fake)

    record("_pubchem_get_cids", [])
    record("_pubchem_get_compound", None)
    record("_chembl_search_by_name", None)
    return calls


@pytest.fixture
def fake_inchi_keys(monkeypatch):
    """InChIKeys without RDKit."""
    monkeypatch.setattr(pubchem_tables, "inchi_key", SMILES_KEYS.get)


def resolve(value, **kwargs):
    return resolve_molecules([value], **kwargs).results[0]


def test_reader_matches_the_build():
    assert pubchem_tables.COMPOUNDS == tables.COMPOUNDS
    assert pubchem_tables.SYNONYMS == tables.SYNONYMS
    assert pubchem_tables.DEFAULT_URI == f"hf://datasets/{build.HF_REPO}"


def test_name_by_title(pubchem_db, live):
    r = resolve("Aspirin hydrochloride")
    assert (r.resolved_value, r.pubchem_cid, r.confidence) == ("Aspirin", 2244, 1.0)
    assert r.source == "pubchem_tables:title"
    # Another compound's synonym does not compete with a title.
    assert r.alternatives == ["300"]
    assert (r.canonical_smiles, r.inchi_key) == (ASPIRIN_CANONICAL, ASPIRIN_KEY)
    assert (r.iupac_name, r.pubchem_release) == ("2-acetyloxybenzoic acid", RELEASE)
    assert live == []


def test_name_by_synonym(pubchem_db, live):
    r = resolve("ACETYLSALICYLIC ACID")
    assert (r.resolved_value, r.pubchem_cid, r.confidence) == ("Acetylsalicylic acid", 2244, 0.9)
    assert r.source == "pubchem_tables:synonym"


def test_name_tie_prefers_lowest_cid(pubchem_db, live):
    r = resolve("shared name")
    assert (r.pubchem_cid, r.confidence, r.alternatives) == (200, 0.7, ["300"])


def test_name_without_structure(pubchem_db, live):
    r = resolve("D-glucose")
    assert (r.pubchem_cid, r.canonical_smiles, r.inchi_key) == (5793, None, None)


def test_controls_skip_the_tables(pubchem_db, live):
    r = resolve("DMSO")
    assert (r.resolved_value, r.source) == ("DMSO", "control_detection")


def test_missed_names_fall_back_to_live_services(pubchem_db, live):
    r = resolve("not a compound")
    assert (r.resolved_value, r.source, r.pubchem_release) == (None, "none", RELEASE)
    assert [name for name, _ in live] == ["_pubchem_get_cids", "_chembl_search_by_name"]


def test_smiles_by_inchi_key(pubchem_db, live, fake_inchi_keys):
    r = resolve("aspirin-smiles", input_type="smiles")
    assert (r.pubchem_cid, r.confidence, r.source) == (2244, 1.0, "pubchem_tables:inchi_key")
    assert r.resolved_value == r.canonical_smiles == ASPIRIN_CANONICAL
    assert r.iupac_name == "2-acetyloxybenzoic acid"

    tie = resolve("caffeine-smiles", input_type="smiles")
    assert (tie.pubchem_cid, tie.confidence, tie.alternatives) == (2519, 0.7, ["2520"])
    assert live == []


def test_missed_smiles_fall_back_to_live_pubchem(pubchem_db, live, fake_inchi_keys):
    r = resolve("C1CC1", input_type="smiles")
    assert r.source in {"rdkit", "none"}
    assert live[0][0] == "_pubchem_get_cids"


def test_inchi_key_from_rdkit():
    pytest.importorskip("rdkit")
    assert pubchem_tables.inchi_key(ASPIRIN) == ASPIRIN_KEY
    assert pubchem_tables.inchi_key("not smiles") is None


def test_cid(pubchem_db, live):
    r = resolve(" 2244 ", input_type="cid")
    assert (r.resolved_value, r.pubchem_cid, r.confidence) == ("2-acetyloxybenzoic acid", 2244, 1.0)
    assert (r.source, r.inchi_key) == ("pubchem_tables:cid", ASPIRIN_KEY)
    # No IUPAC name: the CID stands in.
    assert resolve("2519", input_type="cid").resolved_value == "2519"
    assert live == []


def test_missed_cids_fall_back_to_live_pubchem(pubchem_db, live):
    assert resolve("999999", input_type="cid").resolved_value is None
    assert resolve("abc", input_type="cid").resolved_value is None
    assert [name for name, _ in live] == ["_pubchem_get_compound"]


def test_snapshot_pins_both_tables(pubchem_db, live):
    rows = table_rows()
    newer = {
        tables.COMPOUNDS: rows[tables.COMPOUNDS],
        tables.SYNONYMS: lambda: (
            f.filter(f["pubchem_cid"] != 300) for f in rows[tables.SYNONYMS]()
        ),
    }
    build.write(build.connect(pubchem_db), "2026-12-14", newer, log=lambda *_: None)

    latest = resolve("shared name")
    assert (latest.pubchem_cid, latest.confidence, latest.pubchem_release) == (
        200,
        0.9,
        "2026-12-14",
    )
    pinned = resolve("shared name", snapshot="pubchem-2026-12-01")
    assert (pinned.confidence, pinned.pubchem_release) == (0.7, RELEASE)
    assert pinned.canonical_smiles == (molecules.canonicalize_smiles("CCO") or "CCO")


def test_empty_input_needs_no_tables():
    assert resolve_molecules([]).total == 0


def test_unknown_options_are_refused(pubchem_db):
    with pytest.raises(TypeError, match="snapshot"):
        resolve_molecules(["aspirin"], release="2026-12-01")
