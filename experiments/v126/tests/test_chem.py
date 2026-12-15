import polars as pl
import pytest
from rdkit import Chem

from experiments.v126.chem import (
    describe,
    has_halogen,
    neutral_mass,
    plain_key,
    scoring_key,
)


def test_scoring_key_is_the_same_with_and_without_stereo() -> None:
    rows = describe(["OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O", "OCC1OC(O)C(O)C(O)C1O"])
    assert [row[1] for row in rows] == ["WQZGKKKJIJFFOK", "WQZGKKKJIJFFOK"]
    assert rows[0][2] == pytest.approx(180.0634, abs=1e-3)
    assert rows[0][3] == "C6H12O6"


def test_unreadable_smiles_has_no_key() -> None:
    assert describe(["not a smiles"])[0][1] is None


def test_neutral_mass_removes_the_adduct_and_leaves_unknown_adducts_null() -> None:
    frame = pl.DataFrame(
        {
            "precursor_mz": [181.0707, 203.0526, 100.0],
            "adduct": ["[M+H]+", "[M+Na]+", "[M+Foo]+"],
        }
    )
    masses = neutral_mass(frame).to_list()
    assert masses[0] == pytest.approx(180.0634, abs=1e-3)
    assert masses[1] == pytest.approx(180.0634, abs=1e-3)
    assert masses[2] is None


def test_has_halogen() -> None:
    assert has_halogen("CCCl")
    assert not has_halogen("CCO")


def test_keys_are_empty_when_inchi_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: Chem.Mol) -> str:
        raise Chem.KekulizeException("Can't kekulize mol")

    mol = Chem.MolFromSmiles("CCO")
    monkeypatch.setattr(Chem, "MolToInchiKey", fail)
    assert plain_key(mol) == ""
    assert scoring_key(mol) is None
