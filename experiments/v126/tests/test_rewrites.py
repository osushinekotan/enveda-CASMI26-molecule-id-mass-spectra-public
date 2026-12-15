import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from experiments.v126.rewrites import ADDITIONS, CORE, GROUPS, apply_edit

EDIT_BY_NAME = {edit.name: edit for edits in GROUPS.values() for edit in edits}


def products_of(smiles: str, name: str) -> set[str]:
    return set(apply_edit(Chem.MolFromSmiles(smiles), EDIT_BY_NAME[name]))


def test_groups_hold_the_removals_in_core_and_the_additions_apart() -> None:
    assert len(CORE) == 23
    assert len(ADDITIONS) == 11
    assert all(edit.name.startswith("de") for edit in CORE[12:])
    assert not any(edit.name.startswith("de") for edit in ADDITIONS)
    assert "methoxylation" not in EDIT_BY_NAME
    assert "dehydrogenation" not in EDIT_BY_NAME


def test_no_edit_keeps_the_mass_so_the_answer_is_never_its_own_seed() -> None:
    assert min(abs(edit.mass) for edit in EDIT_BY_NAME.values()) > 2


@pytest.mark.parametrize(
    ("seed", "name"),
    [
        ("c1ccccc1", "hydroxylation"),
        ("Oc1ccccc1", "methylation"),
        ("CCO", "acetylation"),
        ("OCC1OC(O)C(O)C(O)C1O", "hexosylation"),
        ("Oc1ccccc1", "sulfation"),
    ],
)
def test_product_mass_moves_by_the_mass_of_the_edit(seed: str, name: str) -> None:
    edit = EDIT_BY_NAME[name]
    before = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(seed))
    products = products_of(seed, name)
    assert products
    for text in products:
        after = rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(text))
        assert after - before == pytest.approx(edit.mass, abs=1e-3)


@pytest.mark.parametrize(
    ("seed", "forward", "backward"),
    [
        ("Oc1ccccc1", "methylation", "demethylation"),
        ("CCO", "acetylation", "deacetylation"),
        ("Oc1ccccc1", "sulfation", "desulfation"),
    ],
)
def test_the_opposite_edit_brings_the_seed_back(
    seed: str, forward: str, backward: str
) -> None:
    flat = Chem.CanonSmiles(seed)
    assert any(
        flat in products_of(text, backward) for text in products_of(seed, forward)
    )
