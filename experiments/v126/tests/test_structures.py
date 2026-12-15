import numpy as np
import pytest
import torch
from rdkit import Chem

from experiments.v126.structures import (
    MAX_FRAGMENTS,
    Structures,
    atom_masses,
    cut_fragments,
    describe_structure,
    expand_ranges,
    join_structures,
    make_structures,
)


def masks_of(smiles: str) -> set[int]:
    return {item[0] for item in cut_fragments(Chem.MolFromSmiles(smiles))}


def test_one_bridge_gives_both_sides() -> None:
    # C(0)-C(1)-O(2): 1 本切りは {0} と {1,2}、{0,1} と {2}。2 本切りの間は {1}
    assert masks_of("CCO") == {0b001, 0b110, 0b011, 0b100, 0b010}


def test_kinds_label_the_smaller_side_first() -> None:
    fragments = {item[0]: item[1] for item in cut_fragments(Chem.MolFromSmiles("CCO"))}
    assert fragments[0b001] == 0
    assert fragments[0b110] == 1
    assert fragments[0b010] == 2


def test_ring_needs_two_cuts() -> None:
    fragments = cut_fragments(Chem.MolFromSmiles("C1CC1"))
    assert {item[1] for item in fragments} == {3}
    assert {item[0] for item in fragments} == {0b001, 0b010, 0b100, 0b011, 0b101, 0b110}


def test_fragment_mass_counts_the_attached_hydrogens() -> None:
    mol = Chem.MolFromSmiles("CCO")
    assert atom_masses(mol).sum() == pytest.approx(46.0419, abs=1e-3)
    described = describe_structure("CCO")
    # 最初の断片はメチル基の側
    assert described["fragment_masses"][0] == pytest.approx(15.0235, abs=1e-3)
    assert described["members"].tolist()[0] == 0b001


def test_fragments_stop_at_the_limit() -> None:
    long_chain = "C" * 60
    assert len(cut_fragments(Chem.MolFromSmiles(long_chain))) <= MAX_FRAGMENTS


def test_expand_ranges() -> None:
    owner, position = expand_ranges(torch.tensor([5, 0]), torch.tensor([2, 3]))
    assert owner.tolist() == [0, 0, 1, 1, 1]
    assert position.tolist() == [5, 6, 0, 1, 2]


def as_structures(smiles: list[str]) -> Structures:
    return make_structures(
        join_structures([describe_structure(text) for text in smiles]),
        np.array([46.0, 44.0]),
        "cpu",
    )


def test_batch_shifts_atoms_and_expands_members() -> None:
    structures = as_structures(["CCO", "CCC"])
    batch = structures.batch(torch.tensor([1, 0]))
    # 2 つ目の構造（CCO）の原子は 3 番から
    assert batch.atom_owner.tolist() == [0, 0, 0, 1, 1, 1]
    assert batch.n_atoms.tolist() == [3, 3]
    first_of_second = int((batch.fragment_owner == 1).nonzero()[0])
    members = batch.member_atom[batch.member_fragment == first_of_second]
    assert members.tolist() == [3]
    cut = batch.cut_atoms[first_of_second].tolist()
    assert cut[:2] == [3, 4]
    assert cut[2:] == [-1, -1]
