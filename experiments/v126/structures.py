"""候補の構造ごとのグラフと断片。全部の構造を 1 本の配列に並べ、offsets で区切って持つ。

断片は結合を切ってできる原子の集まりで、切り方は次の 3 つ。
- 環の外の結合を 1 本切った両側（kind 0 は小さい側、1 は大きい側）。
- 環の外の結合を 2 本切った間の部分（kind 2）。
- 同じ環の結合を 2 本切ってつながりが切れたときの両側（kind 3）。
"""

import multiprocessing as mp
from dataclasses import dataclass
from itertools import combinations
from multiprocessing.pool import Pool
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from rdkit import Chem, rdBase
from torch import Tensor

from .config import CACHE, STRUCTURES
from .pool import read_pool

MAX_FRAGMENTS = 1024
# 環の外の結合がこれより多い分子は、2 本切りの組が多すぎるので 1 本切りと環の 2 本切りだけにする
MAX_BRIDGES_FOR_PAIRS = 40
# 原子の特徴（原子番号、結合している原子の数、形式電荷 + 2、水素の数、混成、芳香族か、環にあるか）ごとの値の数
ATOM_SIZES = (119, 7, 5, 5, 6, 2, 2)
# 結合の特徴（結合の種類、共役か、環にあるか）ごとの値の数
BOND_SIZES = (5, 2, 2)
N_KINDS = 4
BOND_TYPES = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
HYBRIDIZATIONS = {
    Chem.HybridizationType.S: 1,
    Chem.HybridizationType.SP: 2,
    Chem.HybridizationType.SP2: 3,
    Chem.HybridizationType.SP3: 4,
    Chem.HybridizationType.SP3D: 5,
}
HYDROGEN_MASS = 1.00782503207


def atom_masses(mol: Chem.Mol) -> np.ndarray:
    """原子ごとの精密質量（結合している水素を含む）。"""
    table = Chem.GetPeriodicTable()
    masses = np.zeros(mol.GetNumAtoms())
    for atom in mol.GetAtoms():
        number = atom.GetAtomicNum()
        isotope = atom.GetIsotope()
        base = (
            table.GetMassForIsotope(number, isotope)
            if isotope
            else table.GetMostCommonIsotopeMass(number)
        )
        masses[atom.GetIdx()] = base + atom.GetTotalNumHs() * HYDROGEN_MASS
    return masses


def cut_fragments(mol: Chem.Mol) -> list[tuple[int, int, int, int]]:
    """断片の（原子の集まりのビット、切り方、切った結合、2 本目の切った結合）。同じ原子の集まりは最初の 1 つだけ残す。

    NOTE: 上限を超えるときに 1 本切りを優先して残すよう、1 本切り、環の 2 本切り、環の外の 2 本切りの順に足す
    """
    n_atoms = mol.GetNumAtoms()
    adjacency = [0] * n_atoms
    ends = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adjacency[a] |= 1 << b
        adjacency[b] |= 1 << a
        ends.append((a, b))

    def reach(start: int) -> int:
        seen = 1 << start
        frontier = seen
        while frontier:
            low = frontier & -frontier
            frontier ^= low
            added = adjacency[low.bit_length() - 1] & ~seen
            seen |= added
            frontier |= added
        return seen

    def toggle(bond_index: int) -> None:
        a, b = ends[bond_index]
        adjacency[a] ^= 1 << b
        adjacency[b] ^= 1 << a

    found: dict[int, tuple[int, int, int]] = {}
    bridges = [bond.GetIdx() for bond in mol.GetBonds() if not bond.IsInRing()]
    sides: dict[int, tuple[int, int]] = {}
    for index in bridges:
        toggle(index)
        a, b = ends[index]
        side_a, side_b = reach(a), reach(b)
        toggle(index)
        sides[index] = (side_a, side_b)
        small, large = sorted((side_a, side_b), key=int.bit_count)
        found.setdefault(small, (0, index, -1))
        found.setdefault(large, (1, index, -1))
    for ring in mol.GetRingInfo().BondRings():
        for first, second in combinations(ring, 2):
            toggle(first)
            toggle(second)
            a, b = ends[first]
            side_a = reach(a)
            if not (side_a >> b) & 1:
                found.setdefault(side_a, (3, first, second))
                found.setdefault(reach(b), (3, first, second))
            toggle(first)
            toggle(second)
    if len(bridges) <= MAX_BRIDGES_FOR_PAIRS:
        for first, second in combinations(bridges, 2):
            a2, _ = ends[second]
            a1, _ = ends[first]
            toward_second = (
                sides[first][0] if (sides[first][0] >> a2) & 1 else sides[first][1]
            )
            toward_first = (
                sides[second][0] if (sides[second][0] >> a1) & 1 else sides[second][1]
            )
            middle = toward_second & toward_first
            if middle:
                found.setdefault(middle, (2, first, second))
    return [(mask, *value) for mask, value in list(found.items())[:MAX_FRAGMENTS]]


def describe_structure(smiles: str) -> dict[str, np.ndarray]:
    """1 つの構造のグラフと断片の配列。"""
    mol = Chem.MolFromSmiles(smiles)
    n_atoms = mol.GetNumAtoms()
    atoms = np.zeros((n_atoms, len(ATOM_SIZES)), dtype=np.uint8)
    for atom in mol.GetAtoms():
        atoms[atom.GetIdx()] = (
            min(atom.GetAtomicNum(), 118),
            min(atom.GetDegree(), 6),
            min(max(atom.GetFormalCharge() + 2, 0), 4),
            min(atom.GetTotalNumHs(), 4),
            HYBRIDIZATIONS.get(atom.GetHybridization(), 0),
            atom.GetIsAromatic(),
            atom.IsInRing(),
        )
    bonds = np.array(
        [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()],
        dtype=np.uint16,
    ).reshape(-1, 2)
    bond_features = np.array(
        [
            (BOND_TYPES.get(b.GetBondType(), 0), b.GetIsConjugated(), b.IsInRing())
            for b in mol.GetBonds()
        ],
        dtype=np.uint8,
    ).reshape(-1, len(BOND_SIZES))
    masses = atom_masses(mol)
    n_bytes = (n_atoms + 7) // 8
    fragments = cut_fragments(mol)
    members = np.frombuffer(
        b"".join(mask.to_bytes(n_bytes, "little") for mask, *_ in fragments),
        dtype=np.uint8,
    )
    fragment_masses = np.array(
        [
            masses[[i for i in range(n_atoms) if (mask >> i) & 1]].sum()
            for mask, *_ in fragments
        ],
        dtype=np.float32,
    )
    return {
        "atoms": atoms,
        "bonds": bonds,
        "bond_features": bond_features,
        "fragment_masses": fragment_masses,
        "fragment_kinds": np.array([item[1] for item in fragments], dtype=np.uint8),
        "fragment_cuts": np.array(
            [item[2:] for item in fragments], dtype=np.int16
        ).reshape(-1, 2),
        "members": members,
    }


ARRAYS = (
    "atoms",
    "bonds",
    "bond_features",
    "fragment_masses",
    "fragment_kinds",
    "fragment_cuts",
    "members",
)
OFFSETS = ("atoms", "bonds", "fragment_masses", "members")


def join_structures(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """1 つずつの構造の配列を 1 本につなぐ。区切りは *_offsets に入れる。"""
    joined = {name: np.concatenate([part[name] for part in parts]) for name in ARRAYS}
    for name in OFFSETS:
        joined[f"{name}_offsets"] = np.r_[
            0, np.cumsum([len(part[name]) for part in parts])
        ]
    return joined


def _describe_chunk(smiles: list[str]) -> dict[str, np.ndarray]:
    rdBase.DisableLog("rdApp.*")
    parts = [describe_structure(text) for text in smiles]
    joined = {name: np.concatenate([part[name] for part in parts]) for name in ARRAYS}
    for name in OFFSETS:
        joined[f"{name}_count"] = np.array(
            [len(part[name]) for part in parts], dtype=np.int64
        )
    return joined


def write_structures(smiles: list[str], workers: Pool, folder: Path) -> None:
    """smiles の順の全部の構造の配列を folder に書く。"""
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    parts = []
    for i, part in enumerate(workers.imap(_describe_chunk, chunks)):
        parts.append(part)
        if i % 50 == 0:
            print(f"{i}/{len(chunks)}", flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ARRAYS:
        np.save(folder / f"{name}.npy", np.concatenate([part[name] for part in parts]))
    for name in OFFSETS:
        counts = np.concatenate([part[f"{name}_count"] for part in parts])
        np.save(folder / f"{name}_offsets.npy", np.r_[0, np.cumsum(counts)])


def build_structures(n_jobs: int = 30) -> None:
    """候補の表の全部の構造の配列を書く。"""
    with mp.get_context("spawn").Pool(n_jobs) as pool:
        write_structures(read_pool()["smiles"].to_list(), pool, STRUCTURES)


def expand_ranges(start: Tensor, count: Tensor) -> tuple[Tensor, Tensor]:
    """start[i] から count[i] 個の連番を並べた位置と、それぞれの i。"""
    owner = torch.arange(len(start), device=start.device).repeat_interleave(count)
    begin = (torch.cumsum(count, 0) - count).repeat_interleave(count)
    return owner, torch.arange(
        int(count.sum()), device=start.device
    ) - begin + start.repeat_interleave(count)


class StructureBatch(NamedTuple):
    atoms: Tensor
    source: Tensor
    target: Tensor
    bond_features: Tensor
    atom_owner: Tensor
    n_atoms: Tensor
    fragment_owner: Tensor
    fragment_masses: Tensor
    fragment_kinds: Tensor
    cut_atoms: Tensor
    member_fragment: Tensor
    member_atom: Tensor
    molecule_mass: Tensor


@dataclass(frozen=True)
class Structures:
    """全部の構造の配列を載せたもの。batch で構造の番号の組から入力を作る。"""

    atoms: Tensor
    atom_offsets: Tensor
    bonds: Tensor
    bond_features: Tensor
    bond_offsets: Tensor
    fragment_masses: Tensor
    fragment_kinds: Tensor
    fragment_cuts: Tensor
    fragment_offsets: Tensor
    members: Tensor
    member_offsets: Tensor
    molecule_mass: Tensor

    def batch(self, index: Tensor) -> StructureBatch:
        atom_start = self.atom_offsets[index]
        atom_count = self.atom_offsets[index + 1] - atom_start
        atom_owner, atom_position = expand_ranges(atom_start, atom_count)
        atom_shift = torch.cumsum(atom_count, 0) - atom_count

        bond_start = self.bond_offsets[index]
        bond_count = self.bond_offsets[index + 1] - bond_start
        bond_owner, bond_position = expand_ranges(bond_start, bond_count)
        ends = self.bonds[bond_position].long() + atom_shift[bond_owner][:, None]
        source = torch.cat([ends[:, 0], ends[:, 1]])
        target = torch.cat([ends[:, 1], ends[:, 0]])
        bond_features = self.bond_features[bond_position].long().repeat(2, 1)

        fragment_start = self.fragment_offsets[index]
        fragment_count = self.fragment_offsets[index + 1] - fragment_start
        fragment_owner, fragment_position = expand_ranges(
            fragment_start, fragment_count
        )
        fragment_shift = torch.cumsum(fragment_count, 0) - fragment_count

        # 切った結合の両端の原子の、バッチの中の番号。切っていない結合は -1
        cuts = self.fragment_cuts[fragment_position].long()
        positions = cuts + bond_start[fragment_owner][:, None]
        cut_ends = (
            self.bonds[positions.clamp(min=0)].long()
            + atom_shift[fragment_owner][:, None, None]
        )
        cut_atoms = torch.where((cuts >= 0)[:, :, None], cut_ends, -1).flatten(1)

        # 原子の集まりのビットを、（断片、原子）の組に広げる
        n_bytes = (atom_count + 7) // 8
        member_start = self.member_offsets[index]
        member_count = fragment_count * n_bytes
        byte_owner, byte_position = expand_ranges(member_start, member_count)
        local = byte_position - member_start[byte_owner]
        byte_fragment = fragment_shift[byte_owner] + local // n_bytes[byte_owner]
        byte_atom = local % n_bytes[byte_owner]
        bits = (
            self.members[byte_position].long()[:, None]
            >> torch.arange(8, device=index.device)
        ) & 1
        row, bit = bits.nonzero(as_tuple=True)
        return StructureBatch(
            self.atoms[atom_position].long(),
            source,
            target,
            bond_features,
            atom_owner,
            atom_count,
            fragment_owner,
            self.fragment_masses[fragment_position].double(),
            self.fragment_kinds[fragment_position].long(),
            cut_atoms,
            byte_fragment[row],
            byte_atom[row] * 8 + bit + atom_shift[byte_owner[row]],
            self.molecule_mass[index],
        )


def make_structures(
    arrays: dict[str, np.ndarray], mass: np.ndarray, device: str | torch.device
) -> Structures:
    """配列を GPU に載せる。mass は構造ごとの質量。"""

    def load(name: str) -> Tensor:
        return torch.from_numpy(arrays[name]).to(device)

    return Structures(
        load("atoms"),
        load("atoms_offsets"),
        load("bonds").int(),
        load("bond_features"),
        load("bonds_offsets"),
        load("fragment_masses"),
        load("fragment_kinds"),
        load("fragment_cuts"),
        load("fragment_masses_offsets"),
        load("members"),
        load("members_offsets"),
        torch.from_numpy(mass.astype(np.float32)).to(device),
    )


def load_structures(
    folder: Path, mass: np.ndarray, device: str | torch.device
) -> Structures:
    names = (*ARRAYS, *(f"{name}_offsets" for name in OFFSETS))
    return make_structures(
        {name: np.load(folder / f"{name}.npy") for name in names}, mass, device
    )


def read_structures(device: str | torch.device) -> Structures:
    return load_structures(
        STRUCTURES,
        pl.read_parquet(CACHE / "pool.parquet", columns=["mass"])["mass"].to_numpy(),
        device,
    )
