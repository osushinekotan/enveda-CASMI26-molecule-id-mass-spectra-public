"""PubChem の種の表。

行は質量の昇順で、Morgan 指紋（半径 2、4096 ビット）の ON ビットと SMILES を持つ。指紋は 4096 で作ってあるが、2048 で割った余りが RDKit の 2048 ビットの指紋と同じになるので、指紋予測と候補の表の指紋にそのまま合わせられる。
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from rdkit import Chem

from .chem import flat_mol, plain_key
from .config import pubchem_seeds_path, seed_records_path
from .fingerprints import N_BITS


@dataclass(frozen=True)
class SeedTable:
    mass: np.ndarray
    # 行 i の ON ビットは bits[offsets[i]:offsets[i + 1]]
    offsets: np.ndarray
    bits: np.ndarray
    smiles_offsets: np.ndarray
    smiles_bytes: np.ndarray


def read_seed_table() -> SeedTable:
    # NOTE: 表は 19 GB あるので、窓の分だけ読めるよう memmap で開く
    folder = pubchem_seeds_path()
    return SeedTable(
        **{
            name: np.load(folder / f"{name}.npy", mmap_mode="r")
            for name in SeedTable.__dataclass_fields__
        }
    )


@dataclass(frozen=True)
class SeedRecords:
    """種の表の行ごとの PubChem の記録の数（scripts/seed_records.py が書く）。行は種の表の行。"""

    sid: np.ndarray
    pmid: np.ndarray


def read_seed_records() -> SeedRecords:
    folder = seed_records_path()
    return SeedRecords(
        np.load(folder / "seed_sid.npy", mmap_mode="r"),
        np.load(folder / "seed_pmid.npy", mmap_mode="r"),
    )


def popularity_of(records: SeedRecords, lo: int, hi: int) -> np.ndarray:
    """種の表の行 lo から hi の手前までの、ln(1 + SID) + ln(1 + PMID)。prior.py の pop と同じ形。"""
    return np.log1p(np.asarray(records.sid[lo:hi], dtype=np.float64)) + np.log1p(
        np.asarray(records.pmid[lo:hi], dtype=np.float64)
    )


@dataclass(frozen=True)
class Window:
    """種の表の行 lo から続く窓。owner と bits は（窓の中の行、2048 ビットの番号）の並び。"""

    lo: int
    offsets: np.ndarray
    owner: np.ndarray
    bits: np.ndarray

    @property
    def size(self) -> int:
        return len(self.offsets) - 1


def read_window(table: SeedTable, lo: int, hi: int) -> Window:
    offsets = np.asarray(table.offsets[lo : hi + 1])
    bits = np.asarray(table.bits[offsets[0] : offsets[-1]]).astype(np.int64) % N_BITS
    return Window(
        lo, offsets - offsets[0], np.repeat(np.arange(hi - lo), np.diff(offsets)), bits
    )


def weighted_sum(window: Window, weights: np.ndarray) -> np.ndarray:
    """行ごとの、ON ビットの重みの和。

    NOTE: 折りたたみで重なったビットは 2 回数える。1 構造あたり 0.3 本ほどで、窓の中の順にはほとんど効かない。重なりを除くと並べ替えが要り、1 分子 0.5 秒ほど増える
    """
    return np.bincount(
        window.owner, weights=weights[window.bits], minlength=window.size
    )


def fused_sum(window: Window, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """行ごとの、2 つの重みの和を、窓の中でそれぞれ z にして足した点。

    NOTE: ON ビットのない行（読めなかった構造）は選ばれないので、平均と標準偏差に入れない。入れると、読めない行の多い窓で 2 つの点の比が変わる
    """
    usable = np.diff(window.offsets) > 0
    total = np.zeros(window.size)
    for weights in (first, second):
        values = weighted_sum(window, weights)
        if usable.any():
            values = (values - values[usable].mean()) / max(values[usable].std(), 1e-9)
        total += values
    return total


def similarity_to(window: Window, on: np.ndarray) -> np.ndarray:
    """行ごとの、ON ビットが 1 の並び on（長さ N_BITS）との Tanimoto。"""
    overlap = weighted_sum(window, on)
    counts = np.diff(window.offsets)
    return overlap / np.maximum(counts + on.sum() - overlap, 1)


def row_key(window: Window, row: int) -> bytes:
    """窓の中の行の 2048 ビットの指紋のバイト列。morgan_chunk の行と同じ形。"""
    words = np.zeros(N_BITS // 64, dtype=np.uint64)
    part = window.bits[window.offsets[row] : window.offsets[row + 1]]
    np.bitwise_or.at(words, part // 64, np.uint64(1) << (part % 64).astype(np.uint64))
    return words.tobytes()


def smiles_of(table: SeedTable, rows: np.ndarray) -> list[str]:
    return [
        bytes(
            table.smiles_bytes[
                table.smiles_offsets[row] : table.smiles_offsets[row + 1]
            ]
        ).decode()
        for row in rows.tolist()
    ]


def pick_rows(
    table: SeedTable,
    window: Window,
    scores: np.ndarray,
    k: int,
    known: set[str],
    allowed: np.ndarray | None = None,
    accept: Callable[[Chem.Mol], bool] | None = None,
) -> np.ndarray:
    """点の高い順に k 行を選ぶ。表の行の番号を返す。

    同じ構造の行は 1 つにまとめ、known のキー（候補の表の種）の構造は飛ばす。読めなかった構造は ON ビットがないので使わない。accept があれば、立体を除いた構造で通るものだけを数える。

    NOTE: 行は互変異性体を直していないので、指紋では同じ構造を見分けられない（同じ分子で Tanimoto 0.5〜0.7 ほどになる）。指紋は立体違いを安く飛ばすためだけに使い、キーで比べる
    """
    usable = np.diff(window.offsets) > 0
    if allowed is not None:
        usable = usable & allowed
    candidates = np.flatnonzero(usable)
    seen_bits: set[bytes] = set()
    seen = set(known)
    picked: list[int] = []
    for row in candidates[np.argsort(-scores[candidates], kind="stable")].tolist():
        bits = row_key(window, row)
        if bits in seen_bits:
            continue
        seen_bits.add(bits)
        absolute = row + window.lo
        mol = flat_mol(smiles_of(table, np.array([absolute]))[0])
        if mol is None:
            continue
        key = plain_key(mol)
        if not key or key in seen:
            continue
        seen.add(key)
        if accept is not None and not accept(mol):
            continue
        picked.append(absolute)
        if len(picked) == k:
            break
    return np.array(picked, dtype=np.int64)
