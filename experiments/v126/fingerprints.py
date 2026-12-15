"""候補の構造の分子指紋。

種類ごとに見ているものが違う。
- morgan: 原子の周りの部分構造（半径 2）。
- fcfp: morgan の原子の区別を、水素結合や酸塩基などの働きにしたもの。
- maccs: 決まった 166 個の部分構造の有無。
- rdkit: 7 結合までの経路。
- pair: 原子の組とその距離。
- frigid: FRIGID の decoder が受ける指紋（morgan と同じ半径 2 で 4,096 ビット）。train の構造は普通の形（スペクトルの数がいちばん多い書き方）で作る。
"""

import multiprocessing as mp
import os

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from .config import CACHE, train_path
from .pool import read_pool, read_train_keys

MORGAN = CACHE / "morgan.npy"
FINGERPRINTS = CACHE / "fingerprints"
N_BITS = 2048
_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
_GENERATORS = {
    "morgan": _GENERATOR,
    "fcfp": rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=N_BITS,
        atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
    ),
    "rdkit": rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=N_BITS),
    "pair": rdFingerprintGenerator.GetAtomPairGenerator(fpSize=N_BITS),
}
FRIGID_BITS = 4096
_FRIGID = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FRIGID_BITS)
# 詰めたあとのビットの数。maccs の 167 ビットは 8 の倍数に切り上がる
SIZES = {**dict.fromkeys(_GENERATORS, N_BITS), "maccs": 168, "frigid": FRIGID_BITS}


def morgan_chunk(smiles: list[str]) -> np.ndarray:
    """SMILES ごとの指紋。ビットを 64 個ずつ詰めた（構造、語）の配列。"""
    rdBase.DisableLog("rdApp.*")
    bits = np.stack(
        [_GENERATOR.GetFingerprintAsNumPy(Chem.MolFromSmiles(text)) for text in smiles]
    )
    packed = np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")
    return packed.view(np.uint64).reshape(len(smiles), N_BITS // 64)


def morgan_bits(smiles: list[str]) -> np.ndarray:
    """全部の SMILES の指紋。

    NOTE: 推論ではこの時点で GPU を使っているので、fork にしない
    """
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    with mp.get_context("spawn").Pool(len(os.sched_getaffinity(0))) as pool:
        return np.concatenate(pool.map(morgan_chunk, chunks))


def build_morgan() -> None:
    """候補の表の全部の構造の指紋を書く。"""
    np.save(MORGAN, morgan_bits(read_pool()["smiles"].to_list()))


def maccs_bits(mol: Chem.Mol) -> np.ndarray:
    bits = np.zeros(167, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(rdMolDescriptors.GetMACCSKeysFingerprint(mol), bits)
    return bits


def fingerprint_chunk(smiles: list[str]) -> dict[str, np.ndarray]:
    """SMILES ごとの全部の種類の指紋。種類ごとに、ビットを詰めた（行、バイト）の配列。"""
    rdBase.DisableLog("rdApp.*")
    mols = [Chem.MolFromSmiles(text) for text in smiles]
    bits = {
        name: np.stack([generator.GetFingerprintAsNumPy(mol) for mol in mols])
        for name, generator in _GENERATORS.items()
    }
    bits["maccs"] = np.stack([maccs_bits(mol) for mol in mols])
    return {
        name: np.packbits(value.astype(np.uint8), axis=1, bitorder="little")
        for name, value in bits.items()
    }


def build_fingerprints() -> None:
    """候補の表の全部の構造の、全部の種類の指紋を書く。"""
    smiles = read_pool()["smiles"].to_list()
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    with mp.get_context("spawn").Pool(len(os.sched_getaffinity(0))) as pool:
        parts = pool.map(fingerprint_chunk, chunks)
    FINGERPRINTS.mkdir(parents=True, exist_ok=True)
    for name in parts[0]:
        np.save(
            FINGERPRINTS / f"{name}.npy", np.concatenate([part[name] for part in parts])
        )


def natural_smiles() -> pl.DataFrame:
    """train の構造ごとの普通の形（key、smiles）。

    NOTE: train には同じ構造が書き方を変えて入っていて、spectraverse は二重結合をずらした形で載せている。pool は文字の順で先の書き方を選ぶので、ずれた形のこともある。FRIGID の decoder は普通の形で学んでいて、ずれた形の指紋からは戻りにくい（docs/plan_frigid.md の段 2）ので、スペクトルの数がいちばん多い書き方を普通の形とみなす
    """
    counts = (
        pl.scan_parquet(train_path())
        .group_by(smiles="normalized_smiles")
        .agg(spectra=pl.len())
        .collect()
    )
    return (
        read_train_keys()
        .join(counts, on="smiles")
        .sort(["key", "spectra", "smiles"], descending=[False, True, False])
        .unique("key", keep="first", maintain_order=True)
        .select("key", "smiles")
    )


def frigid_chunk(smiles: list[str]) -> np.ndarray:
    """SMILES ごとの frigid の指紋。ビットを詰めた（行、バイト）の配列。"""
    rdBase.DisableLog("rdApp.*")
    bits = np.stack(
        [_FRIGID.GetFingerprintAsNumPy(Chem.MolFromSmiles(text)) for text in smiles]
    )
    return np.packbits(bits.astype(np.uint8), axis=1, bitorder="little")


def build_frigid_fingerprints() -> None:
    """候補の表の全部の構造の frigid の指紋を書く。train の構造は普通の形で作る。"""
    pool = read_pool().select("key", "smiles")
    smiles = (
        pool.join(
            natural_smiles().rename({"smiles": "natural"}),
            on="key",
            how="left",
            maintain_order="left",
        )
        .select(pl.coalesce("natural", "smiles"))
        .to_series()
        .to_list()
    )
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    with mp.get_context("spawn").Pool(len(os.sched_getaffinity(0))) as pool_:
        parts = pool_.map(frigid_chunk, chunks)
    FINGERPRINTS.mkdir(parents=True, exist_ok=True)
    np.save(FINGERPRINTS / "frigid.npy", np.concatenate(parts))


def read_fingerprints(kinds: tuple[str, ...]) -> np.ndarray:
    """種類の順に横につないだ、ビットを詰めた（構造、バイト）の配列。"""
    return np.concatenate(
        [np.load(FINGERPRINTS / f"{name}.npy") for name in kinds], axis=1
    )
