"""候補の構造の官能基の数と、問いのスペクトルで precursor から決まった重さが抜けたピークの割合と、その 2 つの組み合わせを列にする。"""

import multiprocessing as mp
import os

import numpy as np
import polars as pl
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

from .spectra import Peaks

# 官能基の SMARTS。値は重ならない当たりの数
GROUP_PATTERNS = {
    "al_oh": "[CX4][OX2H1]",
    "ar_oh": "c[OX2H1]",
    "cooh": "[CX3](=O)[OX2H1,OX1-]",
    "ester": "[#6][CX3](=O)[OX2H0][#6]",
    "ether": "[#6;!$(C=O)][OX2H0][#6;!$(C=O)]",
    "methoxy": "[CH3][OX2H0][#6]",
    "ketone": "[#6][CX3](=O)[#6]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "amine1": "[NX3H2;!$(NC=[O,S,N])][#6]",
    "amine2": "[NX3H1;!$(NC=[O,S,N])]([#6])[#6]",
    "amine3": "[NX3H0;!$(NC=[O,S,N]);!$([N+])]([#6])([#6])[#6]",
    "amide": "[NX3][CX3](=O)[#6]",
    "nitro": "[NX3+](=O)[O-]",
    "sulfate": "[SX4](=O)(=O)[OX2H1,OX1-]",
    "phosphate": "[PX4](=O)[OX2H1,OX1-]",
    "halogen": "[F,Cl,Br,I]",
    "acetyl": "[CH3][CX3](=O)[$([OX2H0][#6]),$([NX3])]",
    "hexose": "[OX2;R1]1[CX4;R1]([CH2][OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1",
    "deoxyhexose": "[OX2;R1]1[CX4;R1]([CH3])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1",
    "uronic": "[OX2;R1]1[CX4;R1](C(=O)[OX2,OX1-])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]1",
    "pentose": "[OX2;R1]1[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CX4;R1]([OX2])[CH2;R1]1",
}
# SMARTS の数のあとに足す列
GROUPS = (*GROUP_PATTERNS, "aromatic_rings", "rings", "acidic", "hydroxyl")
# precursor から抜ける重さ（Da）と、その重さで抜ける基
LOSSES = {
    "water": (18.010565, "hydroxyl"),
    "co2": (43.989829, "cooh"),
    "formic": (46.005479, "cooh"),
    "ammonia": (17.026549, "amine1"),
    "methanol": (32.026215, "methoxy"),
    "methyl": (15.023475, "methoxy"),
    "ketene": (42.010565, "acetyl"),
    "acetic": (60.021129, "acetyl"),
    "hexose": (162.052824, "hexose"),
    "deoxyhexose": (146.057909, "deoxyhexose"),
    "pentose": (132.042259, "pentose"),
    "glucuronic": (176.032088, "uronic"),
    "sulfate": (79.956815, "sulfate"),
    "phosphate": (97.976896, "phosphate"),
}
CHUNK = 2000


def count_chunk(smiles: list[str]) -> np.ndarray:
    """SMILES ごとの GROUPS の数。読めない SMILES は全部 NaN。"""
    rdBase.DisableLog("rdApp.*")
    patterns = [Chem.MolFromSmarts(text) for text in GROUP_PATTERNS.values()]
    out = np.full((len(smiles), len(GROUPS)), np.nan, dtype=np.float32)
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            continue
        found = [len(mol.GetSubstructMatches(pattern)) for pattern in patterns]
        named = dict(zip(GROUP_PATTERNS, found, strict=True))
        out[i] = [
            *found,
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumRings(mol),
            named["cooh"] + named["sulfate"] + named["phosphate"],
            named["al_oh"] + named["ar_oh"] + named["cooh"],
        ]
    return out


def group_counts(smiles: list[str], n_jobs: int | None = None) -> np.ndarray:
    """SMILES ごとの GROUPS の数。n_jobs は並べる数で、None なら使える CPU の数。"""
    chunks = [smiles[i : i + CHUNK] for i in range(0, len(smiles), CHUNK)]
    if not chunks:
        return np.zeros((0, len(GROUPS)), dtype=np.float32)
    workers = len(os.sched_getaffinity(0)) if n_jobs is None else n_jobs
    if workers <= 1:
        return np.concatenate([count_chunk(chunk) for chunk in chunks])
    with mp.get_context("spawn").Pool(workers) as pool:
        return np.concatenate(pool.map(count_chunk, chunks))


def loss_shares(
    peaks: Peaks, precursor: np.ndarray, rows: np.ndarray, tolerance: float
) -> np.ndarray:
    """スペクトル rows ごとの、LOSSES の重さが抜けた m/z（precursor − 重さ）から tolerance 以内のピークの、強度の平方根の割合。"""
    starts = peaks.offsets[rows]
    sizes = peaks.offsets[rows + 1] - starts
    owner = np.repeat(np.arange(len(rows)), sizes)
    positions = np.arange(sizes.sum()) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    positions += np.repeat(starts, sizes)
    mz = peaks.mz[positions]
    weight = np.sqrt(peaks.intensity[positions].astype(np.float64))
    total = np.bincount(owner, weights=weight, minlength=len(rows))
    out = np.zeros((len(rows), len(LOSSES)))
    for j, (mass, _) in enumerate(LOSSES.values()):
        hit = np.abs(mz - (precursor[rows][owner] - mass)) <= tolerance
        out[:, j] = np.bincount(owner, weights=weight * hit, minlength=len(rows))
    return out / np.maximum(total, 1e-12)[:, None]


def group_table(
    items: pl.DataFrame,
    smiles: np.ndarray,
    meta: pl.DataFrame,
    peaks: Peaks,
    tolerance: float,
    n_jobs: int | None = None,
) -> pl.DataFrame:
    """問いごと、候補ごとの列の表。items は question、rows（スペクトルの行）、candidates（smiles の行）を持つ。

    grp_* は候補の官能基の数、q_loss_* は問いのスペクトルにわたる抜けた重さの割合の最大、match_* は抜けた重さの割合 ×（候補がその基を持つか）。match_acid_negative は負イオンのスペクトルの割合 ×（候補が酸性の基を持つか）。
    """
    sizes = items["candidates"].list.len().to_numpy().astype(np.int64)
    candidates = np.concatenate(items["candidates"].to_list()).astype(np.int64)
    unique, inverse = np.unique(candidates, return_inverse=True)
    counts = group_counts(smiles[unique].tolist(), n_jobs)[inverse]
    spectra = items["rows"].list.len().to_numpy().astype(np.int64)
    rows = np.concatenate(items["rows"].to_list()).astype(np.int64)
    owner = np.repeat(np.arange(items.height), spectra)
    shares = np.zeros((items.height, len(LOSSES)))
    np.maximum.at(
        shares,
        owner,
        loss_shares(peaks, meta["precursor_mz"].to_numpy(), rows, tolerance),
    )
    negative = np.bincount(
        owner,
        weights=meta["mode"].eq("negative").to_numpy()[rows].astype(np.float64),
        minlength=items.height,
    ) / np.maximum(spectra, 1)
    shares = np.repeat(shares, sizes, axis=0).astype(np.float32)
    has = {name: counts[:, i] > 0 for i, name in enumerate(GROUPS)}
    return pl.DataFrame(
        {
            "question": np.repeat(items["question"].to_numpy(), sizes),
            "pool_index": candidates,
            **{f"grp_{name}": counts[:, i] for i, name in enumerate(GROUPS)},
            **{f"q_loss_{name}": shares[:, j] for j, name in enumerate(LOSSES)},
            **{
                f"match_{name}": shares[:, j] * has[group]
                for j, (name, (_, group)) in enumerate(LOSSES.items())
            },
            "match_acid_negative": np.repeat(negative, sizes).astype(np.float32)
            * has["acidic"],
        }
    ).sort("question", "pool_index")
