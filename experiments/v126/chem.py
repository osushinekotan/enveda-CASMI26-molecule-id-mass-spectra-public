"""採点と同じ構造のキー、付加イオンの質量、指紋。"""

import numpy as np
import polars as pl
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

# 付加イオンの m/z と中性分子の質量の差（電子の質量を含む）
ADDUCT_SHIFT = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033826,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}

_tautomers = rdMolStandardize.TautomerEnumerator()
_light_parameters = rdMolStandardize.CleanupParameters()
_light_parameters.maxTautomers = 50
_light_parameters.maxTransforms = 50
# NOTE: 種は 1 分子で千個以上直すので上限を下げる。無作為な 3,000 行で平均 3.0 → 1.2 ms で、結果は 99.8% が同じ。採点のキーには使わない
_light_tautomers = rdMolStandardize.TautomerEnumerator(_light_parameters)


def scoring_key(mol: Chem.Mol) -> str | None:
    """採点と同じ手順（立体を外す → 互変異性体の正規化 → InChIKey の先頭 14 文字）のキー。"""
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    # NOTE: PubChem の種から作った構造には、芳香環を解釈し直せず InChI を作れないものがわずかにある
    try:
        key = Chem.MolToInchiKey(_tautomers.Canonicalize(flat))
    except (ValueError, RuntimeError):
        return None
    return key[:14] or None


def flat_mol(text: str) -> Chem.Mol | None:
    mol = Chem.MolFromSmiles(text)
    if mol is not None:
        Chem.RemoveStereochemistry(mol)
    return mol


def plain_key(mol: Chem.Mol) -> str:
    """互変異性体の正規化を省いたキー。採点のキーは遅いので、絞る前の重複の見分けに使う。InChI を作れない構造は空。"""
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except (ValueError, RuntimeError):
        return ""


def canonical_tautomer(mol: Chem.Mol) -> Chem.Mol:
    """互変異性体を直した構造。直せない構造（芳香環を解釈し直せないもの）はそのまま返す。"""
    try:
        return _light_tautomers.Canonicalize(mol)
    except (ValueError, RuntimeError):
        return mol


def describe(smiles: list[str]) -> list[tuple[str, str | None, float, str]]:
    """SMILES ごとの（SMILES, キー, 質量, 分子式）。読めない SMILES はキーを None にする。"""
    rdBase.DisableLog("rdApp.*")
    rows: list[tuple[str, str | None, float, str]] = []
    for text in smiles:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            rows.append((text, None, 0.0, ""))
            continue
        rows.append(
            (
                text,
                scoring_key(mol),
                rdMolDescriptors.CalcExactMolWt(mol),
                rdMolDescriptors.CalcMolFormula(mol),
            )
        )
    return rows


def neutral_mass(frame: pl.DataFrame) -> pl.Series:
    """スペクトルごとの中性分子の質量。テストにない付加イオンは null。"""
    return frame["precursor_mz"] - frame["adduct"].replace_strict(
        ADDUCT_SHIFT, default=None, return_dtype=pl.Float64
    )


def morgan_bits(smiles: list[str], n_bits: int = 2048) -> np.ndarray:
    """Morgan 半径 2 の指紋を 0/1 の行列にする。読めない SMILES は全部 0。"""
    rdBase.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.uint8)
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), out[i])
    return out


def has_halogen(smiles: str) -> bool:
    return any(atom in smiles for atom in ("F", "Cl", "Br", "I"))
