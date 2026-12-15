"""図鑑との照合。問いのスペクトルと、候補の構造の図鑑スペクトルのエントロピー類似度。"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from .chem import ADDUCT_SHIFT
from .config import Config
from .spectra import Peaks, for_similarity

ADDUCT_CODE = {name: code for code, name in enumerate(ADDUCT_SHIFT)}
COLUMNS = (
    "lib_max",
    "lib_mean",
    "lib_adduct_max",
    "lib_n",
    "lib_ce_near_max",
    "lib_ce_nearest_mean",
    "lib_best_gap",
)
# エネルギーが近いとみなす差（eV）
NEAR_ENERGY = 10.0


@dataclass(frozen=True)
class Library:
    peaks: Peaks
    pool_index: np.ndarray
    negative: np.ndarray
    adduct: np.ndarray
    energy: np.ndarray
    order: np.ndarray
    start: np.ndarray


def adduct_codes(frame: pl.DataFrame) -> np.ndarray:
    return (
        frame["adduct"]
        .replace_strict(ADDUCT_CODE, default=-1, return_dtype=pl.Int32)
        .to_numpy()
    )


@dataclass(frozen=True)
class Queries:
    """問いのスペクトル。照合に使う形のピークと、スペクトルごとのイオンの向き、付加イオン、エネルギー。"""

    peaks: Peaks
    negative: np.ndarray
    adduct: np.ndarray
    energy: np.ndarray


def make_queries(peaks: Peaks, meta: pl.DataFrame, cfg: Config) -> Queries:
    return Queries(
        for_similarity(peaks, meta["precursor_mz"].to_numpy(), cfg.precursor_margin),
        meta["mode"].eq("negative").to_numpy(),
        adduct_codes(meta),
        meta["ce"].fill_null(float("nan")).to_numpy(),
    )


def make_library(
    peaks: Peaks, meta: pl.DataFrame, pool_index: np.ndarray, n_pool: int, cfg: Config
) -> Library:
    """図鑑を作る。pool_index はスペクトルごとの候補の行で、候補の表にない構造は -1。"""
    usable = np.flatnonzero(pool_index >= 0)
    order = usable[np.argsort(pool_index[usable], kind="stable")]
    spectra = make_queries(peaks, meta, cfg)
    return Library(
        spectra.peaks,
        pool_index,
        spectra.negative,
        spectra.adduct,
        spectra.energy,
        order,
        np.searchsorted(pool_index[order], np.arange(n_pool + 1)),
    )


def entropy_similarity(
    query_mz: np.ndarray,
    query_intensity: np.ndarray,
    peaks: Peaks,
    rows: np.ndarray,
    tolerance: float,
) -> np.ndarray:
    """1 本の問いのスペクトルと、peaks の rows のスペクトルそれぞれの類似度。

    一致したピークだけで計算できる形（Flash Entropy Search と同じ式）を使う。図鑑のピークは、問いのピークのうち一番近いものに対応させる。
    """
    similarity = np.zeros(len(rows))
    lengths = peaks.offsets[rows + 1] - peaks.offsets[rows]
    total = lengths.sum()
    if total == 0 or len(query_mz) == 0:
        return similarity
    spectrum = np.repeat(np.arange(len(rows)), lengths)
    index = (
        np.arange(total)
        - np.repeat(np.cumsum(lengths) - lengths, lengths)
        + np.repeat(peaks.offsets[rows], lengths)
    )
    mz = peaks.mz[index]
    right = np.searchsorted(query_mz, mz).clip(0, len(query_mz) - 1)
    left = (right - 1).clip(0)
    nearest = np.where(
        np.abs(query_mz[left] - mz) <= np.abs(query_mz[right] - mz), left, right
    )
    matched = np.abs(query_mz[nearest] - mz) <= tolerance
    a = query_intensity[nearest[matched]].astype(np.float64)
    b = peaks.intensity[index[matched]].astype(np.float64)
    gain = (a + b) * np.log2(a + b) - a * np.log2(a) - b * np.log2(b)
    return np.minimum(
        0.5 * np.bincount(spectrum[matched], weights=gain, minlength=len(rows)), 1.0
    )


def question_features(
    library: Library,
    query: Peaks,
    query_rows: np.ndarray,
    query_negative: np.ndarray,
    query_adduct: np.ndarray,
    query_energy: np.ndarray,
    lo: int,
    hi: int,
    hide_rows: np.ndarray,
    tolerance: float,
) -> dict[str, np.ndarray]:
    """1 問の候補（候補の表の lo 以上 hi 未満）ごとの特徴量。図鑑に比べられるスペクトルのない候補は NaN。"""
    n = hi - lo
    rows = library.order[library.start[lo] : library.start[hi]]
    rows = rows[~np.isin(rows, hide_rows)]
    candidate = library.pool_index[rows] - lo
    best = np.full((len(query_rows), n), np.nan)
    best_adduct = np.full((len(query_rows), n), np.nan)
    near = np.full((len(query_rows), n), np.nan)
    nearest = np.full((len(query_rows), n), np.nan)
    top_similarity = np.full(n, -1.0)
    top_gap = np.full(n, np.nan)
    for i, row in enumerate(query_rows):
        same_mode = library.negative[rows] == query_negative[row]
        mz, intensity = query.spectrum(row)
        similarity = entropy_similarity(
            mz, intensity, library.peaks, rows[same_mode], tolerance
        )
        where = candidate[same_mode]
        scores = np.full(n, -1.0)
        np.maximum.at(scores, where, similarity)
        best[i] = np.where(scores >= 0, scores, np.nan)
        same_adduct = library.adduct[rows[same_mode]] == query_adduct[row]
        scores = np.full(n, -1.0)
        np.maximum.at(scores, where[same_adduct], similarity[same_adduct])
        best_adduct[i] = np.where(scores >= 0, scores, np.nan)
        gap = np.abs(library.energy[rows[same_mode]] - query_energy[row])
        known = ~np.isnan(gap)
        if known.any():
            w, g, v = where[known], gap[known], similarity[known]
            scores = np.full(n, -1.0)
            np.maximum.at(scores, w[g <= NEAR_ENERGY], v[g <= NEAR_ENERGY])
            near[i] = np.where(scores >= 0, scores, np.nan)
            # 候補ごとに、エネルギーが一番近い組の類似度（同じ差なら高いほう）と、類似度が一番高い組の差
            order = np.lexsort((-v, g, w))
            first = np.r_[True, w[order][1:] != w[order][:-1]]
            nearest[i, w[order][first]] = v[order][first]
            order = np.lexsort((g, -v, w))
            first = np.r_[True, w[order][1:] != w[order][:-1]]
            chosen = order[first]
            better = v[chosen] > top_similarity[w[chosen]]
            top_similarity[w[chosen][better]] = v[chosen][better]
            top_gap[w[chosen][better]] = g[chosen][better]

    def reduce(values: np.ndarray, how: str) -> np.ndarray:
        out = np.full(n, np.nan)
        has = ~np.isnan(values).all(0)
        out[has] = getattr(np, how)(values[:, has], axis=0)
        return out

    return {
        "lib_max": reduce(best, "nanmax"),
        "lib_mean": reduce(best, "nanmean"),
        "lib_adduct_max": reduce(best_adduct, "nanmax"),
        "lib_n": np.bincount(candidate, minlength=n).astype(np.float64),
        "lib_ce_near_max": reduce(near, "nanmax"),
        "lib_ce_nearest_mean": reduce(nearest, "nanmean"),
        "lib_best_gap": top_gap,
    }
