"""問いの正解に一番近い図鑑の構造。

CV の正解は train の構造なので図鑑に仲間が多いが、テストの class2 の正解は train にない。学習の重みをテストに近い分布にそろえるのに使う。
"""

import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl

from .analog import MASS_SPAN, representatives, tanimoto
from .config import Config
from .features import load_library, read_questions
from .fingerprints import MORGAN
from .pool import read_pool
from .spectra import read_meta

# 区間の境目。境目と同じ値は下の区間に入れる
EDGES = (0.3, 0.5, 0.7, 0.9)

_bits: np.ndarray
_mass: np.ndarray
_reference: np.ndarray
_reference_mass: np.ndarray


def _work(index: int) -> float:
    lo, hi = np.searchsorted(
        _reference_mass, [_mass[index] - MASS_SPAN, _mass[index] + MASS_SPAN]
    )
    others = _reference[lo:hi]
    others = others[others != index]
    return float(tanimoto(_bits[[index]], _bits[others]).max()) if len(others) else 0.0


def nearest_relatives(
    answers: np.ndarray,
    reference: np.ndarray,
    bits: np.ndarray,
    mass: np.ndarray,
    n_jobs: int = 30,
) -> np.ndarray:
    """構造の行 answers ごとの、reference の中の自分以外の構造との Tanimoto の最大。相手は類似構造と同じ質量の幅に絞る。"""
    global _bits, _mass, _reference, _reference_mass
    order = reference[np.argsort(mass[reference], kind="stable")]
    _bits, _mass, _reference, _reference_mass = bits, mass, order, mass[order]
    if n_jobs == 1:
        return np.array([_work(item) for item in answers.tolist()])
    # NOTE: numpy の配列を書き写さずに渡すため fork にする。子は numpy しか使わない
    with mp.get_context("fork").Pool(n_jobs) as pool:
        return np.array(pool.map(_work, answers.tolist(), chunksize=20))


def relative_boost(
    table: pl.DataFrame, relatives: pl.DataFrame, shares: tuple[float, ...]
) -> dict[int, float]:
    """class2 の問いの学習の重みの倍率。平均は 1。Tanimoto の区間ごとの重みの合計を shares の比にそろえる。"""
    class2 = table.filter(pl.col("mode") == "class2").join(relatives, on="question")
    bins = np.searchsorted(EDGES, class2["relative"].to_numpy(), side="left")
    counts = np.bincount(bins, minlength=len(shares))
    boost = (np.array(shares) / np.maximum(counts, 1))[bins]
    return dict(
        zip(class2["question"].to_list(), (boost / boost.mean()).tolist(), strict=True)
    )


def build_relatives(run: str, cfg: Config, folder: Path) -> None:
    """問いごとの、正解に一番近い図鑑の構造の Tanimoto の表を書く。"""
    table = read_questions(run, cfg)
    pool = read_pool()
    library = load_library(cfg, pool)
    answers = (
        table.with_columns(
            pl.when(pl.col("mode").str.starts_with("class3"))
            .then(pl.col("window_answer"))
            .otherwise(pl.col("pool_index"))
            .alias("answer")
        )
        .filter(pl.col("answer") >= 0)
        .select("question", "answer")
    )
    unique = answers["answer"].unique().to_numpy()
    reference = np.unique(
        library.pool_index[representatives(read_meta(), library.pool_index)]
    )
    found = nearest_relatives(
        unique, reference, np.load(MORGAN), pool["mass"].to_numpy()
    )
    rows = (
        answers.join(pl.DataFrame({"answer": unique, "relative": found}), on="answer")
        .select("question", "relative")
        .sort("question")
    )
    rows.write_parquet(folder / "relatives.parquet")
    print(f"questions {rows.height} structures {len(unique)}", flush=True)
