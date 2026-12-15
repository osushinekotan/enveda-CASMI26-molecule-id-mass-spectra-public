"""CV の問いの表を作る。

分子を実在の状態で箱に分け、同じ分子を隠し方（モード）を変えて解く。
- np: np-examples の分子。テストと同じ装置と処理で、最もテストに近い。
- lib: 2 つ以上の図鑑にある分子。
- one: 図鑑 1 つだけにあり、COCONUT か PubChemLite に載る分子。「公開スペクトルがない」に最も近い。
- tims: enveda-180 だけにあり、COCONUT に近い分子。テストと同じ装置で問いの数を取れる唯一の箱。
モードは class1（問いの図鑑とその写しを図鑑から隠す）と class2（分子の全スペクトルを図鑑から隠す）。
"""

import hashlib
import multiprocessing as mp

import numpy as np
import polars as pl
import torch

from .chem import ADDUCT_SHIFT, has_halogen, morgan_bits, neutral_mass
from .config import CACHE, Config, test_path
from .spectra import Peaks, read_meta, read_peaks

NP_LIB = "enveda-np-examples"
TIMS_LIB = "enveda-180"
# 問いの図鑑を選ぶときの装置の系統の優先順。テストの装置に近いものから
FAMILY_ORDER = {"timsTOF": 0, "bruker_tof": 1, "tof": 2, "orbitrap": 3, "unknown": 4}
NEAR_COCONUT = CACHE / "near_coconut.parquet"
COPY_MZ = 0.0005
COPY_INTENSITY = 0.01


def stable_hash(text: str) -> int:
    """実行ごとに変わらないハッシュ。箱を足しても、ほかの分子の fold と間引きが動かないようにする。"""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def fold_of(key: str, box: str, n_folds: int) -> int:
    # NOTE: np-examples は問いが 250 個しかないので、1 fold で回すときにも全部を見られるよう fold 0 に集める
    return 0 if box == "np" else stable_hash(key) % n_folds


def nearest_tanimoto(
    query: np.ndarray, bank: np.ndarray, chunk: int = 2048
) -> np.ndarray:
    """query の各行の、bank との Tanimoto の最大。"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank_tensor = torch.from_numpy(bank).float().to(device)
    bank_bits = bank_tensor.sum(1)
    out = []
    for start in range(0, len(query), chunk):
        part = torch.from_numpy(query[start : start + chunk]).float().to(device)
        common = part @ bank_tensor.T
        out.append(
            (common / (part.sum(1, keepdim=True) + bank_bits - common).clamp(min=1))
            .amax(1)
            .cpu()
            .numpy()
        )
    return np.concatenate(out)


def near_coconut_table(pool: pl.DataFrame, only: pl.DataFrame) -> pl.DataFrame:
    """enveda-180 だけにある分子の、COCONUT の構造との Tanimoto の最大。"""
    if NEAR_COCONUT.exists():
        return pl.read_parquet(NEAR_COCONUT)
    coconut = pool.filter("in_coconut")["smiles"].to_list()
    table = only.select("key").with_columns(
        nn_coconut=pl.Series(
            nearest_tanimoto(
                morgan_bits(only["smiles"].to_list()), morgan_bits(coconut)
            )
        )
    )
    table.write_parquet(NEAR_COCONUT)
    return table


def find_copies(
    peaks: Peaks, query_rows: np.ndarray, other_rows: np.ndarray
) -> np.ndarray:
    """other_rows のうち、query_rows のどれかと同じ測定（丸めだけが違う写し）とみなすものの印。

    NOTE: 別々の測定でも主なピークの並びは似るので、類似度ではなく m/z と強度がほぼ完全に一致する本数で見分ける
    """
    if len(other_rows) == 0:
        return np.zeros(0, dtype=bool)
    other_mz = np.full((len(other_rows), 20), -1.0, dtype=np.float32)
    other_intensity = np.zeros((len(other_rows), 20), dtype=np.float32)
    for i, row in enumerate(other_rows):
        mz, intensity = peaks.spectrum(row)
        top = np.argsort(-intensity)[:20]
        other_mz[i, : len(top)] = mz[top]
        other_intensity[i, : len(top)] = intensity[top]
    copies = np.zeros(len(other_rows), dtype=bool)
    for row in query_rows:
        mz, intensity = peaks.spectrum(row)
        top = np.argsort(-intensity)[:10]
        top = top[intensity[top] >= 0.05]
        if len(top) < 3:
            continue
        near_mz = np.abs(other_mz[:, None, :] - mz[top][None, :, None]) <= COPY_MZ
        near_intensity = (
            np.abs(other_intensity[:, None, :] - intensity[top][None, :, None])
            <= COPY_INTENSITY
        )
        copies |= (near_mz & near_intensity).any(2).mean(1) >= 0.8
    return copies


def eligible_sources(meta: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """問いにできるスペクトルを、分子・図鑑・装置の系統の組にまとめる。テストの条件に合わないものは問いにしない。"""
    return (
        meta.filter(
            pl.col("key").is_not_null()
            & pl.col("adduct").is_in(list(ADDUCT_SHIFT))
            & (pl.col("error_ppm").abs() <= cfg.max_error_ppm)
            & (pl.col("n_peaks") >= cfg.min_peaks)
            & (pl.col("family") != "low_res")
        )
        .group_by("key", "lib", "family")
        .agg(pl.col("row").alias("rows"), pl.len().alias("n"))
        .sort("key", "lib", "family")
    )


def pick_boxes(
    sources: pl.DataFrame, meta: pl.DataFrame, pool: pl.DataFrame, cfg: Config
) -> pl.DataFrame:
    """箱ごとに問いの分子と問いの図鑑を選ぶ。1 つの分子に問いの図鑑は 1 つで、テストに近い系統を優先し、同じ系統なら本数の多い図鑑にする。"""
    status = (
        meta.filter(pl.col("key").is_not_null())
        .group_by("key")
        .agg(pl.col("lib").unique().alias("libs"), pl.col("smiles").first())
        .with_columns(pl.col("libs").list.len().alias("n_libs"))
        .join(
            pool.select(
                "key", (pl.col("in_coconut") | pl.col("in_lite")).alias("in_db")
            ),
            on="key",
        )
    )
    ranked = sources.join(
        status.select("key", "n_libs", "in_db"), on="key"
    ).with_columns(
        pl.col("family")
        .replace_strict(FAMILY_ORDER, return_dtype=pl.Int32)
        .alias("order"),
    )
    best = ranked.sort("key", "order", "n", descending=[False, False, True]).unique(
        "key", keep="first", maintain_order=True
    )
    np_box = ranked.filter(pl.col("lib") == NP_LIB).with_columns(
        pl.lit("np").alias("box")
    )
    lib_box = best.filter(
        (pl.col("n_libs") > 1) & ~pl.col("key").is_in(np_box["key"].to_list())
    ).with_columns(pl.lit("lib").alias("box"))
    one_box = best.filter(
        (pl.col("n_libs") == 1) & pl.col("in_db") & (pl.col("lib") != TIMS_LIB)
    ).with_columns(pl.lit("one").alias("box"))
    tims_only = status.filter(
        (pl.col("n_libs") == 1) & pl.col("libs").list.contains(TIMS_LIB)
    )
    tims_only = tims_only.filter(
        ~pl.col("smiles").map_elements(has_halogen, return_dtype=pl.Boolean)
    )
    near = near_coconut_table(pool, tims_only.select("key", "smiles")).filter(
        pl.col("nn_coconut") >= cfg.near_coconut
    )
    tims_box = best.filter(
        pl.col("key").is_in(near["key"].to_list()) & (pl.col("lib") == TIMS_LIB)
    ).with_columns(pl.lit("tims").alias("box"))
    return (
        pl.concat([np_box, lib_box, one_box, tims_box]).drop("order", "n").sort("key")
    )


_peaks: Peaks


def _share(peaks: Peaks) -> None:
    global _peaks
    _peaks = peaks


def _hidden_rows(
    source: tuple[str, str, np.ndarray, np.ndarray],
) -> tuple[str, list[int] | None]:
    """class1 のときに図鑑から隠すスペクトル（問いの図鑑とその写し）。ほかの図鑑に何も残らなければ None。"""
    key, query_lib, all_rows, all_libs = source
    in_query_lib = all_libs == query_lib
    query_rows, other_rows = all_rows[in_query_lib], all_rows[~in_query_lib]
    remaining = other_rows[~find_copies(_peaks, query_rows, other_rows)]
    return key, np.setdiff1d(all_rows, remaining).tolist() if len(remaining) else None


def build_questions(
    cfg: Config,
    meta: pl.DataFrame,
    peaks: Peaks,
    pool: pl.DataFrame,
    test_counts: np.ndarray,
    n_jobs: int = 30,
) -> pl.DataFrame:
    picked = pick_boxes(eligible_sources(meta, cfg), meta, pool, cfg)
    in_db = dict(
        pool.select(
            "key", (pl.col("in_coconut") | pl.col("in_lite")).alias("in_db")
        ).iter_rows()
    )
    spectra_of_key = {
        key: (np.array(rows), np.array(libs))
        for key, rows, libs in meta.filter(pl.col("key").is_in(picked["key"].to_list()))
        .group_by("key")
        .agg("row", "lib")
        .iter_rows()
    }
    neutral = neutral_mass(meta).to_numpy()
    _share(peaks)
    both = picked.filter(pl.col("box").is_in(["np", "lib"]))
    jobs = [
        (key, lib, *spectra_of_key[key])
        for key, lib in both.select("key", "lib").iter_rows()
    ]
    # NOTE: numpy の配列を書き写さずに渡すため fork にする。子は numpy しか使わない
    with mp.get_context("fork").Pool(n_jobs) as pool_of_workers:
        class1_hidden = dict(
            pool_of_workers.imap_unordered(_hidden_rows, jobs, chunksize=200)
        )
    records = []
    for source in picked.iter_rows(named=True):
        key, box = source["key"], source["box"]
        rows = np.array(source["rows"])
        # NOTE: np-examples はテストと同じ処理のスペクトルなので全部使う。ほかはテストの 1 分子あたりの本数に合わせて間引く
        if box != "np":
            rng = np.random.default_rng(stable_hash(f"{key}/{cfg.seed}"))
            rows = rng.choice(
                rows, min(int(rng.choice(test_counts)), len(rows)), replace=False
            )
        base = {
            "key": key,
            "box": box,
            "lib": source["lib"],
            "family": source["family"],
            "fold": fold_of(key, box, cfg.n_folds),
            "inner": stable_hash(f"{key}/inner") % cfg.rank_folds,
            "rows": rows.tolist(),
            "mass": float(np.median(neutral[rows])),
        }
        hide = class1_hidden.get(key)
        if box in ("np", "lib") and hide is not None:
            records.append({**base, "mode": "class1", "hide_rows": hide})
        if box in ("np", "one", "tims") or in_db[key]:
            records.append(
                {**base, "mode": "class2", "hide_rows": spectra_of_key[key][0].tolist()}
            )
    return (
        pl.DataFrame(records)
        .sort("key", "mode")
        .with_row_index("question")
        .with_columns(pl.col("question").cast(pl.Int64))
    )


def window_bounds(
    mass: np.ndarray, pool_mass: np.ndarray, window_ppm: float
) -> tuple[np.ndarray, np.ndarray]:
    """質量の順に並んだ候補の表の、問いごとの候補の範囲（lo 以上 hi 未満）。"""
    tolerance = mass * window_ppm * 1e-6
    return (
        np.searchsorted(pool_mass, mass - tolerance, side="left"),
        np.searchsorted(pool_mass, mass + tolerance, side="right"),
    )


def with_windows(table: pl.DataFrame, pool: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """問いごとの候補の範囲と、正解の行を足す。"""
    lo, hi = window_bounds(
        table["mass"].to_numpy(), pool["mass"].to_numpy(), cfg.window_ppm
    )
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    return table.with_columns(
        lo=pl.Series(lo).cast(pl.Int64), hi=pl.Series(hi).cast(pl.Int64)
    ).join(index, on="key", how="left", maintain_order="left")


def read_test_counts() -> np.ndarray:
    return (
        pl.read_parquet(test_path(), columns=["molecule_id"])
        .group_by("molecule_id")
        .len()["len"]
        .to_numpy()
    )


def make_questions(cfg: Config, pool: pl.DataFrame) -> pl.DataFrame:
    return with_windows(
        build_questions(cfg, read_meta(), read_peaks(), pool, read_test_counts()),
        pool,
        cfg,
    )


def summary(table: pl.DataFrame) -> str:
    """箱とモードと系統ごとの問いの数と、fold 0 の問いの数。"""
    counts = (
        table.group_by("box", "mode", "family")
        .agg(
            pl.len().alias("n"),
            (pl.col("fold") == 0).sum().alias("fold0"),
            pl.col("rows").list.len().mean().round(2).alias("spectra"),
            (
                (pl.col("pool_index") >= pl.col("lo"))
                & (pl.col("pool_index") < pl.col("hi"))
            )
            .mean()
            .round(3)
            .alias("reach"),
            (pl.col("hi") - pl.col("lo")).median().alias("window"),
        )
        .sort("box", "mode", "family")
    )
    with pl.Config(tbl_rows=60, tbl_width_chars=120):
        return f"{counts}\n全部 {table.height} 問、fold 0 は {table.filter(pl.col('fold') == 0).height} 問、分子 {table['key'].n_unique()}"
