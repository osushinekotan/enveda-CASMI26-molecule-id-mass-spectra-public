"""外部図鑑（takumuhata の casmi26-extlib）を、指紋予測の学習に足すための読み込みと分け方。

外部図鑑の強度は、元の強度の平方根を 2 乗の和が 1 になるようにそろえた形なので、2 乗して線形に戻す。
train にない構造を分子式の md5 で物差し 10%、調整用 10%、学習用 80% に分け、学習用だけを使う。
"""

import hashlib
import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl

from .chem import describe, neutral_mass
from .config import CACHE, Config
from .fingerprints import morgan_bits, morgan_chunk
from .pool import read_pool
from .spectra import Peaks, clean, family_expr
from .structures import write_structures

EXTLIB = Path("data/working/extlib_takumuhata")
# 物差し、調整用、前の (a) の標本。学習にも候補にも使わない
SETS = Path(__file__).with_name("extlib_sets.csv")
FOLDER = CACHE / "extlib"
# 候補に足す外部図鑑の構造。学習用の組（FOLDER の直下）とは別
CANDIDATES = FOLDER / "candidates"
# 図鑑に足すスペクトル。学習用の組だけでなく全部の組から取る
LIBRARY = FOLDER / "library"
NAMES = {"[M+H-H2O]+": "[M-H2O+H]+", "[M+HCOO]-": "[M+CH2O2-H]-"}


def split_of(formula: str) -> str:
    value = int(hashlib.md5(formula.encode()).hexdigest(), 16) % 10
    return "measure" if value == 0 else "tune" if value == 1 else "train"


def linear_peaks(mz: np.ndarray, intensity: np.ndarray) -> Peaks:
    """0 で埋めた（スペクトル、ピーク）の配列を、m/z の順で、最大 1 の線形の強度の Peaks にする。"""
    keep = (mz > 0) & (intensity > 0)
    order = np.argsort(np.where(keep, mz, np.inf), axis=1, kind="stable")
    mz = np.take_along_axis(mz, order, 1)
    linear = np.take_along_axis(intensity, order, 1).astype(np.float64) ** 2
    keep = np.take_along_axis(keep, order, 1)
    linear = linear / np.maximum(
        np.where(keep, linear, 0.0).max(1, keepdims=True), 1e-12
    )
    return Peaks(
        np.r_[0, np.cumsum(keep.sum(1))],
        mz[keep].astype(np.float32),
        linear[keep].astype(np.float32),
    )


def describe_extlib(n_jobs: int = 30) -> pl.DataFrame:
    """外部図鑑のスペクトルの表に、採点と同じ鍵、質量、分子式と、train の構造かどうかを付ける。鍵が作れない行は落とす。"""
    meta = pl.read_parquet(EXTLIB / "ext_meta.parquet").with_row_index("ref")
    smiles = meta["normalized_smiles"].unique().to_list()
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    with mp.get_context("spawn").Pool(n_jobs) as workers:
        rows = [
            row for part in workers.imap_unordered(describe, chunks) for row in part
        ]
    keys = pl.DataFrame(
        rows, schema=["normalized_smiles", "key", "mass", "formula_key"], orient="row"
    ).drop_nulls("key")
    in_train = (
        read_pool().filter("in_train").select("key", pl.lit(True).alias("in_train"))
    )
    return (
        meta.join(keys, on="normalized_smiles")
        .join(in_train, on="key", how="left")
        .with_columns(pl.col("in_train").fill_null(False))
    )


def build_extlib_candidates(n_jobs: int = 30) -> None:
    """候補に足す外部図鑑の構造（train にも候補の表にもない構造）を質量の順に並べ、断片の配列と Morgan の指紋と一緒に書く。

    物差しと調整用の構造も入れる。候補として足す形の得は、物差しの構造が候補にある問いでしか読めない。
    """
    pool_keys = read_pool()["key"].implode()
    candidates = (
        describe_extlib(n_jobs)
        .filter(~pl.col("key").is_in(pool_keys))
        .sort("ref")
        .group_by("key", maintain_order=True)
        .agg(
            pl.col("normalized_smiles").first().alias("smiles"),
            pl.col("mass").first(),
            pl.col("formula_key").first().alias("formula"),
        )
        .sort("mass", "key")
    )
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    candidates.write_parquet(CANDIDATES / "candidates.parquet")
    smiles = candidates["smiles"].to_list()
    with mp.get_context("spawn").Pool(n_jobs) as workers:
        write_structures(smiles, workers, CANDIDATES / "structures")
    np.save(CANDIDATES / "morgan.npy", morgan_bits(smiles))
    print(f"extlib candidates: {candidates.height}", flush=True)


def read_extlib_candidates() -> pl.DataFrame:
    return pl.read_parquet(CANDIDATES / "candidates.parquet")


def cleaned_peaks(meta: pl.DataFrame, cfg: Config) -> Peaks:
    """meta の ref の行のスペクトルを、線形の強度に戻して train と同じ形で掃除する。"""
    refs = meta["ref"].to_numpy()
    peaks = linear_peaks(
        np.load(EXTLIB / "ext_mz.npy", mmap_mode="r", allow_pickle=False)[refs],
        np.load(EXTLIB / "ext_in.npy", mmap_mode="r", allow_pickle=False)[refs],
    )
    return clean(peaks, meta["precursor_mz"].to_numpy(), cfg.top_k, cfg.min_intensity)


def build_extlib(cfg: Config, n_jobs: int = 30) -> None:
    """学習用の組のスペクトルを train と同じ形で掃除し、構造の指紋と一緒に書く。"""
    meta = describe_extlib(n_jobs)
    held = pl.read_csv(SETS)["formula"].to_list()
    meta = meta.with_columns(
        pl.col("formula_key")
        .map_elements(split_of, return_dtype=pl.String)
        .alias("split"),
    )
    # NOTE: train の構造は、train の図鑑の写しの恐れがあるので、どの組にも入れない
    use = meta.filter(
        ~pl.col("in_train")
        & (pl.col("split") == "train")
        & ~pl.col("formula_key").is_in(held)
    ).sort("ref")
    peaks = cleaned_peaks(use, cfg)
    frame = use.select(
        "key",
        pl.col("adduct").replace(NAMES),
        pl.col("ionization_mode").alias("mode"),
        "precursor_mz",
        pl.lit(None, dtype=pl.Float64).alias("ce"),
        family_expr("instrument_type").alias("family"),
        "mass",
        "normalized_smiles",
    )
    structures = frame.select("key", "normalized_smiles").unique(
        "key", keep="first", maintain_order=True
    )
    frame = frame.with_columns(
        ((neutral_mass(frame) - pl.col("mass")) / pl.col("mass") * 1e6).alias(
            "error_ppm"
        ),
        pl.col("key")
        .replace_strict(
            dict(zip(structures["key"], range(structures.height), strict=True)),
            return_dtype=pl.Int64,
        )
        .alias("structure"),
        pl.Series("n_peaks", np.diff(peaks.offsets)),
    ).drop("normalized_smiles")
    texts = structures["normalized_smiles"].to_list()
    parts = [texts[i : i + 2000] for i in range(0, len(texts), 2000)]
    with mp.get_context("spawn").Pool(n_jobs) as workers:
        bits = np.concatenate(workers.map(morgan_chunk, parts)).view(np.uint8)
    FOLDER.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(FOLDER / "meta.parquet")
    np.save(FOLDER / "offsets.npy", peaks.offsets)
    np.save(FOLDER / "mz.npy", peaks.mz)
    np.save(FOLDER / "intensity.npy", peaks.intensity)
    np.save(FOLDER / "morgan.npy", bits)
    print(
        f"extlib: structures {structures.height}, spectra {frame.height}, peaks {len(peaks.mz)}",
        flush=True,
    )


def read_extlib() -> tuple[pl.DataFrame, Peaks, np.ndarray]:
    """学習用の組のスペクトルの表、掃除したピーク、構造の指紋（ビットを詰めた（構造、バイト））。"""
    return (
        pl.read_parquet(FOLDER / "meta.parquet"),
        Peaks(
            np.load(FOLDER / "offsets.npy"),
            np.load(FOLDER / "mz.npy"),
            np.load(FOLDER / "intensity.npy"),
        ),
        np.load(FOLDER / "morgan.npy"),
    )


def build_extlib_library(cfg: Config, n_jobs: int = 30) -> None:
    """図鑑に足す外部図鑑のスペクトルを、全部の組から train と同じ形で掃除して書く。in_train は train の構造か。

    NOTE: train の構造のスペクトルも書くのは、class2 の問いで正解の外部図鑑のスペクトルを残す読み（extlib_answer_spectra）に使うため。ふつうの図鑑には足さない
    """
    meta = describe_extlib(n_jobs).sort("ref")
    peaks = cleaned_peaks(meta, cfg)
    frame = meta.select(
        "key",
        pl.col("adduct").replace(NAMES),
        pl.col("ionization_mode").alias("mode"),
        "precursor_mz",
        pl.lit(None, dtype=pl.Float64).alias("ce"),
        family_expr("instrument_type").alias("family"),
        "in_train",
    ).with_columns(pl.Series("n_peaks", np.diff(peaks.offsets)))
    LIBRARY.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(LIBRARY / "meta.parquet")
    np.save(LIBRARY / "offsets.npy", peaks.offsets)
    np.save(LIBRARY / "mz.npy", peaks.mz)
    np.save(LIBRARY / "intensity.npy", peaks.intensity)
    print(
        f"extlib library: spectra {frame.height}, train structures {frame['in_train'].sum()}, structures {frame['key'].n_unique()}",
        flush=True,
    )


def read_extlib_library() -> tuple[pl.DataFrame, Peaks]:
    """図鑑に足す外部図鑑のスペクトルの表と、掃除したピーク。"""
    return pl.read_parquet(LIBRARY / "meta.parquet"), Peaks(
        np.load(LIBRARY / "offsets.npy"),
        np.load(LIBRARY / "mz.npy"),
        np.load(LIBRARY / "intensity.npy"),
    )
