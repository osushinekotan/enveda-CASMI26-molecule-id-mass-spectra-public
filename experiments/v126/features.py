"""特徴量の表を作る。作り手ごとに 1 つの表（問い、候補の行、生の値）を書く。"""

import multiprocessing as mp
from pathlib import Path

import numpy as np
import polars as pl

from .config import Config
from .evaluate import score_questions, summarize
from .extlib import read_extlib_library
from .library import COLUMNS, Library, Queries, make_library, question_features
from .pool import read_pool
from .runs import find
from .spectra import concat_peaks, read_meta, read_peaks, take_peaks

_library: Library
_queries: Queries
_tolerance: float


def _share(library: Library, queries: Queries, tolerance: float) -> None:
    global _library, _queries, _tolerance
    _library, _queries, _tolerance = library, queries, tolerance


def _library_work(
    chunk: list[tuple[int, list[int], list[int], int, int]],
) -> dict[str, np.ndarray]:
    columns: dict[str, list[np.ndarray]] = {name: [] for name in COLUMNS}
    questions, candidates = [], []
    for question, rows, hide_rows, lo, hi in chunk:
        features = question_features(
            _library,
            _queries.peaks,
            np.array(rows),
            _queries.negative,
            _queries.adduct,
            _queries.energy,
            lo,
            hi,
            np.array(hide_rows),
            _tolerance,
        )
        for name in COLUMNS:
            columns[name].append(features[name])
        questions.append(np.full(hi - lo, question))
        candidates.append(np.arange(lo, hi))
    return {
        "question": np.concatenate(questions),
        "pool_index": np.concatenate(candidates),
        **{name: np.concatenate(columns[name]) for name in COLUMNS},
    }


def library_table(
    table: pl.DataFrame,
    library: Library,
    queries: Queries,
    tolerance: float,
    n_jobs: int = 30,
) -> pl.DataFrame:
    """問いごと、候補ごとの図鑑との類似度の表。table の rows は queries のスペクトルの番号で、hide_rows は図鑑のスペクトルの番号。"""
    _share(library, queries, tolerance)
    items = list(
        table.filter(pl.col("hi") > pl.col("lo"))
        .select("question", "rows", "hide_rows", "lo", "hi")
        .iter_rows()
    )
    chunks = [items[i : i + 50] for i in range(0, len(items), 50)]
    if n_jobs == 1:
        parts = [_library_work(chunk) for chunk in chunks]
    else:
        # NOTE: numpy の配列を書き写さずに渡すため fork にする。子は numpy しか使わない
        with mp.get_context("fork").Pool(n_jobs) as pool:
            parts = pool.map(_library_work, chunks)
    return pl.concat(pl.DataFrame(part) for part in parts).sort(
        "question", "pool_index"
    )


def read_all_questions(run: str) -> pl.DataFrame:
    return pl.read_parquet(find(run, "questions.parquet"))


def base_questions(table: pl.DataFrame) -> pl.DataFrame:
    """class3 を足した問いの表から、元の問い（source のない行）だけを取る。class3 の行は ranker が class2 の行から写す。"""
    if "source" not in table.columns:
        return table
    return table.filter(pl.col("source").is_null())


def read_questions(run: str, cfg: Config) -> pl.DataFrame:
    return pl.read_parquet(find(run, "questions.parquet")).filter(
        pl.col("fold").is_in(list(cfg.folds))
    )


def window_items(table: pl.DataFrame) -> pl.DataFrame:
    """候補のある問いに、候補の表の行の並び candidates と、類似構造から外す正解の行 answer（なければ -1）を付ける。"""
    return table.filter(pl.col("hi") > pl.col("lo")).with_columns(
        pl.int_ranges("lo", "hi").alias("candidates"),
        pl.lit(-1, dtype=pl.Int64).alias("answer"),
    )


def load_library(cfg: Config, pool: pl.DataFrame, train_ext: bool = False) -> Library:
    """train の全部のスペクトルの図鑑。cfg.extlib_library なら、候補の表にある構造の外部図鑑のスペクトルを後ろに足す。train の構造の分は train_ext のときだけ足す。

    NOTE: 足すスペクトルは train の行の後ろに置くので、問いの hide_rows（train の行の番号）はそのまま使える
    """
    meta = read_meta()
    peaks = read_peaks()
    if cfg.extlib_library:
        ext_meta, ext_peaks = read_extlib_library()
        keep = np.flatnonzero(
            ext_meta.select(
                (train_ext | ~pl.col("in_train"))
                & pl.col("key").is_in(pool["key"].implode())
            )
            .to_series()
            .to_numpy()
        )
        columns = ["key", "adduct", "mode", "precursor_mz", "ce"]
        meta = pl.concat([meta.select(columns), ext_meta[keep].select(columns)])
        peaks = concat_peaks(peaks, take_peaks(ext_peaks, keep))
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    pool_index = (
        meta.select("key")
        .join(index, on="key", how="left", maintain_order="left")["pool_index"]
        .fill_null(-1)
        .to_numpy()
    )
    return make_library(peaks, meta, pool_index, pool.height, cfg)


def with_answer_spectra(
    table: pl.DataFrame, out: pl.DataFrame, cfg: Config, pool: pl.DataFrame
) -> pl.DataFrame:
    """class2 の問いのうち、正解の構造に外部図鑑のスペクトルがある問いだけ、そのスペクトルを図鑑に残して列を作り直す。窓のほかの train の構造の外部図鑑のスペクトルは隠したまま。"""
    library = load_library(cfg, pool, train_ext=True)
    n_train = read_meta().height
    ext_rows = np.arange(n_train, len(library.pool_index))
    owner = library.pool_index[ext_rows]
    trained = pool["in_train"].to_numpy()
    ext_rows, owner = ext_rows[trained[owner]], owner[trained[owner]]
    asked = table.filter(
        (pl.col("mode") == "class2") & pl.col("pool_index").is_in(np.unique(owner))
    )
    hidden = [
        [*hide, *ext_rows[(owner >= lo) & (owner < hi) & (owner != answer)].tolist()]
        for hide, lo, hi, answer in asked.select(
            "hide_rows", "lo", "hi", "pool_index"
        ).iter_rows()
    ]
    asked = asked.with_columns(pl.Series("hide_rows", hidden, dtype=pl.List(pl.Int64)))
    queries = Queries(library.peaks, library.negative, library.adduct, library.energy)
    redone = library_table(asked, library, queries, cfg.tolerance)
    print(f"answer spectra kept: questions {asked.height}", flush=True)
    return pl.concat(
        [out.filter(~pl.col("question").is_in(asked["question"].implode())), redone]
    ).sort("question", "pool_index")


def build_library_features(run: str, cfg: Config, folder: Path) -> None:
    """図鑑との類似度の表を書く。class3 を足した run でも元の問いだけを解く（class3 の行は ranker が class2 の行から写す）。"""
    table = base_questions(read_questions(run, cfg))
    pool = read_pool()
    library = load_library(cfg, pool)
    print(f"questions {table.height} library spectra {len(library.order)}", flush=True)
    queries = Queries(library.peaks, library.negative, library.adduct, library.energy)
    out = library_table(table, library, queries, cfg.tolerance)
    if cfg.extlib_answer_spectra:
        out = with_answer_spectra(table, out, cfg, pool)
    (folder / "features").mkdir(parents=True, exist_ok=True)
    out.write_parquet(folder / "features" / "library.parquet")
    print(f"rows {out.height}", flush=True)


def evaluate_library_only(run: str, cfg: Config) -> None:
    """train の構造（図鑑に見えるスペクトルのある候補）だけを、類似度の 1 列で並べたときの MRR。"""
    table = read_questions(run, cfg)
    rows = pl.read_parquet(find(run, "features/library.parquet"))
    answers = table.select("question", pl.col("pool_index").alias("answer"))
    rows = (
        rows.join(answers, on="question")
        .with_columns(
            (pl.col("pool_index") == pl.col("answer")).fill_null(False).alias("label")
        )
        .filter(pl.col("lib_n") > 0)
    )
    with pl.Config(tbl_rows=60, tbl_width_chars=120):
        for score in ("lib_mean", "lib_max", "lib_adduct_max"):
            scored = score_questions(rows, score, table)
            print(score)
            print(summarize(scored))
            print(
                summarize(scored.filter(pl.col("mode") == "class1"), ("box", "family"))
            )
