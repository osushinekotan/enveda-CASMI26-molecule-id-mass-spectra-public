"""保存した順方向モデルの予測と、問いのスペクトルを比べる。比べ方の列は、学習し直さずに作り直せる。"""

import multiprocessing as mp
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl

from .config import Config
from .evaluate import score_questions, summarize
from .forward import target_peaks
from .pool import read_pool
from .spectra import Peaks, read_meta, read_peaks

METRICS = ("cos", "entropy", "explained", "precision", "spearman", "root4", "loglik")
# 問いのスペクトルをまとめて候補の 1 つの値にするときの方法
AGGREGATES = {
    "cos": ("mean", "max", "min"),
    "entropy": ("mean", "max"),
    "explained": ("mean", "max"),
    "precision": ("mean", "max"),
    "spearman": ("mean", "max"),
    "root4": ("mean", "max"),
    "loglik": ("mean", "max"),
}
# スペクトルごとの順位を合わせる比べ方
RANK_METRICS = ("cos", "entropy")
# 説明できたとみなす予測の確率の下限
MIN_PROBABILITY = 1e-3
# 対数尤度で、予測のないピークに置く確率
LOGLIK_FLOOR = 1e-4
# contrast で見る、問いのスペクトルをまたいだ強いピークの数（強度の割合の 96%、下から 1 割の問いでも 84% を覆う）
TOKENS = 64

_target: Peaks
_offsets: np.ndarray
_mz: np.ndarray
_probability: np.ndarray
_tolerance: float


def peak_matches(
    target_mz: np.ndarray,
    predicted_mz: np.ndarray,
    predicted_probability: np.ndarray,
    owner: np.ndarray,
    n_candidates: int,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """（候補、問いのピーク）ごとの、そのピークに当たった予測の確率の和と、予測の枠ごとのどこかのピークに当たったかの印。"""
    n_peaks = len(target_mz)
    right = np.searchsorted(target_mz, predicted_mz).clip(0, n_peaks - 1)
    left = (right - 1).clip(0)
    nearest = np.where(
        np.abs(target_mz[left] - predicted_mz)
        <= np.abs(target_mz[right] - predicted_mz),
        left,
        right,
    )
    matched = np.abs(target_mz[nearest] - predicted_mz) <= tolerance
    on_peak = np.zeros((n_candidates, n_peaks))
    np.add.at(
        on_peak,
        (owner[matched], nearest[matched]),
        predicted_probability[matched].astype(np.float64),
    )
    return on_peak, matched


def question_tokens(
    target: Peaks, rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """問いのスペクトル rows をまたいで、強度の割合をスペクトルの数で割った重みの大きい順に TOKENS 本までのピーク。

    rows の中のスペクトルの番号、そのスペクトルの中のピークの番号、重みを返す。同じ重みは rows とピークの順で先のものを取る。
    """
    shares = [target.spectrum(int(row))[1] for row in rows]
    spectrum = np.repeat(np.arange(len(rows)), [len(share) for share in shares])
    peak = np.concatenate([np.arange(len(share)) for share in shares] or [[]])
    weight = np.concatenate(shares or [[]]).astype(np.float64) / max(len(rows), 1)
    top = np.argsort(-weight, kind="stable")[:TOKENS]
    return spectrum[top], peak[top].astype(np.int64), weight[top]


def compare_spectrum(
    target_mz: np.ndarray,
    target_share: np.ndarray,
    predicted_mz: np.ndarray,
    predicted_probability: np.ndarray,
    owner: np.ndarray,
    n_candidates: int,
    tolerance: float,
) -> dict[str, np.ndarray]:
    """1 本の問いのスペクトルと、n_candidates 個の候補の予測を比べる。owner は予測の枠の候補の番号。"""
    if len(target_mz) == 0:
        return {name: np.full(n_candidates, np.nan) for name in METRICS}
    on_peak, matched = peak_matches(
        target_mz, predicted_mz, predicted_probability, owner, n_candidates, tolerance
    )
    n_peaks = len(target_mz)
    share = target_share.astype(np.float64)
    both = on_peak + share
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = (
            np.nan_to_num(both * np.log2(both))
            - np.nan_to_num(on_peak * np.log2(on_peak))
            - np.nan_to_num(share * np.log2(share))
        )
    out = {
        "cos": np.sqrt(on_peak * share).sum(1),
        "entropy": 0.5 * gain.sum(1),
        "explained": ((on_peak >= MIN_PROBABILITY) * share).sum(1),
        "precision": on_peak.sum(1),
        "loglik": (share * np.log(on_peak + LOGLIK_FLOOR)).sum(1),
    }
    # NOTE: 4 乗根の比べ方の予測の側の長さは、問いのピークに当たらない予測も含めて取る。当たった分だけで割ると、外れの多い候補が高く出る
    unmatched = np.bincount(
        owner[~matched],
        weights=np.sqrt(predicted_probability[~matched].astype(np.float64)),
        minlength=n_candidates,
    )
    length = np.sqrt((np.sqrt(on_peak).sum(1) + unmatched) * np.sqrt(share).sum())
    out["root4"] = np.where(
        length > 0,
        np.sqrt(np.sqrt(on_peak * share)).sum(1) / np.maximum(length, 1e-300),
        0.0,
    )
    if n_peaks >= 3:
        zeros = (on_peak == 0).sum(1, keepdims=True)
        ordinal = np.argsort(np.argsort(on_peak, axis=1), axis=1)
        ranks = np.where(on_peak == 0, (zeros - 1) / 2, ordinal)
        target_ranks = np.argsort(np.argsort(share))
        x = ranks - ranks.mean(1, keepdims=True)
        y = target_ranks - target_ranks.mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            out["spearman"] = np.nan_to_num(
                (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum())
            )
    else:
        out["spearman"] = np.full(n_candidates, np.nan)
    return out


def _share(
    target: Peaks,
    offsets: np.ndarray,
    mz: np.ndarray,
    probability: np.ndarray,
    tolerance: float,
) -> None:
    global _target, _offsets, _mz, _probability, _tolerance
    _target, _offsets, _mz, _probability, _tolerance = (
        target,
        offsets,
        mz,
        probability,
        tolerance,
    )


def _spectrum_values(
    question: int, rows: np.ndarray, n_candidates: int
) -> dict[str, np.ndarray]:
    """1 問の組の範囲（start から、スペクトルごとに n_candidates 個）を比べる。形は（スペクトル、候補）。"""
    start = _question_start[question]
    per_metric: dict[str, list[np.ndarray]] = {name: [] for name in METRICS}
    for i, row in enumerate(rows):
        first = start + i * n_candidates
        begin, end = _offsets[first], _offsets[first + n_candidates]
        owner = np.repeat(
            np.arange(n_candidates), np.diff(_offsets[first : first + n_candidates + 1])
        )
        target_mz, target_share = _target.spectrum(int(row))
        values = compare_spectrum(
            target_mz,
            target_share,
            _mz[begin:end],
            _probability[begin:end],
            owner,
            n_candidates,
            _tolerance,
        )
        for name in METRICS:
            per_metric[name].append(values[name])
    return {name: np.stack(per_metric[name]) for name in METRICS}


def spectrum_ranks(stacked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """スペクトルごとの候補の順位（同点は平均）の、候補の数で割った平均と、順位の逆数の平均。値のないスペクトルは数えない。"""
    known = stacked[~np.isnan(stacked).all(1)]
    if len(known) == 0:
        return np.full(stacked.shape[1], np.nan), np.full(stacked.shape[1], np.nan)
    ranks = []
    for values in known:
        _, inverse, counts = np.unique(-values, return_inverse=True, return_counts=True)
        ranks.append((np.cumsum(counts) - (counts - 1) / 2)[inverse])
    stacked_ranks = np.stack(ranks)
    return stacked_ranks.mean(0) / stacked.shape[1], (1 / stacked_ranks).mean(0)


def _rank_work(
    chunk: tuple[int, np.ndarray, int],
) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    question, rows, n_candidates = chunk[0], chunk[1], chunk[2]
    stacked = _spectrum_values(question, rows, n_candidates)
    out = {}
    for name in RANK_METRICS:
        out[f"ff_{name}_rankmean"], out[f"ff_{name}_rrmean"] = spectrum_ranks(
            stacked[name]
        )
    return question, np.arange(n_candidates), out


def metric_work(
    chunk: tuple[int, np.ndarray, int],
) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    """1 問を比べ、候補ごとにまとめる。"""
    question, rows, n_candidates = chunk[0], chunk[1], chunk[2]
    per_spectrum = _spectrum_values(question, rows, n_candidates)
    out = {}
    for name in METRICS:
        stacked = per_spectrum[name]
        with np.errstate(invalid="ignore"):
            for how in AGGREGATES[name]:
                if np.isnan(stacked).all():
                    out[f"ff_{name}_{how}"] = np.full(n_candidates, np.nan)
                elif how == "mean":
                    out[f"ff_{name}_{how}"] = np.nanmean(stacked, axis=0)
                elif how == "max":
                    out[f"ff_{name}_{how}"] = np.nanmax(stacked, axis=0)
                else:
                    out[f"ff_{name}_{how}"] = np.nanmin(stacked, axis=0)
    return question, np.arange(n_candidates), out


def token_grid(question: int, rows: np.ndarray, n_candidates: int) -> np.ndarray:
    """1 問の候補ごとの、question_tokens のピークに当たった予測の確率の和。形は（候補、TOKENS）で、ピークが足りない枠は 0。"""
    spectrum, peak, _ = question_tokens(_target, rows)
    grid = np.zeros((n_candidates, TOKENS), dtype=np.float32)
    start = _question_start[question]
    for i, row in enumerate(rows):
        picked = np.flatnonzero(spectrum == i)
        if len(picked) == 0:
            continue
        first = start + i * n_candidates
        begin, end = _offsets[first], _offsets[first + n_candidates]
        owner = np.repeat(
            np.arange(n_candidates), np.diff(_offsets[first : first + n_candidates + 1])
        )
        on_peak, _ = peak_matches(
            _target.spectrum(int(row))[0],
            _mz[begin:end],
            _probability[begin:end],
            owner,
            n_candidates,
            _tolerance,
        )
        grid[:, picked] = on_peak[:, peak[picked]]
    return grid


def grid_names() -> list[str]:
    return [f"ct_{k}" for k in range(TOKENS)]


def work_with_grid(
    chunk: tuple[int, np.ndarray, int],
) -> tuple[int, np.ndarray, dict[str, np.ndarray]]:
    """metric_work の比べ方の列に、contrast のためのピークごとの当たり（ct_*）を足す。"""
    question, local, out = metric_work(chunk)
    grid = token_grid(chunk[0], chunk[1], chunk[2])
    return (
        question,
        local,
        out | {name: grid[:, k] for k, name in enumerate(grid_names())},
    )


_question_start: dict[int, int] = {}


def column_names() -> list[str]:
    return [f"ff_{name}_{how}" for name in METRICS for how in AGGREGATES[name]]


def compare_questions(
    target: Peaks,
    offsets: np.ndarray,
    predicted_mz: np.ndarray,
    predicted_probability: np.ndarray,
    questions: pl.DataFrame,
    tolerance: float,
    n_jobs: int = 30,
    work: Callable[
        [tuple[int, np.ndarray, int]], tuple[int, np.ndarray, dict[str, np.ndarray]]
    ] = metric_work,
) -> pl.DataFrame:
    """候補のある問い questions の、候補ごとの比べ方の表。予測は question_pairs の順に並ぶ。"""
    _share(target, offsets, predicted_mz, predicted_probability, tolerance)
    position = 0
    jobs = []
    lows = {}
    for question, rows, lo, hi in questions.select(
        "question", "rows", "lo", "hi"
    ).iter_rows():
        _question_start[question] = position
        lows[question] = lo
        jobs.append((question, np.array(rows), hi - lo))
        position += len(rows) * (hi - lo)
    if n_jobs == 1:
        parts = [work(job) for job in jobs]
    else:
        # NOTE: numpy の配列を書き写さずに渡すため fork にする。子は numpy しか使わない
        with mp.get_context("fork").Pool(n_jobs) as pool:
            parts = pool.map(work, jobs, chunksize=64)
    frames = []
    for question, local, values in parts:
        frames.append(
            pl.DataFrame(
                {
                    "question": np.full(len(local), question, dtype=np.int64),
                    "pool_index": local + lows[question],
                    **values,
                }
            )
        )
    return pl.concat(frames).sort("question", "pool_index")


def build_forward_features(
    cfg: Config,
    table: pl.DataFrame,
    folder: Path,
    fold: int,
    work: Callable[
        [tuple[int, np.ndarray, int]], tuple[int, np.ndarray, dict[str, np.ndarray]]
    ] = metric_work,
) -> pl.DataFrame:
    """fold の問いの候補ごとの比べ方の表。"""
    out = folder / "forward" / f"fold{fold}"
    meta = read_meta()
    return compare_questions(
        target_peaks(
            read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
        ),
        np.load(out / "pair_offsets.npy"),
        np.load(out / "predicted_mz.npy", mmap_mode="r"),
        np.load(out / "predicted_probability.npy", mmap_mode="r"),
        table.filter((pl.col("fold") == fold) & (pl.col("hi") > pl.col("lo"))),
        cfg.tolerance,
        work=work,
    )


def build_rank_features(
    cfg: Config, table: pl.DataFrame, folder: Path, fold: int
) -> pl.DataFrame:
    """fold の問いの、スペクトルごとの候補の順位を合わせた列の表。"""
    return build_forward_features(cfg, table, folder, fold, work=_rank_work)


def report_forward(rows: pl.DataFrame, table: pl.DataFrame) -> None:
    """順方向の列を 1 つだけで並べたときの MRR。窓全体と、正解と同じ分子式の候補の中。"""
    formula = read_pool()["formula"].to_numpy()
    answers = table.select("question", pl.col("pool_index").alias("answer"))
    frame = rows.join(answers, on="question").with_columns(
        (pl.col("pool_index") == pl.col("answer")).fill_null(False).alias("label"),
        same=pl.Series(
            formula[rows["pool_index"].to_numpy()]
            == formula[
                rows.join(answers, on="question", maintain_order="left")["answer"]
                .fill_null(0)
                .to_numpy()
            ]
        ),
    )
    with pl.Config(tbl_rows=60, tbl_width_chars=120):
        for column in column_names():
            whole = summarize(score_questions(frame, column, table)).select(
                "box", "mode", pl.col("mrr").alias("window")
            )
            same = summarize(
                score_questions(frame.filter("same"), column, table)
            ).select("box", "mode", pl.col("mrr").alias("same_formula"))
            print(column)
            print(whole.join(same, on=["box", "mode"]).sort("box", "mode"))
