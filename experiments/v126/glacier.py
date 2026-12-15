"""GLACIER（MIST の record の新しい重み）の予測スペクトルと、問いのスペクトルの似方の列（docs/plan_iceberg_glacier.md の G3）。

予測は envs/glacier/predict.py を別のプロセスで回して作り、（構造、付加イオン、装置、衝突エネルギー）ごとに持つ。
NOTE: GLACIER の入力を作る処理（RDKit と断片の engine）は CPU で回り、1 つのプロセスでは GPU が 1 割も使われないので、入力を分けて並べて回す
似方は 2 つ。entropy は ms-pred の検索の評価と同じ（本物は precursor + 1 以下を最大でそろえて平方根を取った上位 50 本、予測は bin の中の和、1 − Jensen-Shannon の距離 / ln 4）。cos は平方根の強度の cosine（本物は bin の中の最大）。bin は 0.01 Da。
問いのスペクトルが複数あるときは、ピークの数の重み（5 本以上 4、1〜4 本 1）で平均し、最大も取る。
"""

import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from .spectra import Peaks, rows_of

COLUMNS = ("gl_entropy_mean", "gl_entropy_max", "gl_cos_mean", "gl_cos_max")
INSTRUMENTS = {
    "timsTOF": "QTOF",
    "tof": "QTOF",
    "bruker_tof": "QTOF",
    "orbitrap": "Orbitrap",
}
ADDUCTS = ("[M+H]+", "[M+Na]+")
BIN = 0.01
TOP_PEAKS = 50
MIN_INTENSITY = 0.001
ROOT = Path(__file__).resolve().parents[2]
PREDICT = ROOT / "envs/glacier/predict.py"
LEDGER = ROOT / "data/working/leak_ledger_v1/ledger.parquet"
KEYS = ("smiles", "adduct", "instrument", "ce")


def spectrum_conditions(meta: pl.DataFrame) -> pl.DataFrame:
    """GLACIER に渡せるスペクトルの行と、その条件（付加イオン、装置、衝突エネルギーを小数 2 桁で丸めたもの）。"""
    return meta.filter(
        pl.col("adduct").is_in(ADDUCTS)
        & pl.col("ce").is_not_null()
        & pl.col("family").is_in(list(INSTRUMENTS))
    ).select(
        "row",
        "adduct",
        instrument=pl.col("family").replace_strict(INSTRUMENTS),
        ce=pl.col("ce").round(2),
    )


def question_pairs(items: pl.DataFrame, conditions: pl.DataFrame) -> pl.DataFrame:
    """（問い、候補、問いのスペクトルの行）の組。使えるスペクトルがない問いは入らない。"""
    spectra = (
        items.select("question", "rows")
        .explode("rows")
        .rename({"rows": "row"})
        .join(conditions, on="row")
    )
    return (
        items.select("question", "candidates")
        .explode("candidates")
        .rename({"candidates": "pool_index"})
        .join(spectra, on="question")
    )


def requests(pairs: pl.DataFrame, smiles: np.ndarray) -> pl.DataFrame:
    """予測が要る（構造、付加イオン、装置、衝突エネルギー）。"""
    index = pairs.select("pool_index", "adduct", "instrument", "ce").unique()
    return (
        index.with_columns(smiles=pl.Series(smiles[index["pool_index"].to_numpy()]))
        .select(KEYS)
        .unique()
        .sort(KEYS)
    )


def predict(
    asked: pl.DataFrame,
    checkpoint: Path,
    shards: int,
    device: str = "cuda",
    threads: int = 8,
    sources: tuple[Path, Path] | None = None,
) -> pl.DataFrame:
    """asked（KEYS）の予測（KEYS と mz、intensity）。入力を shards 個に分けて、別のプロセスで並べて回す。sources は ms-pred と MIST の src（既定は data/external の固定した commit）。"""
    if asked.height == 0:
        return asked.with_columns(
            mz=pl.lit([], dtype=pl.List(pl.Float32)),
            intensity=pl.lit([], dtype=pl.List(pl.Float32)),
        )
    asked = asked.with_row_index("id").with_columns(pl.col("id").cast(pl.Int64))
    with tempfile.TemporaryDirectory() as folder:
        jobs = []
        for shard in range(shards):
            part = asked.filter(pl.col("id") % shards == shard)
            if part.height == 0:
                continue
            inputs = Path(folder) / f"in_{shard}.parquet"
            part.select("id", *KEYS).write_parquet(inputs)
            command = [
                sys.executable,
                str(PREDICT),
                str(inputs),
                str(Path(folder) / f"out_{shard}.parquet"),
                "--checkpoint",
                str(checkpoint),
                "--device",
                device,
                "--threads",
                str(threads),
            ]
            if sources is not None:
                command += ["--ms-pred", str(sources[0]), "--mist", str(sources[1])]
            log = (Path(folder) / f"log_{shard}.txt").open("w")
            jobs.append(
                (
                    subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT),
                    log,
                    shard,
                )
            )
        outputs = []
        for job, log, shard in jobs:
            code = job.wait()
            log.close()
            text = (Path(folder) / f"log_{shard}.txt").read_text()
            print(
                f"glacier shard {shard}: {text.strip().splitlines()[-1] if text.strip() else ''}",
                flush=True,
            )
            if code != 0:
                raise RuntimeError(f"glacier shard {shard} failed:\n{text[-2000:]}")
            outputs.append(pl.read_parquet(Path(folder) / f"out_{shard}.parquet"))
    return asked.join(pl.concat(outputs), on="id").drop("id")


def _binned(
    owner: np.ndarray, mz: np.ndarray, value: np.ndarray, n: int, reduce: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """持ち主ごとに 0.01 Da の bin へまとめた疎な表現（offsets、bin、値）。owner は 0..n-1 の並び。"""
    bins = np.floor(mz / BIN).astype(np.int64)
    key = owner.astype(np.int64) * (1 << 32) + bins
    unique, inverse = np.unique(key, return_inverse=True)
    out = np.zeros(len(unique), dtype=np.float64)
    if reduce == "sum":
        np.add.at(out, inverse, value)
    else:
        np.maximum.at(out, inverse, value)
    counts = np.bincount((unique >> 32).astype(np.int64), minlength=n)
    return np.r_[0, np.cumsum(counts)], unique & ((1 << 32) - 1), out


def experimental_bins(
    peaks: Peaks, precursor: np.ndarray, metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """問いのスペクトル（peaks の行の順）の bin。precursor + 1 より重いピークを落とし、最大で 1 にそろえる。entropy は平方根を取り、強い順に TOP_PEAKS 本の MIN_INTENSITY より強いものを残す。"""
    n = len(peaks)
    sid = rows_of(peaks.offsets)
    keep = (peaks.mz <= precursor[sid] + 1) & (peaks.intensity > 0)
    sid, mz, value = (
        sid[keep],
        peaks.mz[keep].astype(np.float64),
        peaks.intensity[keep].astype(np.float64),
    )
    top = np.zeros(n)
    np.maximum.at(top, sid, value)
    value = value / top[sid]
    if metric == "entropy":
        value = np.sqrt(value)
        order = np.lexsort((-value, sid))
        sorted_sid = sid[order]
        index = np.arange(len(order))
        first = (
            np.r_[True, sorted_sid[1:] != sorted_sid[:-1]]
            if len(order)
            else np.zeros(0, bool)
        )
        rank = (
            index - np.maximum.accumulate(np.where(first, index, 0))
            if len(order)
            else index
        )
        kept = order[(rank < TOP_PEAKS) & (value[order] > MIN_INTENSITY)]
        sid, mz, value = sid[kept], mz[kept], value[kept]
    return _binned(sid, mz, value, n, "max")


def predicted_bins(
    predictions: pl.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lengths = predictions["mz"].list.len().to_numpy()
    owner = np.repeat(np.arange(predictions.height), lengths)
    mz = predictions["mz"].explode().drop_nulls().to_numpy().astype(np.float64)
    value = (
        predictions["intensity"].explode().drop_nulls().to_numpy().astype(np.float64)
    )
    return _binned(owner, mz, value, predictions.height, "sum")


def _entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def entropy_similarity(
    pb: np.ndarray, pv: np.ndarray, qb: np.ndarray, qv: np.ndarray
) -> float:
    """1 − Jensen-Shannon の距離 / ln 4（ms-pred の検索の評価と同じ）。bin は並んでいて重ならないこと。"""
    if pv.sum() <= 0 or qv.sum() <= 0:
        return 0.0
    p, q = pv / pv.sum(), qv / qv.sum()
    _, ip, iq = np.intersect1d(pb, qb, assume_unique=True, return_indices=True)
    pm, qm = p / 2, q / 2
    pm[ip] += qm[iq]
    qm[iq] = 0.0
    mix = np.concatenate([pm, qm])
    return 1.0 - (2 * _entropy(mix) - _entropy(p) - _entropy(q)) / np.log(4)


def cosine_similarity(
    pb: np.ndarray, pv: np.ndarray, qb: np.ndarray, qv: np.ndarray
) -> float:
    a, b = np.sqrt(pv), np.sqrt(qv)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm <= 0:
        return 0.0
    _, ip, iq = np.intersect1d(pb, qb, assume_unique=True, return_indices=True)
    return float(a[ip] @ b[iq]) / norm


_SHARED: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _work(args: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    spectra, made = args
    pred = _SHARED["pred"]
    ent = _SHARED["entropy"]
    cos = _SHARED["cos"]
    out_e = np.full(len(spectra), np.nan)
    out_c = np.full(len(spectra), np.nan)
    for k, (s, m) in enumerate(zip(spectra.tolist(), made.tolist(), strict=True)):
        pb, pv = (
            pred[1][pred[0][m] : pred[0][m + 1]],
            pred[2][pred[0][m] : pred[0][m + 1]],
        )
        if len(pb) == 0:
            continue
        eb, ev = ent[1][ent[0][s] : ent[0][s + 1]], ent[2][ent[0][s] : ent[0][s + 1]]
        cb, cv = cos[1][cos[0][s] : cos[0][s + 1]], cos[2][cos[0][s] : cos[0][s + 1]]
        if len(eb):
            out_e[k] = entropy_similarity(pb, pv, eb, ev)
        if len(cb):
            out_c[k] = cosine_similarity(pb, pv, cb, cv)
    return out_e, out_c


def glacier_table(
    items: pl.DataFrame,
    smiles: np.ndarray,
    meta: pl.DataFrame,
    peaks: Peaks,
    predictions: pl.DataFrame | pl.LazyFrame,
    n_jobs: int | None = None,
) -> pl.DataFrame:
    """items の候補の gl_* の列（question、pool_index）。smiles は pool_index の構造で、peaks と meta は問いのスペクトル（meta の row が peaks の行）。予測がない組は数えずに飛ばす。

    NOTE: 予測の表（CV で 281 万行）は、この組で使う行だけを読む。束の行の段は ranker の組ごとに呼ぶので、全部を読むと最大メモリが 31 GB に近づく
    """
    pairs = question_pairs(items, spectrum_conditions(meta))
    empty = pl.DataFrame(
        schema={
            "question": pl.Int64,
            "pool_index": pl.Int64,
            **dict.fromkeys(COLUMNS, pl.Float32),
        }
    )
    if pairs.height == 0:
        return empty
    used = np.unique(pairs["row"].to_numpy())
    local = np.searchsorted(used, pairs["row"].to_numpy())
    taken = take_rows(peaks, used)
    precursor = meta["precursor_mz"].to_numpy()[used]
    _SHARED["entropy"] = experimental_bins(taken, precursor, "entropy")
    _SHARED["cos"] = experimental_bins(taken, precursor, "cos")
    weight = np.where(np.diff(_SHARED["entropy"][0]) >= 5, 4.0, 1.0)
    pairs = pairs.with_columns(
        local=pl.Series(local),
        smiles=pl.Series(smiles[pairs["pool_index"].to_numpy()]),
    )
    predictions = (
        predictions.lazy()
        .join(pairs.select(KEYS).unique().lazy(), on=list(KEYS), how="semi")
        .collect()
        .with_row_index("made")
    )
    _SHARED["pred"] = predicted_bins(predictions)
    pairs = pairs.join(
        predictions.select("made", *KEYS), on=list(KEYS), how="inner"
    ).select("question", "pool_index", "local", "made")
    matched = pairs.height
    spectra, made = pairs["local"].to_numpy(), pairs["made"].to_numpy().astype(np.int64)
    chunks = [
        (spectra[i : i + 50_000], made[i : i + 50_000])
        for i in range(0, len(spectra), 50_000)
    ]
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    if workers > 1 and len(chunks) > 1:
        with get_context("fork").Pool(min(workers, len(chunks))) as pool:
            parts = pool.map(_work, chunks)
    else:
        parts = [_work(chunk) for chunk in chunks]
    entropy = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
    cosine = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0)
    print(f"glacier pairs {matched}, scored {np.isfinite(entropy).sum()}", flush=True)
    scored = pairs.with_columns(
        entropy=pl.Series(entropy).fill_nan(None),
        cos=pl.Series(cosine).fill_nan(None),
        weight=pl.Series(weight[spectra]),
    )
    return (
        scored.group_by("question", "pool_index")
        .agg(
            gl_entropy_mean=(
                (pl.col("entropy") * pl.col("weight")).sum()
                / pl.col("weight").filter(pl.col("entropy").is_not_null()).sum()
            ).cast(pl.Float32),
            gl_entropy_max=pl.col("entropy").max().cast(pl.Float32),
            gl_cos_mean=(
                (pl.col("cos") * pl.col("weight")).sum()
                / pl.col("weight").filter(pl.col("cos").is_not_null()).sum()
            ).cast(pl.Float32),
            gl_cos_max=pl.col("cos").max().cast(pl.Float32),
        )
        .with_columns(pl.col(c).fill_nan(None) for c in COLUMNS)
    )


def take_rows(peaks: Peaks, rows: np.ndarray) -> Peaks:
    starts, ends = peaks.offsets[rows], peaks.offsets[rows + 1]
    lengths = ends - starts
    index = (
        np.concatenate([np.arange(s, e) for s, e in zip(starts, ends, strict=True)])
        if len(rows)
        else np.zeros(0, np.int64)
    )
    return Peaks(np.r_[0, np.cumsum(lengths)], peaks.mz[index], peaks.intensity[index])


def masked_questions(table: pl.DataFrame, folds: Sequence[str]) -> pl.Series:
    """正解の採点の鍵の MassSpecGym の分割（漏れの表の msg_fold）が folds に入る問い。"""
    if not folds:
        return pl.Series("question", [], dtype=pl.Int64)
    ledger = (
        pl.read_parquet(LEDGER)
        .filter(pl.col("set") == "cv_fold0")
        .unique("key")
        .select("key", "msg_fold")
    )
    return (
        table.select("question", "key")
        .join(ledger, on="key")
        .filter(pl.col("msg_fold").is_in(list(folds)))["question"]
    )


def mask_columns(rows: pl.DataFrame, questions: pl.Series) -> pl.DataFrame:
    """questions の問いの gl_* を null にする。"""
    hit = pl.col("question").is_in(questions.implode())
    return rows.with_columns(
        pl.when(hit).then(None).otherwise(pl.col(c)).alias(c) for c in COLUMNS
    )
