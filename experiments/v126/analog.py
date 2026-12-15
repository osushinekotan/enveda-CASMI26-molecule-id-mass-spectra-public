"""類似構造の伝播。問いに似たスペクトルを持つ分子を図鑑から探し、その構造と候補の似ている度合いを列にする。

図鑑のスペクトルがない候補にも図鑑の情報が届く。
"""

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .config import Config
from .features import load_library, read_questions, window_items
from .fingerprints import MORGAN
from .library import Library
from .pool import read_pool
from .spectra import Peaks, read_meta

COLUMNS = ("analog_max", "analog_sum", "analog_wmean", "analog_top", "analog_top_sim")
# ピークを置く刻み（Da）と、刻みの数。m/z は 4096 より小さい
BIN = 0.05
N_BINS = int(4096 / BIN)
# 中性損失として数える下限（Da）
MIN_LOSS = 1.0
# 比べる相手の質量の幅（Da）
MASS_SPAN = 200.0
N_ANALOGS = 200
# NOTE: 隠すスペクトルは問いごとに違うので、スペクトルごとには少し多めに残す
N_KEPT = 256
BATCH = 256
SIMILARITY_POWER = 3


@dataclass(frozen=True)
class Neighbors:
    """問いのスペクトル rows ごとの、似ている図鑑のスペクトルの行と類似度。形は（スペクトル、N_KEPT）で、足りない分の類似度は 0。"""

    rows: np.ndarray
    reference: np.ndarray
    similarity: np.ndarray


def representatives(meta: pl.DataFrame, pool_index: np.ndarray) -> np.ndarray:
    """図鑑の代表スペクトルの行。構造と極性ごとに 1 本で、timsTOF を優先し、次にピークの多い順。低分解能は m/z が合わないので使わない。"""
    return (
        meta.select("row", "mode", "family", "n_peaks")
        .with_columns(pool_index=pl.Series(pool_index))
        .filter(
            (pl.col("pool_index") >= 0)
            & (pl.col("family") != "low_res")
            & (pl.col("n_peaks") > 0)
        )
        .sort(
            pl.col("family") == "timsTOF",
            "n_peaks",
            "row",
            descending=[True, True, False],
        )
        .unique(["pool_index", "mode"], keep="first", maintain_order=True)["row"]
        .sort()
        .to_numpy()
    )


def unit_entries(
    owner: np.ndarray, bins: np.ndarray, values: np.ndarray, n_rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """（行、刻み）ごとに強度を足し、行ごとに長さを 1 にする。"""
    key, inverse = np.unique(owner * N_BINS + bins, return_inverse=True)
    summed = np.bincount(inverse, weights=values)
    row = key // N_BINS
    length = np.sqrt(np.bincount(row, weights=summed**2, minlength=n_rows))
    return row, key % N_BINS, summed / length[row]


def channels(
    peaks: Peaks, rows: np.ndarray, precursor: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """スペクトル rows の、m/z の刻みと中性損失の刻みのそれぞれの（行、刻み、値）。precursor は rows ごとの値。"""
    lengths = peaks.offsets[rows + 1] - peaks.offsets[rows]
    owner = np.repeat(np.arange(len(rows), dtype=np.int64), lengths)
    index = (
        np.arange(lengths.sum())
        - np.repeat(np.cumsum(lengths) - lengths, lengths)
        + np.repeat(peaks.offsets[rows], lengths)
    )
    mz = peaks.mz[index].astype(np.float64)
    intensity = peaks.intensity[index].astype(np.float64)
    loss = precursor[owner] - mz
    keep = loss >= MIN_LOSS
    return [
        unit_entries(owner, (mz / BIN).astype(np.int64), intensity, len(rows)),
        unit_entries(
            owner[keep],
            (loss[keep] / BIN).astype(np.int64),
            intensity[keep],
            len(rows),
        ),
    ]


@torch.no_grad()
def find_neighbors(
    query: Peaks,
    query_rows: np.ndarray,
    query_precursor: np.ndarray,
    query_negative: np.ndarray,
    query_mass: np.ndarray,
    library: Peaks,
    reference_rows: np.ndarray,
    library_precursor: np.ndarray,
    library_negative: np.ndarray,
    reference_mass: np.ndarray,
    device: str = "cuda",
) -> Neighbors:
    """問いのスペクトルごとに、同じ極性で質量の近い代表スペクトルとの類似度の上位を残す。

    類似度は m/z の刻みの cosine と中性損失の刻みの cosine の大きいほう。後者は、質量の違う分子どうしで同じ部分構造が抜けた形を拾う。
    query_precursor と query_negative は query の全部の行の値で、query_mass は query_rows ごとの値。
    """
    n = len(query_rows)
    reference = np.full((n, N_KEPT), -1, dtype=np.int64)
    similarity = np.zeros((n, N_KEPT), dtype=np.float32)
    for negative in (False, True):
        asked = np.flatnonzero(query_negative[query_rows] == negative)
        chosen = np.flatnonzero(library_negative[reference_rows] == negative)
        if len(asked) == 0 or len(chosen) == 0:
            continue
        rows = reference_rows[chosen]
        matrices = [
            torch.sparse_coo_tensor(
                torch.from_numpy(np.stack([row, column])),
                torch.from_numpy(value).float(),
                (len(rows), N_BINS),
            )
            .to_sparse_csr()
            .to(device)
            for row, column, value in channels(library, rows, library_precursor[rows])
        ]
        mass = torch.from_numpy(reference_mass[chosen]).float().to(device)
        k = min(N_KEPT, len(rows))
        for start in range(0, len(asked), BATCH):
            batch = asked[start : start + BATCH]
            best = torch.zeros((len(rows), len(batch)), device=device)
            for matrix, (row, column, value) in zip(
                matrices,
                channels(query, query_rows[batch], query_precursor[query_rows[batch]]),
                strict=True,
            ):
                dense = torch.zeros((N_BINS, len(batch)), device=device)
                dense[
                    torch.from_numpy(column).to(device),
                    torch.from_numpy(row).to(device),
                ] = torch.from_numpy(value).float().to(device)
                best = torch.maximum(best, torch.sparse.mm(matrix, dense))
            center = torch.from_numpy(query_mass[batch]).float().to(device)
            best[(mass[:, None] - center[None]).abs() > MASS_SPAN] = 0
            values, index = best.topk(k, dim=0)
            reference[batch[:, None], np.arange(k)] = rows[index.T.cpu().numpy()]
            similarity[batch[:, None], np.arange(k)] = values.T.cpu().numpy()
            print(
                f"{'negative' if negative else 'positive'} {start}/{len(asked)}",
                flush=True,
            )
    return Neighbors(query_rows, reference, similarity)


def question_analogs(
    neighbors: Neighbors, rows: np.ndarray, hide_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """問いの類似構造の、図鑑のスペクトルの行と類似度（降順）。スペクトルの間で最大を取り、隠すスペクトルを除いて上位 N_ANALOGS 本を残す。"""
    where = np.searchsorted(neighbors.rows, rows)
    reference = neighbors.reference[where].ravel()
    similarity = neighbors.similarity[where].ravel()
    keep = (similarity > 0) & ~np.isin(reference, hide_rows)
    reference, similarity = reference[keep], similarity[keep]
    if len(reference) == 0:
        return reference, similarity
    order = np.lexsort((-similarity, reference))
    reference, similarity = reference[order], similarity[order]
    first = np.r_[True, reference[1:] != reference[:-1]]
    reference, similarity = reference[first], similarity[first]
    top = np.argsort(-similarity, kind="stable")[:N_ANALOGS]
    return reference[top], similarity[top]


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """指紋の行列 a と b の、全部の組の Tanimoto。形は（a、b）。"""
    both = np.stack([np.bitwise_count(a & row).sum(1) for row in b], axis=1)
    union = (
        np.bitwise_count(a).sum(1)[:, None] + np.bitwise_count(b).sum(1)[None] - both
    )
    return both / np.maximum(union, 1)


def analog_columns(
    candidate_bits: np.ndarray,
    candidate_index: np.ndarray,
    analog_bits: np.ndarray,
    analog_index: np.ndarray,
    similarity: np.ndarray,
) -> dict[str, np.ndarray]:
    """候補ごとの列。similarity は降順で、類似構造がなければ欠損。

    NOTE: 候補自身のスペクトルは図鑑の列で比べるので、ここでは数えない。数えると、図鑑の列と同じ情報が入り、隠したスペクトルの有無で問いのモードごとに形が変わる
    """
    n = len(candidate_bits)
    if len(similarity) == 0:
        return {name: np.full(n, np.nan) for name in COLUMNS}
    values = tanimoto(candidate_bits, analog_bits)
    own = candidate_index[:, None] == analog_index[None]
    weight = similarity.astype(np.float64) ** SIMILARITY_POWER
    scored = np.where(own, 0.0, values) * weight
    total = scored.sum(1)
    return {
        "analog_max": scored.max(1),
        "analog_sum": total,
        "analog_wmean": total / np.maximum(weight.sum() - (own * weight).sum(1), 1e-12),
        "analog_top": np.where(own[:, 0], np.nan, values[:, 0]),
        "analog_top_sim": np.full(n, float(similarity[0])),
    }


_neighbors: Neighbors
_bits: np.ndarray
_pool_index: np.ndarray
_near: float


def _work(
    chunk: list[tuple[int, list[int], list[int], list[int], int]],
) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {name: [] for name in COLUMNS}
    questions, candidates = [], []
    for question, rows, hide_rows, chosen, answer in chunk:
        reference, similarity = question_analogs(
            _neighbors, np.array(rows), np.array(hide_rows, dtype=np.int64)
        )
        analog = _pool_index[reference]
        if answer >= 0 and len(analog):
            # NOTE: class3 の問いは、正解と似た構造が候補の表にない形を作るので、図鑑の類似構造からも外す
            keep = tanimoto(_bits[[answer]], _bits[analog])[0] < _near
            analog, similarity = analog[keep], similarity[keep]
        index = np.array(chosen)
        columns = analog_columns(_bits[index], index, _bits[analog], analog, similarity)
        for name in COLUMNS:
            parts[name].append(columns[name])
        questions.append(np.full(len(index), question))
        candidates.append(index)
    return {
        "question": np.concatenate(questions),
        "pool_index": np.concatenate(candidates),
        **{name: np.concatenate(parts[name]) for name in COLUMNS},
    }


def analog_table(
    items: pl.DataFrame,
    neighbors: Neighbors,
    bits: np.ndarray,
    pool_index: np.ndarray,
    near_answer: float,
    n_jobs: int = 30,
) -> pl.DataFrame:
    """問いごと、候補ごとの列の表。items の rows は neighbors のスペクトルで、hide_rows は図鑑のスペクトルの番号、candidates は bits の行、answer は類似構造から外す構造の行（なければ -1）。"""
    global _neighbors, _bits, _pool_index, _near
    _neighbors, _bits, _pool_index, _near = neighbors, bits, pool_index, near_answer
    jobs = list(
        items.select(
            "question", "rows", "hide_rows", "candidates", "answer"
        ).iter_rows()
    )
    chunks = [jobs[i : i + 50] for i in range(0, len(jobs), 50)]
    if n_jobs == 1:
        parts = [_work(chunk) for chunk in chunks]
    else:
        # NOTE: numpy の配列を書き写さずに渡すため fork にする。子は numpy しか使わない
        with mp.get_context("fork").Pool(n_jobs) as pool:
            parts = pool.map(_work, chunks)
    return pl.concat(pl.DataFrame(part) for part in parts).sort(
        "question", "pool_index"
    )


def search_library(
    query: Peaks,
    query_precursor: np.ndarray,
    query_negative: np.ndarray,
    table: pl.DataFrame,
    library: Library,
    pool: pl.DataFrame,
    device: str = "cuda",
) -> Neighbors:
    """問いの表 table のスペクトルに似た図鑑のスペクトルを探す。相手は train の代表スペクトル。"""
    meta = read_meta()
    # NOTE: 図鑑の後ろに外部図鑑のスペクトルを足しても（extlib_library）、相手は train の行だけにする。CV の似ているスペクトルの表は train の図鑑で探してある
    pool_index = library.pool_index[: meta.height]
    reference_rows = representatives(meta, pool_index)
    asked = table.select("rows", "mass").explode("rows").unique("rows").sort("rows")
    print(f"spectra {asked.height} references {len(reference_rows)}", flush=True)
    return find_neighbors(
        query,
        asked["rows"].to_numpy(),
        query_precursor,
        query_negative,
        asked["mass"].to_numpy(),
        library.peaks,
        reference_rows,
        meta["precursor_mz"].to_numpy(),
        library.negative,
        pool["mass"].to_numpy()[pool_index[reference_rows]],
        device,
    )


def build_analog_features(run: str, cfg: Config, folder: Path) -> None:
    """fold の問いの列の表を書く。似ているスペクトルも保存し、列は探し直さずに作り直せるようにする。"""
    table = read_questions(run, cfg)
    pool = read_pool()
    library = load_library(cfg, pool)
    neighbors = search_library(
        library.peaks,
        read_meta()["precursor_mz"].to_numpy(),
        library.negative,
        table,
        library,
        pool,
    )
    out = folder / "analog"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "neighbors.npz",
        rows=neighbors.rows,
        reference=neighbors.reference,
        similarity=neighbors.similarity,
    )
    rows = analog_table(
        window_items(table),
        neighbors,
        np.load(MORGAN),
        library.pool_index,
        cfg.near_answer,
    )
    (folder / "features").mkdir(parents=True, exist_ok=True)
    rows.write_parquet(folder / "features" / "analog.parquet")
    print(f"rows {rows.height}", flush=True)
