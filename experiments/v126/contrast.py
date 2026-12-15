"""同じ分子式の候補（異性体）どうしで順方向モデルの予測が割れる問いのピークで、候補が群の平均よりどれだけ多く当てているか（ff_contrast）。

候補の表の行、作った候補の行、束の行は予測の置き場所が別なので、問いの強いピークごとの当たり（compare.token_grid）を先に作り、行がそろってから問いと分子式の群で計算する。
"""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from .compare import (
    TOKENS,
    compare_questions,
    grid_names,
    question_tokens,
    work_with_grid,
)
from .config import Config
from .extras import formula_codes, generated_items
from .features import base_questions, read_all_questions, read_questions
from .forward import target_peaks
from .generate import generated_source
from .runs import find
from .spectra import Peaks, read_meta, read_peaks

# 当たりと同じ予測から作り直して、保存した表と突き合わせる比べ方の列
CHECKED = ("ff_cos_mean", "ff_precision_mean")
QUESTION_CHUNK = 2000


def contrast_scores(
    grid: np.ndarray, weight: np.ndarray, group: np.ndarray
) -> np.ndarray:
    """行ごとの contrast。grid は（行、ピーク）の当たり、weight は（行、ピーク）の問いのピークの重み、group は行ごとの群（問いと分子式）の番号。

    ピークの重みは、問いの重み × 同じ群の当たりの標準偏差で、群の全員が同じ強さを予測するピークは 0 になる。
    値は、重みの合計で割った、群の平均との差の重み付き平均。重みの合計が 0 の行（1 つだけの群など）は 0。
    """
    # NOTE: 割れるピークだけの cosine は、割れるピークが 1 本だと向きがみな同じになり、どの異性体も 1 になるので使わない（旧版の判断）
    _, inverse, size = np.unique(group, return_inverse=True, return_counts=True)
    total = np.zeros((len(size), grid.shape[1]))
    np.add.at(total, inverse, grid)
    deviation = grid - total[inverse] / size[inverse, None]
    square = np.zeros_like(total)
    np.add.at(square, inverse, deviation**2)
    scaled = weight * np.sqrt(square / size[:, None])[inverse]
    norm = scaled.sum(1)
    return np.where(
        norm > 0, (scaled * deviation).sum(1) / np.maximum(norm, 1e-300), 0.0
    )


def row_grids(
    pairs: pl.DataFrame,
    table: pl.DataFrame,
    pool_grid: pl.DataFrame,
    made_grid: pl.DataFrame,
    pool_height: int,
    ext_grid: pl.DataFrame | None = None,
    ext_base: int | None = None,
) -> pl.DataFrame:
    """（問い、候補）の組ごとの当たり。

    候補の表の行は元の問い（class3 は写す元の問い）の pool_grid から、作った候補の行は分子ごとの made_grid から、束の行（ext_base 以上）はその問いの ext_grid から引く。
    class3 の写しと、同じ分子の class1 と class2 の問いは、どれも同じスペクトルなので同じ当たりになる。
    """
    base = (
        pl.coalesce("source", "question")
        if "source" in table.columns
        else pl.col("question")
    )
    pairs = pairs.join(
        table.select("question", base.alias("base")),
        on="question",
        maintain_order="left",
    )
    index = pl.col("pool_index")
    made = (
        index >= pool_height
        if ext_base is None
        else index.is_between(pool_height, ext_base - 1)
    )
    parts = [
        pairs.filter(index < pool_height).join(
            pool_grid.rename({"question": "base"}),
            on=["base", "pool_index"],
            how="left",
            maintain_order="left",
        ),
        pairs.filter(made).join(
            made_grid, on="pool_index", how="left", maintain_order="left"
        ),
    ]
    if ext_grid is not None and ext_base is not None:
        parts.append(
            pairs.filter(index >= ext_base).join(
                ext_grid,
                on=["question", "pool_index"],
                how="left",
                maintain_order="left",
            )
        )
    return filled(pl.concat(parts).drop("base").sort("question", "pool_index"))


def joined_grids(pairs: pl.DataFrame, grid: pl.DataFrame) -> pl.DataFrame:
    """（問い、候補）の組ごとの当たりを、行ごとに当たりを持つ表 grid から引く（推論の道）。"""
    return filled(
        pairs.join(
            grid, on=["question", "pool_index"], how="left", maintain_order="left"
        )
    )


def filled(grid: pl.DataFrame) -> pl.DataFrame:
    if grid.select(pl.col(grid_names()[0]).is_null().any()).item():
        raise ValueError("当たりのない（問い、候補）の組がある")
    return grid


def contrast_table(
    items: pl.DataFrame,
    target: Peaks,
    formula: np.ndarray,
    grids: Callable[[pl.DataFrame], pl.DataFrame],
) -> pl.DataFrame:
    """items（question、candidates、rows）の問いごと、候補ごとの ff_contrast の表。formula は pool_index ごとの分子式の番号。

    grids は（問い、候補）の組の表を受け取り、同じ並びで当たり（ct_*）を付けて返す（CV は row_grids、推論は joined_grids）。問いのスペクトルにピークがない問いは欠損。
    """
    frames = []
    for start in range(0, items.height, QUESTION_CHUNK):
        part = items.slice(start, QUESTION_CHUNK).sort("question")
        pairs = (
            part.select("question", pl.col("candidates").alias("pool_index"))
            .explode("pool_index")
            .sort("question", "pool_index")
        )
        grid = grids(pairs)
        weight = np.zeros((part.height, TOKENS))
        for i, rows in enumerate(part["rows"].to_list()):
            values = question_tokens(target, np.array(rows))[2]
            weight[i, : len(values)] = values
        owner = np.repeat(
            np.arange(part.height), part["candidates"].list.len().to_numpy()
        )
        index = grid["pool_index"].to_numpy()
        score = contrast_scores(
            grid.select(grid_names()).to_numpy(),
            weight[owner],
            owner.astype(np.int64) * (int(formula.max()) + 1) + formula[index],
        )
        score[(weight.sum(1) == 0)[owner]] = np.nan
        frames.append(
            grid.select("question", "pool_index", ff_contrast=pl.Series(score))
        )
    return pl.concat(frames).sort("question", "pool_index")


def checked_grid(
    target: Peaks,
    saved: Path,
    questions: pl.DataFrame,
    tolerance: float,
    stored: pl.DataFrame,
) -> pl.DataFrame:
    """saved の予測から、問いの強いピークごとの当たりの表を作る。

    同じ予測から作り直した比べ方の列（CHECKED）が、ranker が使う保存した表 stored と合わなければ止める。予測と問いの並びのずれは、落ちずに意味のない列を作るため。
    """
    rows = compare_questions(
        target,
        np.load(saved / "pair_offsets.npy"),
        np.load(saved / "predicted_mz.npy", mmap_mode="r"),
        np.load(saved / "predicted_probability.npy", mmap_mode="r"),
        questions,
        tolerance,
        work=work_with_grid,
    )
    keys = ["question", "pool_index"]
    both = rows.select(*keys, *CHECKED).join(
        stored.select(*keys, *CHECKED), on=keys, suffix="_saved"
    )
    if not rows.height == both.height == stored.height:
        raise ValueError(
            f"行の数が保存した表と違う: {rows.height} {both.height} {stored.height}"
        )
    for name in CHECKED:
        if not np.allclose(
            both[name].to_numpy(),
            both[f"{name}_saved"].to_numpy(),
            rtol=0,
            atol=1e-9,
            equal_nan=True,
        ):
            raise ValueError(f"{name} が保存した表と合わない")
    print(f"checked {rows.height} rows against {saved}", flush=True)
    return rows.select(*keys, *grid_names())


def build_generated_ct(run: str, cfg: Config, folder: Path, pool: pl.DataFrame) -> None:
    """候補の表の行と作った候補の行の強いピークごとの当たりの表（束の行の段でも使う）と、全部の問いの ff_contrast の表を書く。行の組は add_generated と同じ。"""
    meta = read_meta()
    target = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    fold = cfg.folds[0]
    saved = find(run, f"forward/fold{fold}/pair_offsets.npy").parent
    asked = base_questions(read_all_questions(run)).filter(
        (pl.col("fold") == fold) & (pl.col("hi") > pl.col("lo"))
    )
    pool_grid = checked_grid(
        target,
        saved,
        asked,
        cfg.tolerance,
        pl.read_parquet(find(run, "features/forward.parquet")),
    )
    # NOTE: 作った候補の予測は、絞った run ではなく予測した run の forward の下にある（generate.generated_predictions）
    made_grid = (
        checked_grid(
            target,
            find(run, f"forward/fold{fold}/generated/pair_offsets.npy").parent,
            pl.read_parquet(generated_source(run) / "molecules.parquet").filter(
                pl.col("fold") == fold
            ),
            cfg.tolerance,
            pl.read_parquet(find(run, "features/generated.parquet")).with_columns(
                pl.col("pool_index") - pool.height
            ),
        )
        .with_columns(pl.col("pool_index") + pool.height)
        .drop("question")
    )
    out = folder / "ct"
    out.mkdir(parents=True, exist_ok=True)
    pool_grid.write_parquet(out / "pool_grid.parquet")
    made_grid.write_parquet(out / "made_grid.parquet")
    write_contrast(run, cfg, folder, pool, target, pool_grid, made_grid)


def write_contrast(
    run: str,
    cfg: Config,
    folder: Path,
    pool: pl.DataFrame,
    target: Peaks,
    pool_grid: pl.DataFrame,
    made_grid: pl.DataFrame,
) -> None:
    """候補の表の行と作った候補の行の当たりの表から、全部の問いの ff_contrast の表を書く。行の組は add_generated と同じ。"""
    items, candidates, _ = generated_items(run, cfg)
    contrast = contrast_table(
        items,
        target,
        formula_codes(pl.concat([pool["formula"], candidates["formula"]])),
        partial(
            row_grids,
            table=read_questions(run, cfg),
            pool_grid=pool_grid,
            made_grid=made_grid,
            pool_height=pool.height,
        ),
    )
    (folder / "features").mkdir(parents=True, exist_ok=True)
    contrast.write_parquet(folder / "features" / "generated_ct.parquet")
    print(
        f"rows {contrast.height} missing {contrast['ff_contrast'].is_nan().sum()}",
        flush=True,
    )
