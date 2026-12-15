"""MRR@25 の計算と、箱とモードごとの集計。"""

import numpy as np
import polars as pl

from .config import ARTIFACTS

TOP_K = 25
GROUPS = ("box", "mode")


def expected_reciprocal(above: np.ndarray, tied: np.ndarray) -> np.ndarray:
    """正解より上に above 個、同点に tied 個あるときの、同点を無作為に並べた場合の 1 / 順位の期待値。25 位より下は 0。

    NOTE: 同じ点の候補が多いと並べ方で値が大きく変わるので、どれか 1 つの順に決めず期待値で測る
    """
    harmonic = np.r_[0.0, np.cumsum(1.0 / np.arange(1, TOP_K + 1))]
    last = np.minimum(above + tied + 1, TOP_K)
    first = np.minimum(above, TOP_K)
    return (harmonic[last] - harmonic[first]) / (tied + 1)


def score_questions(
    rows: pl.DataFrame, score: str, table: pl.DataFrame
) -> pl.DataFrame:
    """rows（question, label, score の列）の点で問いごとの正解の順位を数える。正解が rows にない問いは 0 点。"""
    frame = rows.select(
        "question",
        "label",
        pl.col(score).fill_nan(None).fill_null(float("-inf")).alias("score"),
    )
    answers = frame.filter("label").select("question", pl.col("score").alias("answer"))
    counted = (
        frame.join(answers, on="question")
        .group_by("question")
        .agg(
            (pl.col("score") > pl.col("answer")).sum().cast(pl.Int64).alias("above"),
            ((pl.col("score") == pl.col("answer")).sum().cast(pl.Int64) - 1).alias(
                "tied"
            ),
        )
        .sort("question")
    )
    counted = counted.with_columns(
        rr=pl.Series(
            expected_reciprocal(counted["above"].to_numpy(), counted["tied"].to_numpy())
        )
    )
    return (
        table.select("question", "key", *GROUPS, "family")
        .join(counted, on="question", how="left")
        .with_columns(
            pl.col("rr").fill_null(0.0), pl.col("above").is_not_null().alias("reached")
        )
    )


def summarize(scored: pl.DataFrame, by: tuple[str, ...] = GROUPS) -> pl.DataFrame:
    return (
        scored.group_by(by)
        .agg(
            pl.len().alias("n"),
            pl.col("rr").mean().round(4).alias("mrr"),
            (pl.col("above").fill_null(1).eq(0) / (pl.col("tied").fill_null(0) + 1))
            .mean()
            .round(4)
            .alias("top1"),
            pl.col("reached").mean().round(4),
        )
        .sort(by)
    )


def main_score(report: pl.DataFrame, share_class1: float, share_class2: float) -> float:
    """主の数字。クラス 1 は np と lib、クラス 2 は np と one の平均を、テストの割合で足す。クラス 3 は入れない。

    NOTE: np は問いが少なくても最もテストに近いので、箱の問いの数では重みを付けない
    """

    def mrr(box: str, mode: str) -> float:
        return report.filter((pl.col("box") == box) & (pl.col("mode") == mode))[
            "mrr"
        ].item()

    class1 = (mrr("np", "class1") + mrr("lib", "class1")) / 2
    class2 = (mrr("np", "class2") + mrr("one", "class2")) / 2
    return share_class1 * class1 + share_class2 * class2


def compare(
    a: pl.DataFrame, b: pl.DataFrame, n_boot: int = 1000, seed: int = 0
) -> pl.DataFrame:
    """同じ問いでの b − a の平均と、分子を引き直した 95% 範囲を箱とモードごとに出す。"""
    joined = a.select("question", "key", *GROUPS, pl.col("rr").alias("rr_a")).join(
        b.select("question", pl.col("rr").alias("rr_b")), on="question"
    )
    rng = np.random.default_rng(seed)
    records = []
    for (box, mode), part in joined.group_by(GROUPS, maintain_order=True):
        # NOTE: 順を固定しないと、同じ入力でも引き直しの結果が実行ごとに変わる
        molecule = part.group_by("key", maintain_order=True).agg(
            (pl.col("rr_b") - pl.col("rr_a")).sum().alias("d"), pl.len().alias("n")
        )
        d, n = molecule["d"].to_numpy(), molecule["n"].to_numpy()
        draws = rng.integers(len(d), size=(n_boot, len(d)))
        boot = d[draws].sum(1) / n[draws].sum(1)
        records.append(
            {
                "box": box,
                "mode": mode,
                "n": part.height,
                "diff": d.sum() / n.sum(),
                "low": float(np.percentile(boot, 2.5)),
                "high": float(np.percentile(boot, 97.5)),
                "moved": float(
                    np.mean(part["rr_a"].to_numpy() != part["rr_b"].to_numpy())
                ),
            }
        )
    return (
        pl.DataFrame(records)
        .sort(GROUPS)
        .with_columns(pl.col("diff", "low", "high", "moved").round(4))
    )


def compare_runs(a: str, b: str, model: str) -> None:
    """2 つの run の model の点を同じ問いで比べる。"""
    left = pl.read_parquet(ARTIFACTS / a / "ranker" / f"scored_{model}.parquet")
    right = pl.read_parquet(ARTIFACTS / b / "ranker" / f"scored_{model}.parquet")
    with pl.Config(tbl_rows=40, tbl_width_chars=120):
        print(compare(left, right))
