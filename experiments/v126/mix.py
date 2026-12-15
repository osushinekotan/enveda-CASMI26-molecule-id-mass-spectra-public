"""種の違う系統のモデルの列を平均する（extras、extlib_rows、infer から読むので、それらを読まない）。

学習したモデルから作る列（順方向、指紋予測、f·z、fb、ct、cross-encoder）の表は、種の違う系統でも同じ行（問いと候補）を持つ。モデルごとに表を作り、表ごとに値を平均すると、ranker はモデルを平均した列を読む。
rank の段の表は保存したものを平均する（mix_features）。束の行の段と推論では、列を作るところで model_runs の run ごとに表を作って平均する。
"""

import functools
import operator
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from .config import Config
from .forward import target_peaks
from .runs import find, lineage
from .spectra import read_meta, read_peaks

KEYS = ("question", "pool_index")
# ranker が読む表のうち、学習したモデルから作るもの。library と analog の表は種で変わらない。ct の表は、平均した当たりから作り直す
MIXED = (
    "forward",
    "generated",
    "generated_fl",
    "generated_fz",
    "generated_fb",
    "generated_xe",
)
# contrast（ct）のもとになる、問いの強いピークごとの当たりの表
GRIDS = ("pool_grid", "made_grid")


def model_runs(cfg: Config, run: str) -> tuple[str, ...]:
    """学習したモデルを読む run。自分の系統と、列を平均する相手（cfg.feature_members）。"""
    return (run, *cfg.feature_members)


def mixed_table(tables: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """同じ行を同じ順に持つ表を、列ごとに平均する。どれかの表で null の値は null のまま。表が 1 つならそのまま返す。"""
    first = tables[0]
    if len(tables) == 1:
        return first
    keys = [name for name in KEYS if name in first.columns]
    for other in tables[1:]:
        if not first.select(keys).equals(other.select(keys)):
            raise ValueError("平均する表の行がそろっていない")
    return first.select(
        *keys,
        *[
            (
                functools.reduce(operator.add, [table[name] for table in tables])
                / len(tables)
            )
            .cast(first.schema[name])
            .alias(name)
            for name in first.columns
            if name not in keys
        ],
    )


def mix_features(run: str, cfg: Config, folder: Path, pool: pl.DataFrame) -> None:
    """親の run と cfg.feature_members の run の列の表と当たりの表を平均して、この run に書く。ct の表は平均した当たりから作る。

    NOTE: ct をモデルごとに作ってから平均する形は取らない。束の行の段と推論は、行に付いてきた当たりから ct を作るので、当たりを平均する形にそろえる
    """
    # NOTE: contrast は extras を読み、extras はこのモジュールを読むので、循環しないようここで読む
    from .contrast import write_contrast

    # NOTE: 自分の系統の表は親の run から探す。この run から探すと、回し直したときに平均した表をもう一度平均する
    sources = (lineage(run)[1], *cfg.feature_members)
    for kind, names in (("features", MIXED), ("ct", GRIDS)):
        (folder / kind).mkdir(parents=True, exist_ok=True)
        for name in names:
            mixed_table(
                [
                    pl.read_parquet(find(source, f"{kind}/{name}.parquet"))
                    for source in sources
                ]
            ).write_parquet(folder / kind / f"{name}.parquet")
            print(name, flush=True)
    write_contrast(
        run,
        cfg,
        folder,
        pool,
        target_peaks(
            read_peaks(), read_meta()["precursor_mz"].to_numpy(), cfg.precursor_margin
        ),
        pl.read_parquet(folder / "ct" / "pool_grid.parquet"),
        pl.read_parquet(folder / "ct" / "made_grid.parquet"),
    )
