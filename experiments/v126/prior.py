"""候補の構造の PubChem の記録の数と、それを最後の点に足す並べ直し（docs/plan_public_495.md の段 1）。

記録の数の表（scripts/pubchem_counts.py が書く）を、立体を外した構造の InChIKey の先頭 14 文字で引く。
NOTE: 採点の鍵（互変異性体をそろえた形）で引くには PubChem の全部の構造をそろえ直すことになり重いので、PubChem 自身の鍵で引く。書き方が PubChem と違う互変異性体は引けず、記録なしになる
"""

import multiprocessing as mp
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import polars as pl
from rdkit import rdBase

from .chem import flat_mol, plain_key
from .config import CACHE, Config, records_path
from .pool import read_pool

POOL_RECORDS = CACHE / "records.parquet"
# 並べ直す上位の行の数。公開の 0.465 の notebook と同じ
TOP = 60
# カタログに載る構造の pop に足す値。公開の notebook が天然物の表に足す値と同じ
CATALOGUE_BONUS = 1.0


class Records(NamedTuple):
    """鍵の順に並んだ記録の数の表と、カタログに載る鍵。"""

    key14: np.ndarray
    sid: np.ndarray
    pmid: np.ndarray
    catalogue: np.ndarray


def read_records() -> Records:
    folder = records_path()
    return Records(
        np.load(folder / "key14.npy", mmap_mode="r"),
        np.load(folder / "sid.npy", mmap_mode="r"),
        np.load(folder / "pmid.npy", mmap_mode="r"),
        np.load(folder / "analyticon.npy"),
    )


def plain_keys(smiles: Sequence[str]) -> list[str]:
    """SMILES ごとの、立体を外した構造の InChIKey の先頭 14 文字。読めない構造は空。"""
    rdBase.DisableLog("rdApp.*")
    keys = []
    for text in smiles:
        mol = flat_mol(text)
        keys.append(plain_key(mol) if mol is not None else "")
    return keys


def look_up(records: Records, keys: Sequence[str]) -> pl.DataFrame:
    """鍵ごとの SID と PMID の数（表にない鍵は 0）と、カタログに載るか。"""
    wanted = np.asarray(keys, dtype="S14")
    at = np.minimum(np.searchsorted(records.key14, wanted), len(records.key14) - 1)
    found = records.key14[at] == wanted
    return pl.DataFrame(
        {
            "sid": np.where(found, records.sid[at], 0).astype(np.int64),
            "pmid": np.where(found, records.pmid[at], 0).astype(np.int64),
            "listed": np.isin(wanted, records.catalogue),
        }
    )


def build_records(n_jobs: int = 30) -> None:
    """候補の表の全部の構造の記録の数を書く。行は候補の表の行。"""
    table = look_up(read_records(), keys_of(read_pool()["smiles"].to_list(), n_jobs))
    table.write_parquet(POOL_RECORDS)
    print(
        f"rows {table.height} with records {(table['sid'] + table['pmid'] > 0).sum()} listed {table['listed'].sum()}",
        flush=True,
    )


def popularity(cfg: Config) -> pl.Expr:
    """ln(1 + SID) + ln(1 + PMID)。cfg.prior_catalogue なら、カタログに載る構造に CATALOGUE_BONUS を足す。"""
    pop = (pl.col("sid") + 1).log() + (pl.col("pmid") + 1).log()
    if cfg.prior_catalogue:
        pop = pop + CATALOGUE_BONUS * pl.col("listed").cast(pl.Float64)
    return pop.alias("pop")


def keys_of(smiles: list[str], n_jobs: int) -> list[str]:
    if n_jobs == 1:
        return plain_keys(smiles)
    chunks = [smiles[i : i + 2000] for i in range(0, len(smiles), 2000)]
    with mp.get_context("spawn").Pool(n_jobs) as workers:
        return [key for part in workers.imap(plain_keys, chunks) for key in part]


def movable_rows(cfg: Config, window: pl.DataFrame, n_jobs: int = 1) -> pl.DataFrame:
    """並べ直しで動かせる行（候補の表の行と窓の行）の pool_index と pop。window は窓の行の（pool_index、smiles）。"""
    pool = pl.read_parquet(POOL_RECORDS).with_row_index("pool_index")
    made = pl.concat(
        [
            window.select("pool_index"),
            look_up(read_records(), keys_of(window["smiles"].to_list(), n_jobs)),
        ],
        how="horizontal",
    )
    return pl.concat(
        [
            pool.select(pl.col("pool_index").cast(pl.Int64), popularity(cfg)),
            made.select(pl.col("pool_index").cast(pl.Int64), popularity(cfg)),
        ]
    )


def reorder_by_records(
    scored: pl.DataFrame, movable: pl.DataFrame, weight: float, top: int = TOP
) -> pl.DataFrame:
    """問いごとの上位 top 行のうち、記録がある動かせる行を、z + weight × pop の順にそれらの席の中で並べ直し、blend を席の順の点に置き換える。

    z は上位 top 行の全部の blend で取る（公開の notebook と同じ母集団）。movable は動かせる行の（pool_index、pop）で、pop が 0 の行と movable にない行（作った候補、束の行）は blend の順位の席に残す。
    NOTE: 記録がない行まで動かすと、PubChem に載らない正解（COCONUT にだけある構造、作った候補）が記録のある行に押し下げられる
    """
    seated = (
        scored.join(movable, on="pool_index", how="left")
        .with_columns(pl.col("pop").fill_null(0.0))
        .sort("question", "blend", "pool_index", descending=[False, True, False])
        .with_columns(pl.int_range(pl.len()).over("question").alias("seat"))
    )
    head = seated.filter(pl.col("seat") < top).with_columns(
        (
            (pl.col("blend") - pl.col("blend").mean().over("question"))
            / pl.col("blend").std(ddof=0).over("question")
        )
        .fill_nan(0.0)
        .fill_null(0.0)
        .alias("z")
    )
    moving = head.filter(pl.col("pop") > 0)
    seats = moving.select("question", "seat").with_columns(
        pl.int_range(pl.len()).over("question").alias("slot")
    )
    # NOTE: 点が同じ行は blend で分け、重みが 0 なら blend の順に戻るようにする
    moved = (
        moving.with_columns((pl.col("z") + weight * pl.col("pop")).alias("adjusted"))
        .sort(
            "question",
            "adjusted",
            "blend",
            "pool_index",
            descending=[False, True, True, False],
        )
        .with_columns(pl.int_range(pl.len()).over("question").alias("slot"))
        .drop("seat")
        .join(seats, on=["question", "slot"])
        .select(seated.columns)
    )
    kept = seated.join(
        moving.select("question", "pool_index"),
        on=["question", "pool_index"],
        how="anti",
    )
    return (
        pl.concat([kept, moved])
        .with_columns((-pl.col("seat").cast(pl.Float64)).alias("blend"))
        .drop("pop", "seat")
    )
