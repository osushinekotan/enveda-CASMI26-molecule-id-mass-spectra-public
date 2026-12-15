"""候補の表（train、COCONUT、PubChemLite の構造を採点のキーでまとめ、質量の順に並べたもの）。"""

import multiprocessing as mp

import polars as pl

from .chem import describe
from .config import CACHE, COCONUT_CSV, LITE_CSV, train_path

POOL = CACHE / "pool.parquet"
TRAIN_KEYS = CACHE / "train_keys.parquet"


def build_pool(n_jobs: int = 30) -> None:
    """全部の SMILES のキーを計算して、候補の表と、train の SMILES からキーを引く表を書く。"""
    sources = {
        "train": pl.scan_parquet(train_path()).select(
            pl.col("normalized_smiles").alias("smiles")
        ),
        "coconut": pl.scan_csv(COCONUT_CSV, infer_schema=False).select(
            pl.col("canonical_smiles").alias("smiles")
        ),
        "lite": pl.scan_csv(LITE_CSV, infer_schema=False).select(
            pl.col("SMILES").alias("smiles")
        ),
    }
    tables = {
        name: lazy.drop_nulls().unique().collect() for name, lazy in sources.items()
    }
    unique = pl.concat(tables.values()).unique().sort("smiles")["smiles"].to_list()
    print(f"smiles {len(unique)}", flush=True)
    chunks = [unique[i : i + 2000] for i in range(0, len(unique), 2000)]
    rows = []
    with mp.get_context("spawn").Pool(n_jobs) as pool:
        for i, part in enumerate(pool.imap_unordered(describe, chunks)):
            rows.extend(part)
            if i % 50 == 0:
                print(f"{i}/{len(chunks)}", flush=True)
    described = pl.DataFrame(
        rows, schema=["smiles", "key", "mass", "formula"], orient="row"
    ).drop_nulls("key")
    CACHE.mkdir(parents=True, exist_ok=True)
    described.join(tables["train"], on="smiles").write_parquet(TRAIN_KEYS)
    flagged = described.with_columns(
        pl.col("smiles").is_in(tables[name]["smiles"].to_list()).alias(f"in_{name}")
        for name in tables
    )
    # NOTE: 同じキーの SMILES は、提出に使う表記を決まるように train を先にして 1 つ選ぶ
    pool_table = (
        flagged.sort("in_train", "smiles", descending=[True, False])
        .group_by("key", maintain_order=True)
        .agg(
            pl.col("smiles", "mass", "formula").first(),
            pl.col("in_train", "in_coconut", "in_lite").any(),
        )
        .sort("mass", "key")
    )
    pool_table.write_parquet(POOL)
    print(
        pool_table.select(pl.len(), pl.col("in_train", "in_coconut", "in_lite").sum()),
        flush=True,
    )


def read_pool() -> pl.DataFrame:
    return pl.read_parquet(POOL)


def read_train_keys() -> pl.DataFrame:
    return pl.read_parquet(TRAIN_KEYS)
