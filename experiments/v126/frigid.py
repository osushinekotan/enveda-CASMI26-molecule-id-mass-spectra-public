"""FRIGID の作った構造を、ranker を学び直さずに候補の行として足す（docs/plan_frigid.md の「提出に向けた順」）。

FRIGID は別の環境（荷の wheel を展開した site。torch は今の環境のもの）の別のプロセスで、GPU ごとに 1 つずつ回す。
入力は問いごとの、1 位の候補の分子式と、FRIGID 用の 4,096 ビットの指紋予測（frigid の種類だけを学んだ run）を立てたビット。
足す行は束の行と同じ道（順方向モデルの比べ方の表、図鑑のスペクトルなし、印は cfg.frigid_marker）で、窓はその問いの FRIGID の構造だけの塊にする。
FRIGID の構造はその問いの分子式と指紋で作ったので、質量の窓でほかの問いには配らない。
"""

import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

from .chem import describe
from .compare import metric_work, work_with_grid
from .config import ARTIFACTS, ON_KAGGLE, Config
from .extlib_rows import drop_duplicate_keys, extlib_forward, extlib_rows
from .fingerprints import morgan_bits
from .forward import Prepared
from .fpnet import FingerprintModel, load_fingerprint_model
from .ranker import GENERATED
from .runs import read_config
from .spectra import Peaks
from .structures import write_structures

# 手元で FRIGID 用の指紋予測を学んだ run と、提出の中身での置き場所
FP_RUN = "main/ff/gpw/ffp"
FP_PACKED = "frigid_fp"
MAX_BITS = 256
LOCAL_ASSETS = Path("data/working/frigid_assets_v1")
ASSET_TARS = ("wheels313", "frigid_src", "hf_cache", "runner")


def frigid_fp_files() -> tuple[Path, Path]:
    """FRIGID 用の指紋予測の設定と重み。"""
    packed = ARTIFACTS / FP_PACKED
    if packed.exists():
        return packed / "config.json", packed / "model.pt"
    return ARTIFACTS / FP_RUN / "config.json", ARTIFACTS / FP_RUN / "fp/fold0/model.pt"


def frigid_fp_model(device: str) -> FingerprintModel:
    config_path, model_path = frigid_fp_files()
    return load_fingerprint_model(read_config(config_path), model_path, device)


def on_bits(probability: np.ndarray) -> list[int]:
    """確率の和を四捨五入した数（1〜256）だけ、確率の高い順に ON にする（段 3 で決めた立て方）。"""
    n = int(np.clip(np.rint(probability.sum()), 1, MAX_BITS))
    return sorted(np.argsort(-probability, kind="stable")[:n].tolist())


def heavy_atoms(formula: str) -> int:
    return sum(
        int(n) if n else 1
        for element, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula)
        if element != "H"
    )


def frigid_inputs(
    table: pl.DataFrame,
    scored: pl.DataFrame,
    formulas: np.ndarray,
    probability: np.ndarray,
) -> pl.DataFrame:
    """問いごとの FRIGID の入力（id は問い、formula は 1 位の候補の分子式、bits）。候補のない問いは作らない。

    NOTE: 締め切りで止まったときに、届きやすく速い小さい分子が先に済むよう、重原子の少ない順に並べる
    """
    top = (
        scored.sort("question", "blend", "pool_index", descending=[False, True, False])
        .group_by("question", maintain_order=True)
        .first()
        .select("question", "pool_index")
    )
    spectra = dict(table.select("question", "rows").iter_rows())
    rows = [
        {
            "id": question,
            "formula": str(formulas[index]),
            "bits": on_bits(probability[spectra[question]].mean(0)),
        }
        for question, index in top.iter_rows()
    ]
    frame = pl.DataFrame(
        rows, schema={"id": pl.Int64, "formula": pl.String, "bits": pl.List(pl.Int64)}
    )
    return frame.with_columns(
        heavy=pl.col("formula").map_elements(heavy_atoms, return_dtype=pl.Int64)
    ).sort("heavy", "id")


def assets_dir() -> Path:
    if not ON_KAGGLE:
        return LOCAL_ASSETS
    return next(
        path.parent
        for path in Path("/kaggle/input").rglob("wheels313.tar")
        if (path.parent / "DLM.ckpt").exists()
    )


def unpack_assets(assets: Path, work: Path) -> None:
    """荷の tar を work に広げ、wheel を work/site に展開する。

    NOTE: pip で入れると Requires-Python の上限（ngboost 0.5.6 は 3.13 未満）で止まるので、wheel を zip として展開する
    """
    for name in ASSET_TARS:
        with tarfile.open(assets / f"{name}.tar") as tar:
            tar.extractall(work, filter="data")
    site = work / "site"
    site.mkdir()
    for wheel in sorted((work / "wheels313").glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(site)
    for data in site.glob("*.data"):
        for part in ("purelib", "platlib"):
            if (data / part).exists():
                shutil.copytree(data / part, site, dirs_exist_ok=True)


def frigid_env(work: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": f"{work / 'site'}:{work / 'frigid_src'}",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_CACHE": str(work / "hf_cache"),
    }


def run_frigid(
    inputs: pl.DataFrame, deadline: float, n_gpus: int, assets: Path | None = None
) -> pl.DataFrame:
    """FRIGID を GPU ごとのプロセスで回し、出力（id、rank、smiles、key、count、similarity）を返す。締め切りを過ぎると残りの問いは作らない。"""
    # NOTE: FRIGID のプロセスは広げた場所で動くので、荷の場所は絶対パスにする
    assets = (assets or assets_dir()).resolve()
    start = time.time()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        unpack_assets(assets, work)
        env = frigid_env(work)
        # 決めた入力の logit を、手元の上流の固定の CPU の値と突き合わせる（版の違いで値が変わっていないか）
        parity = {
            **env,
            "FRIGID_PARITY": str(work / "runner/parity"),
            "FRIGID_CKPT": str(assets / "DLM.ckpt"),
            "CUDA_VISIBLE_DEVICES": "0",
        }
        runner = work / "runner"
        for args in (["logits", "here"], ["compare"]):
            subprocess.run(
                [sys.executable, str(runner / "parity.py"), *args],
                env=parity,
                cwd=work,
                check=True,
            )
        print(f"frigid unpack and parity {time.time() - start:.0f} s", flush=True)
        processes = []
        for gpu in range(n_gpus):
            part = inputs[gpu::n_gpus]
            part.write_parquet(work / f"inputs{gpu}.parquet")
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        str(runner / "generate.py"),
                        "--inputs",
                        str(work / f"inputs{gpu}.parquet"),
                        "--out",
                        str(work / f"out{gpu}.parquet"),
                        "--checkpoint",
                        str(assets / "DLM.ckpt"),
                        "--length-model",
                        str(assets / "ngboost_n_tokens.joblib"),
                        "--deadline",
                        str(deadline),
                    ],
                    env={**env, "CUDA_VISIBLE_DEVICES": str(gpu)},
                    cwd=work,
                )
            )
        for process in processes:
            if process.wait() != 0:
                raise RuntimeError(f"FRIGID が止まった: {process.args}")
        outputs = pl.concat(
            [pl.read_parquet(work / f"out{gpu}.parquet") for gpu in range(n_gpus)]
        )
        seconds = [
            value
            for gpu in range(n_gpus)
            for value in pl.read_parquet(work / f"out{gpu}.stats.parquet")
            .get_column("seconds", default=pl.Series([], dtype=pl.Float64))
            .to_list()
        ]
    print(
        f"frigid {len(seconds)} / {inputs.height} molecules, {outputs.height} structures, "
        f"{np.mean(seconds) if seconds else float('nan'):.1f} s per molecule on {n_gpus} GPU, {time.time() - start:.0f} s",
        flush=True,
    )
    return outputs


def frigid_table(outputs: pl.DataFrame, top_n: int) -> pl.DataFrame:
    """FRIGID の出力を、問いの順に並べた候補の表（question、key、smiles、mass、formula）にする。

    問いごとに入力の指紋との類似の順（指紋なしなら作った順）で top_n 個まで。鍵は採点の鍵で作り直す（generate.py の鍵は互変異性体をそろえていない）。
    """
    picked = (
        outputs.sort(
            "id",
            pl.col("similarity").fill_null(-1.0),
            "rank",
            descending=[False, True, False],
        )
        .group_by("id", maintain_order=True)
        .head(top_n)
    )
    described = pl.DataFrame(
        describe(picked["smiles"].to_list()),
        schema=["smiles", "key", "mass", "formula"],
        orient="row",
    )
    return (
        picked.select(question="id")
        .with_columns(described)
        .drop_nulls("key")
        .unique(["question", "key"], keep="first", maintain_order=True)
    )


def frigid_windows(table: pl.DataFrame, frigid: pl.DataFrame) -> pl.DataFrame:
    """問いの表に、問いの順に並んだ FRIGID の構造の中の、その問いの塊を窓 lo、hi として付ける。"""
    blocks = (
        frigid.with_row_index("i")
        .group_by("question")
        .agg(
            lo=pl.col("i").min().cast(pl.Int64), hi=pl.col("i").max().cast(pl.Int64) + 1
        )
    )
    return table.drop("lo", "hi").join(blocks, on="question", maintain_order="left")


def with_marker(cfg: Config, rows: pl.DataFrame) -> pl.DataFrame:
    if cfg.frigid_marker == "generated" and GENERATED in rows.columns:
        return rows.with_columns(pl.lit(1.0).alias(GENERATED))
    return rows


def add_frigid_for_test(
    cfg: Config,
    run: str,
    table: pl.DataFrame,
    rows: pl.DataFrame,
    candidates: pl.DataFrame,
    frigid: pl.DataFrame,
    data: Prepared,
    target: Peaks,
    workers,
    device: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """テストの問いの行に、その問いの FRIGID の構造を足す。candidates は鍵を持つ候補の表（smiles、mass、formula、key）。"""
    if frigid.height == 0:
        return rows, candidates
    windows = frigid_windows(table, frigid)
    with tempfile.TemporaryDirectory() as folder:
        write_structures(frigid["smiles"].to_list(), workers, Path(folder))
        forward = extlib_forward(
            cfg,
            run,
            data,
            target,
            windows,
            Path(folder),
            frigid["mass"].to_numpy(),
            device,
            work_with_grid if "ct" in cfg.features else metric_work,
        )
    added = drop_duplicate_keys(
        rows,
        with_marker(cfg, extlib_rows(forward, candidates.height, rows.columns)),
        candidates["key"].to_numpy(),
        frigid["key"].to_numpy(),
        candidates.height,
    )
    print(
        f"frigid rows {added.height} questions {added['question'].n_unique()}",
        flush=True,
    )
    return (
        pl.concat([rows, added], how="diagonal").sort("question", "pool_index"),
        pl.concat([candidates, frigid.select(candidates.columns)]),
    )


def write_frigid_candidates(
    outputs: pl.DataFrame | None, questions: pl.Series, top_n: int, folder: Path
) -> None:
    """CV で足す FRIGID の候補の表を folder に書く。表（candidates.parquet）、2,048 ビットの Morgan（morgan.npy）、順方向モデルの断片の配列（structures/）、行を残す問い（questions.parquet）。

    outputs がなければ空の表を書く（FRIGID の行なしで、標本の問いの行だけ残して点を付ける 1 回目）。
    """
    folder.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"question": questions.cast(pl.Int64)}).write_parquet(
        folder / "questions.parquet"
    )
    if outputs is None or outputs.height == 0:
        frigid = pl.DataFrame(
            schema={
                "question": pl.Int64,
                "smiles": pl.String,
                "key": pl.String,
                "mass": pl.Float64,
                "formula": pl.String,
            }
        )
        frigid.write_parquet(folder / "candidates.parquet")
        np.save(folder / "morgan.npy", np.zeros((0, 2048 // 64), dtype=np.uint64))
        return
    frigid = frigid_table(outputs, top_n)
    frigid.write_parquet(folder / "candidates.parquet")
    np.save(folder / "morgan.npy", morgan_bits(frigid["smiles"].to_list()))
    with mp.get_context("spawn").Pool(len(os.sched_getaffinity(0))) as pool:
        write_structures(frigid["smiles"].to_list(), pool, folder / "structures")
    print(
        f"frigid candidates {frigid.height} questions {frigid['question'].n_unique()}",
        flush=True,
    )
