"""作った候補を含む問いの、類似構造と指紋予測の列。

候補の表の行も作った候補の行も同じ関数で作る。class3 の問いは正解と似た構造を図鑑から外すので、class2 の行の写しでは作れない。
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .analog import Neighbors, analog_table, search_library
from .binned import binned_table, load_binned
from .config import ARTIFACTS, CROSS_NAMES, EXTRA_FEATURES, Config
from .cross import load_cross, xe_table
from .extlib import read_extlib_candidates
from .features import load_library, read_questions
from .fingerprints import MORGAN, morgan_bits
from .forward import (
    Prepared,
    Targets,
    load_training,
    make_conditions,
    target_peaks,
)
from .fpnet import (
    CONDITION_COLUMNS,
    kind_slices,
    lift_table,
    load_fingerprint_model,
    predict_logits,
)
from .fznet import fz_table, load_fz, make_source
from .generate import add_generated
from .glacier import (
    KEYS,
    glacier_table,
    predict,
    question_pairs,
    requests,
    spectrum_conditions,
)
from .groups import group_table
from .library import Library, Queries
from .mix import mixed_table, model_runs
from .runs import find
from .spectra import Peaks, read_meta, read_peaks
from .structures import Structures, load_structures


def question_items(pairs: pl.DataFrame, table: pl.DataFrame) -> pl.DataFrame:
    """（問い、候補）の組を問いごとの候補の並びにする。class3 の問いには、類似構造から外す正解の行を付ける。"""
    answer = (
        pl.when(pl.col("mode") == "class3")
        .then(pl.col("window_answer"))
        .otherwise(-1)
        .cast(pl.Int64)
        if "window_answer" in table.columns
        else pl.lit(-1, dtype=pl.Int64)
    )
    return (
        pairs.group_by("question", maintain_order=True)
        .agg(pl.col("pool_index").alias("candidates"))
        .join(
            table.select("question", "rows", "hide_rows", answer.alias("answer")),
            on="question",
            maintain_order="left",
        )
    )


def words_as_bytes(bits: np.ndarray) -> np.ndarray:
    """64 個ずつ詰めた指紋を、8 個ずつ詰めた形にする。"""
    return bits.view(np.uint8).reshape(len(bits), -1)


def formula_codes(formula: pl.Series) -> np.ndarray:
    return np.unique(formula.to_numpy(), return_inverse=True)[1]


def generated_items(
    run: str, cfg: Config
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray]:
    """全部の問いの、候補の表と作った候補の行（add_generated と同じ組）を問いごとにまとめた表と、作った候補の表と、候補の表に作った候補を続けた行の Morgan 指紋。"""
    items, candidates = generated_pairs(run, cfg)
    bits = np.concatenate(
        [np.load(MORGAN), morgan_bits(candidates["smiles"].to_list())]
    )
    return items, candidates, bits


def generated_pairs(run: str, cfg: Config) -> tuple[pl.DataFrame, pl.DataFrame]:
    """generated_items の、指紋を作らない形。"""
    table = read_questions(run, cfg)
    candidates = pl.read_parquet(find(run, "generated/candidates.parquet"))
    pairs = add_generated(
        cfg,
        pl.read_parquet(
            find(run, "features/library.parquet"), columns=["question", "pool_index"]
        ),
        table,
        candidates,
        pl.read_parquet(
            find(run, "features/generated.parquet"), columns=["question", "pool_index"]
        ),
        pl.read_parquet(find(run, "generated/near.parquet")),
    ).select("question", "pool_index")
    items = question_items(pairs, table)
    print(f"questions {items.height} rows {pairs.height}", flush=True)
    return items, candidates


def build_generated_extras(
    run: str, cfg: Config, folder: Path, pool: pl.DataFrame
) -> None:
    """全部の問いの、候補の表と作った候補の行の列の表を書く。行の組は add_generated と同じ。"""
    assert cfg.fp_kinds == ("morgan",)
    items, candidates, bits = generated_items(run, cfg)
    saved = np.load(find(run, "analog/neighbors.npz"))
    out = folder / "features"
    out.mkdir(parents=True, exist_ok=True)
    analog_table(
        items,
        Neighbors(saved["rows"], saved["reference"], saved["similarity"]),
        bits,
        load_library(cfg, pool).pool_index,
        cfg.near_answer,
    ).write_parquet(out / "generated_analog.parquet")
    print("analog done", flush=True)
    fold = cfg.folds[0]
    lift_table(
        items,
        np.load(find(run, f"fp/fold{fold}/logits.npy"), mmap_mode="r"),
        np.load(find(run, f"fp/fold{fold}/rows.npy")),
        np.load(find(run, f"fp/fold{fold}/prior.npy")),
        words_as_bytes(bits),
        formula_codes(pl.concat([pool["formula"], candidates["formula"]])),
        kind_slices(cfg.fp_kinds),
    ).write_parquet(out / "generated_fl.parquet")


def build_generated_fz(
    run: str, cfg: Config, folder: Path, device: str = "cuda"
) -> None:
    """全部の問いの、候補の表と作った候補の行の、2 つ目の指紋予測の列の表を書く。行の組は add_generated と同じ。"""
    items, _, bits = generated_items(run, cfg)
    meta = read_meta()
    peaks = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    model = load_fz(cfg, find(run, f"fz/fold{cfg.folds[0]}/model.pt"), device)
    out = folder / "features"
    out.mkdir(parents=True, exist_ok=True)
    fz_table(
        model,
        make_source(cfg, meta, peaks, device),
        items,
        words_as_bytes(bits),
        device,
    ).write_parquet(out / "generated_fz.parquet")


def build_generated_fb(
    run: str, cfg: Config, folder: Path, device: str = "cuda"
) -> None:
    """全部の問いの、候補の表と作った候補の行の、0.1 Da の順方向モデルの列の表を書く。行の組は add_generated と同じ。"""
    items, _, bits = generated_items(run, cfg)
    meta = read_meta()
    out = folder / "features"
    out.mkdir(parents=True, exist_ok=True)
    binned_features(
        cfg, run, items, words_as_bytes(bits), meta, read_peaks(), device
    ).write_parquet(out / "generated_fb.parquet")


def build_generated_xe(
    run: str, cfg: Config, folder: Path, pool: pl.DataFrame, device: str = "cuda"
) -> None:
    """全部の問いの、候補の表と作った候補の行の、異性体の cross-encoder の列の表を書く。行の組は add_generated と同じ。"""
    items, candidates = generated_pairs(run, cfg)
    _, data = load_training(cfg, pool, device)
    made = load_structures(
        find(run, "generated/structures"), candidates["mass"].to_numpy(), device
    )
    name = cfg.cross_name
    model = load_cross(cfg, find(run, f"{name}/fold{cfg.folds[0]}/model.pt"), device)
    out = folder / "features"
    out.mkdir(parents=True, exist_ok=True)
    xe_table(
        model,
        data.conditions,
        data.targets,
        items,
        [(0, data.structures), (pool.height, made)],
        cfg.forward_batch_fragments,
        device,
        name,
    ).write_parquet(out / f"generated_{name}.parquet")


def build_generated_fg(run: str, cfg: Config, folder: Path, pool: pl.DataFrame) -> None:
    """全部の問いの、候補の表と作った候補の行の、官能基と抜けた重さの列の表を書く。行の組は add_generated と同じ。"""
    items, candidates, _ = generated_items(run, cfg)
    out = folder / "features"
    out.mkdir(parents=True, exist_ok=True)
    group_table(
        items,
        np.concatenate([pool["smiles"].to_numpy(), candidates["smiles"].to_numpy()]),
        read_meta(),
        read_peaks(),
        cfg.tolerance,
    ).write_parquet(out / "generated_fg.parquet")


def build_generated_gl(
    run: str, cfg: Config, folder: Path, pool: pl.DataFrame, rows_from: list[str]
) -> None:
    """GLACIER の予測を作り、全部の問いの候補の表と作った候補の行の gl_* の表を書く。行の組は add_generated と同じ。

    予測は、この組に加えて rows_from の run（束の行の段）の OOF の行の構造の分も作る。束の行の段（extlib_rows.framed_with_extlib）は、保存した予測から全部の行の列を作るため。
    NOTE: 予測は種 0 と種 1 の run の共通の親（main/ff/gpw）の glacier/ に置き、足りない分だけ足す。両方の種は同じ作った候補の表を使う
    """
    items, candidates = generated_pairs(run, cfg)
    meta = read_meta()
    conditions = spectrum_conditions(meta)
    smiles = np.concatenate(
        [
            pool["smiles"].to_numpy(),
            candidates["smiles"].to_numpy(),
            read_extlib_candidates()["smiles"].to_numpy(),
        ]
    )
    table = read_questions(run, cfg)
    asked = [requests(question_pairs(items, conditions), smiles)]
    for other in rows_from:
        oof = pl.read_parquet(
            find(other, "rescored/oof.parquet"), columns=["question", "pool_index"]
        )
        asked.append(
            requests(question_pairs(question_items(oof, table), conditions), smiles)
        )
    wanted = pl.concat(asked).unique().sort(list(KEYS))
    path = ARTIFACTS / "main/ff/gpw/glacier/predictions.parquet"
    saved = pl.read_parquet(path) if path.exists() else None
    missing = (
        wanted
        if saved is None
        else wanted.join(saved.select(KEYS), on=list(KEYS), how="anti")
    )
    print(f"glacier requests {wanted.height}, to predict {missing.height}", flush=True)
    if missing.height:
        made = predict(missing, Path(cfg.glacier_checkpoint), cfg.glacier_shards)
        saved = made if saved is None else pl.concat([saved, made])
        path.parent.mkdir(parents=True, exist_ok=True)
        saved.write_parquet(path)
    assert saved is not None
    out = folder / "features"
    out.mkdir(parents=True, exist_ok=True)
    glacier_table(items, smiles, meta, read_peaks(), saved).write_parquet(
        out / "generated_gl.parquet"
    )


def binned_features(
    cfg: Config,
    run: str,
    items: pl.DataFrame,
    packed: np.ndarray,
    meta: pl.DataFrame,
    peaks: Peaks,
    device: str,
) -> pl.DataFrame:
    """items の候補の、0.1 Da の順方向モデルの列。packed は候補の行の 8 個ずつ詰めた Morgan 指紋。"""
    target = target_peaks(peaks, meta["precursor_mz"].to_numpy(), cfg.precursor_margin)
    return binned_table(
        load_binned(
            cfg,
            find(run, f"fb/fold{cfg.folds[0]}/model.pt"),
            packed.shape[1] * 8,
            device,
        ),
        Targets(
            torch.from_numpy(target.offsets).to(device),
            torch.from_numpy(target.mz).to(device),
            torch.from_numpy(target.intensity).to(device),
        ),
        make_conditions(meta.select(CONDITION_COLUMNS), device),
        items,
        packed,
        cfg.precursor_margin,
        device,
    )


def extras_for_test(
    cfg: Config,
    run: str,
    table: pl.DataFrame,
    pairs: pl.DataFrame,
    candidates: pl.DataFrame,
    meta: pl.DataFrame,
    queries: Queries,
    data: Prepared,
    library: Library,
    pool: pl.DataFrame,
    peaks: Peaks,
    sources: Sequence[tuple[int, Structures]],
    device: str,
) -> list[pl.DataFrame]:
    """テストの問いの列の表。CV と同じ関数を通す。candidates は候補の表の続きに作った候補を足した表。sources は（候補の番号の始まり、その番号から並ぶ構造の断片の配列）。

    NOTE: 指紋の配列（283 MB）を Kaggle に上げ直さずに済むよう、推論の中で作る
    """
    names = [name for name in cfg.features if name in EXTRA_FEATURES]
    if not names:
        return []
    items = question_items(pairs, table)
    bits = morgan_bits(candidates["smiles"].to_list())
    # 学習したモデルの列は、モデルを読む run ごとに表を作ってから平均する（mix.py）
    members = model_runs(cfg, run)
    out = []
    # NOTE: ct は全部の行の当たりから群を作るので、ここではなく infer.solve で行がそろってから作る
    for name in names:
        if name == "analog":
            neighbors = search_library(
                queries.peaks,
                meta["precursor_mz"].to_numpy(),
                queries.negative,
                table.filter(pl.col("mass").is_not_null()),
                library,
                pool,
                device,
            )
            out.append(
                analog_table(
                    items,
                    neighbors,
                    bits,
                    library.pool_index,
                    cfg.near_answer,
                    n_jobs=1,
                )
            )
        elif name == "fl":
            fold = cfg.folds[0]
            asked = np.arange(meta.height)
            out.append(
                mixed_table(
                    [
                        lift_table(
                            items,
                            predict_logits(
                                load_fingerprint_model(
                                    cfg, find(source, f"fp/fold{fold}/model.pt"), device
                                ),
                                data.targets,
                                data.conditions,
                                asked,
                                device,
                            ),
                            asked,
                            np.load(find(source, f"fp/fold{fold}/prior.npy")),
                            words_as_bytes(bits),
                            formula_codes(candidates["formula"]),
                            kind_slices(cfg.fp_kinds),
                            n_jobs=1,
                        )
                        for source in members
                    ]
                )
            )
        elif name == "fb":
            out.append(
                mixed_table(
                    [
                        binned_features(
                            cfg,
                            source,
                            items,
                            words_as_bytes(bits),
                            meta,
                            peaks,
                            device,
                        )
                        for source in members
                    ]
                )
            )
        elif name == "fg":
            out.append(
                group_table(
                    items,
                    candidates["smiles"].to_numpy(),
                    meta,
                    peaks,
                    cfg.tolerance,
                    n_jobs=1,
                )
            )
        elif name in CROSS_NAMES:
            out.append(
                mixed_table(
                    [
                        xe_table(
                            load_cross(
                                cfg,
                                find(source, f"{name}/fold{cfg.folds[0]}/model.pt"),
                                device,
                            ),
                            data.conditions,
                            data.targets,
                            items,
                            sources,
                            cfg.forward_batch_fragments,
                            device,
                            name,
                        )
                        for source in members
                    ]
                )
            )
        elif name == "fz":
            spectra = make_source(
                cfg,
                meta,
                target_peaks(
                    peaks, meta["precursor_mz"].to_numpy(), cfg.precursor_margin
                ),
                device,
            )
            out.append(
                mixed_table(
                    [
                        fz_table(
                            load_fz(
                                cfg,
                                find(source, f"fz/fold{cfg.folds[0]}/model.pt"),
                                device,
                            ),
                            spectra,
                            items,
                            words_as_bytes(bits),
                            device,
                        )
                        for source in members
                    ]
                )
            )
    return out
