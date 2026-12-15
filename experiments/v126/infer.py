"""テストの推論と、Kaggle に上げる中身の用意。"""

import json
import os
import shutil
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial
from multiprocessing.pool import Pool
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .chem import describe, neutral_mass
from .compare import compare_questions, grid_names, metric_work, work_with_grid
from .config import (
    ARTIFACTS,
    CROSS_NAMES,
    EXTRA_FEATURES,
    ON_KAGGLE,
    VERSION,
    Config,
    submission_path,
    test_path,
    train_path,
)
from .contrast import contrast_table, joined_grids
from .extlib import CANDIDATES as EXTLIB_CANDIDATES
from .extlib import LIBRARY as EXTLIB_LIBRARY
from .extlib_rows import add_extlib_for_test
from .extras import extras_for_test, formula_codes, question_items
from .features import library_table, load_library
from .forward import (
    Prepared,
    load_forward,
    predict_pairs,
    prepare,
    question_pairs,
    target_peaks,
)
from .fpnet import load_fingerprint_model, predict_logits
from .frigid import (
    FP_PACKED,
    add_frigid_for_test,
    frigid_fp_files,
    frigid_fp_model,
    frigid_inputs,
    frigid_table,
    run_frigid,
)
from .fznet import load_fz, make_source, merged_reader
from .generate import (
    WINDOW_MARKER,
    delta_reader,
    generate_for_test,
    generated_source,
    open_workers,
    uses_delta,
    with_made_rows,
)
from .library import (
    Library,
    Queries,
    adduct_codes,
    make_library,
    make_queries,
    question_features,
)
from .mix import mixed_table, model_runs
from .pool import POOL, TRAIN_KEYS, read_pool, read_train_keys
from .prior import POOL_RECORDS, movable_rows, reorder_by_records
from .questions import window_bounds
from .ranker import assemble_rows, blend, frame_rows, join_tables, saved_scores
from .runs import find, read_config
from .spectra import Peaks, clean, family_expr, flatten, for_similarity
from .structures import Structures

TOP_K = 25
# 候補のない分子に出す当て推量（提出は 1 個以上の SMILES が要る）。メタンはテストの正解にならない
NO_CANDIDATE = "C"
NOTHING_HIDDEN = np.zeros(0, dtype=np.int64)
# Kaggle に上げる中身の、作った構造を絞る順方向モデルの置き場所
GENERATING = "generating"


def read_train_subset(smiles: list[str]) -> pl.DataFrame:
    """候補の構造のスペクトルだけを train から読む。"""
    return (
        pl.scan_parquet(train_path())
        .filter(pl.col("normalized_smiles").is_in(smiles))
        .select(
            pl.col("normalized_smiles").alias("smiles"),
            "adduct",
            pl.col("ionization_mode").alias("mode"),
            "precursor_mz",
            pl.col("collision_energy_ev").list.mean().alias("ce"),
            "ms2_mzs",
            "ms2_normalized_intensities",
        )
        .collect(engine="streaming")
    )


def probe_lists(
    cfg: Config, test: pl.DataFrame, pool: pl.DataFrame, keys: pl.DataFrame
) -> dict[str, list[str]]:
    """train の構造だけを候補にして、図鑑との類似度の順に並べたリスト。"""
    per_molecule = (
        test.with_row_index("row")
        .with_columns(neutral=neutral_mass(test))
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("row"), pl.col("neutral").median())
    )
    mass = per_molecule["neutral"].to_numpy()
    pool_mass = pool["mass"].to_numpy()
    tolerance = mass * cfg.window_ppm * 1e-6
    lo = np.searchsorted(pool_mass, mass - tolerance, side="left")
    hi = np.searchsorted(pool_mass, mass + tolerance, side="right")
    in_train = pool["in_train"].to_numpy()
    wanted = np.unique(
        np.concatenate(
            [np.arange(a, b)[in_train[a:b]] for a, b in zip(lo, hi, strict=True)]
        )
    )
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .filter(pl.col("pool_index").is_in(wanted.tolist()))
    )
    smiles_rows = keys.join(index, on="key").select(
        "smiles", pl.col("pool_index").cast(pl.Int64)
    )
    subset = read_train_subset(smiles_rows["smiles"].to_list()).join(
        smiles_rows, on="smiles"
    )
    print(
        f"molecules {per_molecule.height} structures {len(wanted)} library spectra {subset.height}",
        flush=True,
    )
    library_peaks = clean(
        flatten(subset), subset["precursor_mz"].to_numpy(), cfg.top_k, cfg.min_intensity
    )
    library = make_library(
        library_peaks, subset, subset["pool_index"].to_numpy(), pool.height, cfg
    )
    test_precursor = test["precursor_mz"].to_numpy()
    query = for_similarity(
        clean(flatten(test), test_precursor, cfg.top_k, cfg.min_intensity),
        test_precursor,
        cfg.precursor_margin,
    )
    negative = test["ionization_mode"].eq("negative").to_numpy()
    adduct = adduct_codes(test)
    energy = test["collision_energy_ev"].list.mean().fill_null(float("nan")).to_numpy()
    smiles = pool["smiles"].to_numpy()
    lists = {}
    for (molecule, rows), start, end in zip(
        per_molecule.select("molecule_id", "row").iter_rows(), lo, hi, strict=True
    ):
        features = question_features(
            library,
            query,
            np.array(rows),
            negative,
            adduct,
            energy,
            int(start),
            int(end),
            NOTHING_HIDDEN,
            cfg.tolerance,
        )
        present = np.flatnonzero(features["lib_n"] > 0)
        score = np.nan_to_num(features[cfg.probe_score][present], nan=-1.0)
        picked = present[np.argsort(-score, kind="stable")[:TOP_K]] + start
        lists[molecule] = smiles[picked].tolist() or [NO_CANDIDATE]
    return lists


def spectra_of_test(cfg: Config, test: pl.DataFrame) -> tuple[pl.DataFrame, Peaks]:
    """テストのスペクトルを、train のスペクトルの表と同じ列にして掃除する。"""
    meta = (
        test.select(
            "adduct",
            pl.col("ionization_mode").alias("mode"),
            "precursor_mz",
            pl.col("collision_energy_ev").list.mean().alias("ce"),
            family_expr("instrument_type").alias("family"),
        )
        .with_row_index("row")
        .with_columns(pl.col("row").cast(pl.Int64))
    )
    peaks = clean(
        flatten(test), meta["precursor_mz"].to_numpy(), cfg.top_k, cfg.min_intensity
    )
    return meta.with_columns(n_peaks=pl.Series(np.diff(peaks.offsets))), peaks


def questions_of_test(
    cfg: Config, test: pl.DataFrame, meta: pl.DataFrame, pool: pl.DataFrame
) -> pl.DataFrame:
    """テストの分子ごとの問いの表。CV の問いの表と同じ列で、正解の行は空、図鑑から隠すスペクトルはない。"""
    table = (
        test.select("molecule_id")
        .with_columns(row=meta["row"], neutral=neutral_mass(meta))
        .group_by("molecule_id", maintain_order=True)
        .agg(pl.col("row").alias("rows"), pl.col("neutral").median().alias("mass"))
        .with_row_index("question")
        .with_columns(pl.col("question").cast(pl.Int64))
    )
    # NOTE: 付加イオンが全部知らないものの分子は質量が分からないので、候補の範囲を空にする
    lo, hi = window_bounds(
        table["mass"].fill_null(0.0).to_numpy(), pool["mass"].to_numpy(), cfg.window_ppm
    )
    return table.with_columns(
        lo=pl.Series(lo).cast(pl.Int64),
        hi=pl.Series(hi).cast(pl.Int64),
        pool_index=pl.lit(None, dtype=pl.Int64),
        hide_rows=pl.Series([[] for _ in range(table.height)], dtype=pl.List(pl.Int64)),
    )


def forward_table(
    cfg: Config,
    run: str,
    data: Prepared,
    target: Peaks,
    questions: pl.DataFrame,
    device: str,
) -> pl.DataFrame:
    """順方向モデルの比べ方の表。候補は data.structures の lo 以上 hi 未満。cfg.folds のモデルが複数あれば、列を平均する。列を平均する相手（model_runs）があれば、run ごとの表を平均する。

    cfg.features に ct があれば、contrast のための強いピークごとの当たり（ct_*）も付ける。
    """
    _, pair_row, pair_candidate = question_pairs(questions)
    print(f"pairs {len(pair_row)}", flush=True)
    tables = []
    for source in model_runs(cfg, run):
        parts = []
        for fold in cfg.folds:
            model = load_forward(
                cfg, find(source, f"forward/fold{fold}/model.pt"), device
            )
            offsets, mz, probability = predict_pairs(
                model,
                data,
                pair_row,
                pair_candidate,
                cfg.forward_top_k,
                device,
                cfg.forward_batch_fragments,
            )
            parts.append(
                compare_questions(
                    target,
                    offsets,
                    mz,
                    probability,
                    questions,
                    cfg.tolerance,
                    n_jobs=1,
                    work=work_with_grid if "ct" in cfg.features else metric_work,
                )
            )
        tables.append(
            pl.concat(parts)
            .group_by("question", "pool_index")
            .mean()
            .sort("question", "pool_index")
        )
    return mixed_table(tables)


def generating_files(run: str, fold: int) -> tuple[Path, Path]:
    """作った構造を絞る順方向モデルの設定と重み。CV で候補を作った run のものを使い、Kaggle では package が置いたものを使う。

    NOTE: 列のモデルだけを替えた子の run（v073 の fx）は、run から重みを探すと列のモデルが先に見つかり、CV と違うモデルで絞ってしまう
    """
    packed = ARTIFACTS / run / GENERATING
    if packed.exists():
        return packed / "config.json", packed / "forward" / f"fold{fold}" / "model.pt"
    source = generated_source(run).parent
    return source / "config.json", find(
        source.relative_to(ARTIFACTS).as_posix(), f"forward/fold{fold}/model.pt"
    )


def window_fz_files(run: str, cfg: Config, fold: int) -> tuple[Path, Path]:
    """窓の行を選ぶ点に足す f·z のモデルの設定と重み。CV で作る段が使った run（cfg.generate_window_fz）のものを使い、Kaggle では package が置いたものを使う。"""
    packed = ARTIFACTS / run / GENERATING / "fz"
    if packed.exists():
        return packed / "config.json", packed / f"fold{fold}" / "model.pt"
    return (
        ARTIFACTS / cfg.generate_window_fz / "config.json",
        find(cfg.generate_window_fz, f"fz/fold{fold}/model.pt"),
    )


@dataclass(frozen=True)
class Solved:
    """文脈の列を作る前の、候補の行と、列を作るのに要るもの。FRIGID の行を足したあと、列を作るところからやり直せるように持つ。candidates は鍵も持つ。"""

    rows: pl.DataFrame
    candidates: pl.DataFrame
    meta: pl.DataFrame
    peaks: Peaks
    queries: Queries
    library: Library
    data: Prepared | None
    target: Peaks | None
    # 候補の番号の始まりと、その番号から並ぶ構造の断片の配列（候補の表、作った候補、束の行の順）
    sources: tuple[tuple[int, Structures], ...] = ()


def solve(
    cfg: Config,
    run: str,
    meta: pl.DataFrame,
    peaks: Peaks,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    workers: Pool | None = None,
    device: str = "cuda",
) -> tuple[pl.DataFrame, list[str], pl.DataFrame]:
    """問いの表の候補ごとの特徴量（文脈の列を足したもの）を作り、列の名前と、候補の行ごとの表と一緒に返す。学習のときと同じ関数を通す。"""
    solved = solve_rows(cfg, run, meta, peaks, table, pool, workers, device)
    return finish_rows(cfg, run, table, solved, pool, device)


def solve_rows(
    cfg: Config,
    run: str,
    meta: pl.DataFrame,
    peaks: Peaks,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    workers: Pool | None = None,
    device: str = "cuda",
) -> Solved:
    """問いの表の候補の行（文脈の列の前まで）を作る。"""
    start = time.time()
    questions = table.filter(pl.col("hi") > pl.col("lo"))
    library = load_library(cfg, pool)
    queries = make_queries(peaks, meta, cfg)
    tables = {
        "library": library_table(questions, library, queries, cfg.tolerance, n_jobs=1)
    }
    print(f"library {time.time() - start:.0f} s", flush=True)
    made = None
    data, target = None, None
    sources: list[tuple[int, Structures]] = []
    if "forward" in cfg.features:
        data = prepare(cfg, meta, peaks, np.full(meta.height, -1), device)
        sources.append((0, data.structures))
        target = target_peaks(
            peaks, meta["precursor_mz"].to_numpy(), cfg.precursor_margin
        )
        tables["forward"] = forward_table(cfg, run, data, target, questions, device)
        print(f"forward {time.time() - start:.0f} s", flush=True)
        if cfg.generate_groups:
            assert workers is not None
            config_path, model_path = generating_files(run, cfg.folds[0])
            model = load_forward(read_config(config_path), model_path, device)
            delta_of = None
            if uses_delta(cfg.generate_groups):
                saved = f"fp/fold{cfg.folds[0]}"
                asked = np.arange(meta.height)
                delta_of = delta_reader(
                    predict_logits(
                        load_fingerprint_model(
                            cfg, find(run, f"{saved}/model.pt"), device
                        ),
                        data.targets,
                        data.conditions,
                        asked,
                        device,
                    ),
                    asked,
                    np.load(find(run, f"{saved}/prior.npy")).astype(np.float64),
                )
            extra_of = None
            if cfg.generate_window_fz:
                fz_config, fz_path = window_fz_files(run, cfg, cfg.folds[0])
                fz_cfg = read_config(fz_config)
                extra_of = merged_reader(
                    load_fz(fz_cfg, fz_path, device),
                    make_source(fz_cfg, meta, target, device),
                    np.arange(meta.height),
                    device,
                )
            made, ranged, structures = generate_for_test(
                cfg, table, data, model, pool, workers, device, delta_of, extra_of
            )
            sources.append((pool.height, structures))
            print(
                f"generate {time.time() - start:.0f} s, candidates {made.height}, gpu {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                flush=True,
            )
            made_features = forward_table(
                cfg, run, replace(data, structures=structures), target, ranged, device
            ).with_columns(pl.col("pool_index") + pool.height)
            print(f"generated forward {time.time() - start:.0f} s", flush=True)
    rows = join_tables(
        [tables[name] for name in cfg.features if name not in EXTRA_FEATURES]
    )
    candidates = pool.select("smiles", "mass", "formula", "key")
    if made is not None:
        rows = with_made_rows(cfg, rows, made_features, made)
        candidates = pl.concat([candidates, made.select(candidates.columns)])
    if cfg.extlib_candidates:
        assert workers is not None and made is not None
        assert data is not None and target is not None
        keys = np.concatenate([pool["key"].to_numpy(), made["key"].to_numpy()])
        first = candidates.height
        rows, candidates, added = add_extlib_for_test(
            cfg,
            run,
            table,
            rows,
            candidates,
            keys,
            data,
            target,
            queries,
            workers,
            device,
        )
        if added is not None:
            sources.append((first, added))
    print(f"rows {time.time() - start:.0f} s", flush=True)
    return Solved(
        rows, candidates, meta, peaks, queries, library, data, target, tuple(sources)
    )


def finish_rows(
    cfg: Config,
    run: str,
    table: pl.DataFrame,
    solved: Solved,
    pool: pl.DataFrame,
    device: str = "cuda",
) -> tuple[pl.DataFrame, list[str], pl.DataFrame]:
    """候補の行に、問いごとに作る列と文脈の列を足し、列の名前と候補の表と一緒に返す。"""
    start = time.time()
    # NOTE: 列は順方向モデルの表をいつも使うので、data と target はある
    assert solved.data is not None and solved.target is not None
    rows, candidates = solved.rows, solved.candidates
    extras = extras_for_test(
        cfg,
        run,
        table,
        rows.select("question", "pool_index"),
        candidates,
        solved.meta,
        solved.queries,
        solved.data,
        solved.library,
        pool,
        solved.peaks,
        solved.sources,
        device,
    )
    if "ct" in cfg.features:
        # NOTE: 表の行、作った候補の行、束の行の当たりは比べ方の表と一緒に行に付いてくるので、全部の行がそろったここで群を作る
        names = grid_names()
        grid = rows.select("question", "pool_index", *names)
        rows = rows.drop(names)
        # NOTE: 列の並びは ranker を学んだとき（cfg.features の順）と同じにする。ct のあとに来る列があるので、最後には足さない
        order = [name for name in cfg.features if name in EXTRA_FEATURES]
        extras.insert(
            order.index("ct"),
            contrast_table(
                question_items(grid.select("question", "pool_index"), table),
                solved.target,
                formula_codes(candidates["formula"]),
                partial(joined_grids, grid=grid),
            ),
        )
    print(f"extras {time.time() - start:.0f} s", flush=True)
    raw, columns = assemble_rows([rows, *extras], table, candidates, solved.meta)
    return *frame_rows(cfg, raw, columns), candidates


def top_lists(
    scored: pl.DataFrame, table: pl.DataFrame, smiles: np.ndarray
) -> dict[str, list[str]]:
    """分子ごとに、点の高い順の TOP_K 個の SMILES。候補のない分子は当て推量を 1 つ出す。"""
    ranked = (
        scored.sort("question", "blend", "pool_index", descending=[False, True, False])
        .group_by("question", maintain_order=True)
        .head(TOP_K)
    )
    chosen = dict(
        ranked.group_by("question", maintain_order=True).agg("pool_index").iter_rows()
    )
    return {
        molecule: smiles[chosen[question]].tolist()
        if question in chosen
        else [NO_CANDIDATE]
        for question, molecule in table.select("question", "molecule_id").iter_rows()
    }


def ranker_lists(
    cfg: Config,
    run: str,
    test: pl.DataFrame,
    pool: pl.DataFrame,
    write: Callable[[dict[str, list[str]]], None],
) -> None:
    """保存した順方向モデルと ranker でテストを解いて write に渡す。cfg.frigid_rows なら、そのあと FRIGID の行を足して点を付け直し、もう 1 回 write に渡す。"""
    start = time.time()
    workers = (
        open_workers(pool, cfg, cfg.generate_groups) if cfg.generate_groups else None
    )
    meta, peaks = spectra_of_test(cfg, test)
    table = questions_of_test(cfg, test, meta, pool)
    solved = solve_rows(cfg, run, meta, peaks, table, pool, workers)
    # NOTE: 子の run（提出の設定だけが違う run）は親の ranker を使う
    weights = find(run, "ranker").parent
    scored = score_rows(cfg, run, table, solved, pool, weights)
    lists = top_lists(scored, table, solved.candidates["smiles"].to_numpy())
    write(lists)
    if cfg.frigid_insert_slot:
        try:
            write(with_frigid_insert(cfg, table, solved, scored, lists, start))
        except Exception:  # noqa: BLE001
            # NOTE: FRIGID の段は足すだけの段なので、どこで落ちても 1 回目の提出を残す（Kaggle で提出を失わないため）
            traceback.print_exc()
    elif cfg.frigid_rows:
        assert workers is not None
        try:
            base = solved.candidates.height
            solved = with_frigid_rows(cfg, run, table, solved, scored, workers, start)
            scored = score_rows(cfg, run, table, solved, pool, weights)
            top = (
                scored.sort("question", "blend", descending=[False, True])
                .group_by("question", maintain_order=True)
                .first()
            )
            print(
                f"frigid: share of molecules whose first guess is a FRIGID structure {(top['pool_index'] >= base).mean():.3f}",
                flush=True,
            )
            write(top_lists(scored, table, solved.candidates["smiles"].to_numpy()))
        except Exception:  # noqa: BLE001
            # NOTE: FRIGID の段は足すだけの段なので、どこで落ちても 1 回目の提出を残す（Kaggle で提出を失わないため）
            traceback.print_exc()
    if workers is not None:
        workers.close()


def first_guess_changes(before: pl.DataFrame, after: pl.DataFrame) -> float:
    """点の付け方 2 つで、1 位の候補が違う問いの割合。"""
    first = [
        rows.sort("question", "blend", "pool_index", descending=[False, True, False])
        .group_by("question", maintain_order=True)
        .first()
        .select("question", "pool_index")
        for rows in (before, after)
    ]
    joined = first[0].join(first[1], on="question", suffix="_after")
    changed = joined["pool_index"].to_numpy() != joined["pool_index_after"].to_numpy()
    return float(changed.mean())


def score_rows(
    cfg: Config,
    run: str,
    table: pl.DataFrame,
    solved: Solved,
    pool: pl.DataFrame,
    weights: Path,
) -> pl.DataFrame:
    rows, columns, candidates = finish_rows(cfg, run, table, solved, pool)
    trained = json.loads((weights / "ranker" / "features.json").read_text())
    if columns != trained:
        raise ValueError(f"列が学習のときと違う: {set(columns) ^ set(trained)}")
    print(
        f"molecules {table.height} rows {rows.height} columns {len(columns)}",
        flush=True,
    )
    scored = blend(saved_scores(cfg, weights, rows, columns))
    if cfg.prior_weight:
        # NOTE: 窓の行は列の印で見分ける。印がない設定では、窓の行は動かせる行に入らない
        index = (
            rows.filter(pl.col(WINDOW_MARKER) == 1)["pool_index"].unique()
            if WINDOW_MARKER in rows.columns
            else pl.Series("pool_index", [], dtype=pl.Int64)
        )
        window = pl.DataFrame(
            {
                "pool_index": index,
                "smiles": candidates["smiles"].to_numpy()[index.to_numpy()],
            }
        )
        moved = reorder_by_records(scored, movable_rows(cfg, window), cfg.prior_weight)
        print(
            f"records: share of molecules whose first guess changed {first_guess_changes(scored, moved):.3f}",
            flush=True,
        )
        scored = moved
    return scored


def frigid_outputs(
    cfg: Config,
    table: pl.DataFrame,
    solved: Solved,
    scored: pl.DataFrame,
    start: float,
    device: str = "cuda",
) -> pl.DataFrame:
    """table の問いについて、1 位の候補の分子式と FRIGID 用の指紋予測で FRIGID を回した出力（id は問い）。"""
    assert solved.data is not None
    logits = predict_logits(
        frigid_fp_model(device),
        solved.data.targets,
        solved.data.conditions,
        np.arange(solved.meta.height),
        device,
    )
    probability = 1 / (1 + np.exp(-logits.astype(np.float64)))
    inputs = frigid_inputs(
        table,
        scored.filter(pl.col("question").is_in(table["question"].implode())),
        solved.candidates["formula"].to_numpy(),
        probability,
    )
    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    hours = cfg.frigid_hours if rerun else cfg.frigid_visible_hours
    torch.cuda.empty_cache()
    return run_frigid(inputs, start + hours * 3600, max(torch.cuda.device_count(), 1))


def with_frigid_rows(
    cfg: Config,
    run: str,
    table: pl.DataFrame,
    solved: Solved,
    scored: pl.DataFrame,
    workers: Pool,
    start: float,
    device: str = "cuda",
) -> Solved:
    """1 位の候補の分子式と FRIGID 用の指紋予測で FRIGID を回し、作った構造を行として足した Solved を返す。"""
    assert solved.data is not None and solved.target is not None
    outputs = frigid_outputs(cfg, table, solved, scored, start, device)
    frigid = frigid_table(outputs, cfg.frigid_top_n)
    rows, candidates = add_frigid_for_test(
        cfg,
        run,
        table,
        solved.rows,
        solved.candidates,
        frigid,
        solved.data,
        solved.target,
        workers,
        device,
    )
    return replace(solved, rows=rows, candidates=candidates)


def with_frigid_insert(
    cfg: Config,
    table: pl.DataFrame,
    solved: Solved,
    scored: pl.DataFrame,
    lists: dict[str, list[str]],
    start: float,
    device: str = "cuda",
) -> dict[str, list[str]]:
    """1 回目の 1 位の点が低い問いで FRIGID を回し、その 1 位が門を通れば、並びの cfg.frigid_insert_slot 位に差し込んだリストを返す。

    門は CV の標本で選んだ（data/working/scratch/v095/cv_insert.py。3 位、類似 0.7 以上、1 回目の 1 位の点 3.22 未満で、見込みは −0.0001）。
    FRIGID の 1 位がすでにその席より上にあれば変えず、下にあれば席まで上げ、なければ差し込んで最後を落とす。
    """
    slot = cfg.frigid_insert_slot
    asked = (
        scored.group_by("question")
        .agg(top=pl.col("blend").max())
        .filter(pl.col("top") < cfg.frigid_insert_top)["question"]
    )
    outputs = frigid_outputs(
        cfg,
        table.filter(pl.col("question").is_in(asked.implode())),
        solved,
        scored,
        start,
        device,
    )
    first = (
        outputs.sort(
            "id",
            pl.col("similarity").fill_null(-1.0),
            "rank",
            descending=[False, True, False],
        )
        .group_by("id", maintain_order=True)
        .first()
        .filter(pl.col("similarity") >= cfg.frigid_insert_similarity)
    )
    molecule_of = dict(table.select("question", "molecule_id").iter_rows())
    out = {molecule: list(items) for molecule, items in lists.items()}
    counts = {"inserted": 0, "moved": 0, "kept": 0}
    for question, smiles in first.select("id", "smiles").iter_rows():
        key = describe([smiles])[0][1]
        if key is not None:
            items = out[molecule_of[question]]
            keys = [row[1] for row in describe(items)]
            counts[insert_at(items, keys, smiles, key, slot)] += 1
    print(
        f"frigid insert: asked {asked.len()}, passed the gate {first.height}, {counts}",
        flush=True,
    )
    return out


def insert_at(
    items: list[str], keys: Sequence[str | None], smiles: str, key: str, slot: int
) -> str:
    """items（keys はその採点の鍵）の slot 位に smiles を置く。すでに slot 位より上にあれば変えず、下にあれば slot 位まで上げ、なければ差し込んで TOP_K を超えた分を落とす。何をしたかを返す。"""
    if key in keys[:slot]:
        return "kept"
    outcome = "moved" if key in keys else "inserted"
    if outcome == "moved":
        items.pop(keys.index(key))
    elif len(items) >= TOP_K:
        items.pop()
    items.insert(min(slot - 1, len(items)), smiles)
    return outcome


def check_lists(lists: dict[str, list[str]]) -> None:
    """提出の形を確かめる。分子ごとに 1〜25 個の重複のない SMILES。"""
    for molecule, items in lists.items():
        if not 1 <= len(items) <= TOP_K or len(set(items)) != len(items):
            raise ValueError(f"{molecule} のリストが提出の形ではない: {len(items)} 個")


def infer(cfg: Config, run: str, folder: Path) -> Path:
    test = pl.read_parquet(test_path())
    pool = read_pool()
    path = submission_path() if ON_KAGGLE else folder / "submission.csv"

    def write(lists: dict[str, list[str]]) -> None:
        check_lists(lists)
        pl.DataFrame(
            {
                "molecule_id": list(lists),
                "smiles": [";".join(items) for items in lists.values()],
            }
        ).write_csv(path)
        without = sum(items == [NO_CANDIDATE] for items in lists.values())
        print(
            f"wrote {path}: {len(lists)} molecules, {sum(len(items) for items in lists.values())} guesses, {without} without candidates",
            flush=True,
        )

    if cfg.probe == "train":
        write(probe_lists(cfg, test, pool, read_train_keys()))
    else:
        ranker_lists(cfg, run, test, pool, write)
    return path


def package(stage: Path, run: str) -> None:
    """Kaggle に上げる中身を stage に置く。コードと設定と重みと小さい表で、構造とスペクトルの配列は別の Model（表）で付ける。

    NOTE: run の重みを artifacts の直下に置くと、notebook は run を指定せずに infer を呼べる
    """
    cfg = read_config(ARTIFACTS / run / "config.json")
    target = stage / VERSION
    target.mkdir(parents=True)
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copy2(path, target / path.name)
    artifacts = target / "artifacts"
    (artifacts / "ranker").mkdir(parents=True)
    for path in find(run, "ranker").iterdir():
        if path.suffix in (".ubj", ".pt") or path.name == "features.json":
            shutil.copy2(path, artifacts / "ranker" / path.name)
    for fold in cfg.folds:
        (artifacts / "forward" / f"fold{fold}").mkdir(parents=True)
        shutil.copy2(
            find(run, f"forward/fold{fold}/model.pt"),
            artifacts / "forward" / f"fold{fold}" / "model.pt",
        )
    if cfg.generate_groups:
        packed = artifacts / GENERATING
        packed.mkdir()
        config_path, _ = generating_files(run, cfg.folds[0])
        (packed / "config.json").write_text(
            json.dumps(asdict(read_config(config_path)), indent=2)
        )
        for fold in cfg.folds:
            (packed / "forward" / f"fold{fold}").mkdir(parents=True)
            shutil.copy2(
                generating_files(run, fold)[1],
                packed / "forward" / f"fold{fold}" / "model.pt",
            )
        if cfg.generate_window_fz:
            fz_config, _ = window_fz_files(run, cfg, cfg.folds[0])
            (packed / "fz").mkdir()
            (packed / "fz" / "config.json").write_text(
                json.dumps(asdict(read_config(fz_config)), indent=2)
            )
            for fold in cfg.folds:
                (packed / "fz" / f"fold{fold}").mkdir()
                shutil.copy2(
                    window_fz_files(run, cfg, fold)[1],
                    packed / "fz" / f"fold{fold}" / "model.pt",
                )
    if "fl" in cfg.features or uses_delta(cfg.generate_groups):
        for fold in cfg.folds:
            (artifacts / "fp" / f"fold{fold}").mkdir(parents=True)
            for name in ("model.pt", "prior.npy"):
                shutil.copy2(
                    find(run, f"fp/fold{fold}/{name}"),
                    artifacts / "fp" / f"fold{fold}" / name,
                )
    for name in ("fz", "fb", *CROSS_NAMES):
        if name in cfg.features:
            for fold in cfg.folds:
                (artifacts / name / f"fold{fold}").mkdir(parents=True)
                shutil.copy2(
                    find(run, f"{name}/fold{fold}/model.pt"),
                    artifacts / name / f"fold{fold}" / "model.pt",
                )
    # 列を平均する相手の run の重みは、run の名前のフォルダに置く（find が同じ名前で探す）
    for member in cfg.feature_members:
        names = ["forward/fold{fold}/model.pt"]
        if "fl" in cfg.features:
            names += ["fp/fold{fold}/model.pt", "fp/fold{fold}/prior.npy"]
        names += [
            f"{name}/fold{{fold}}/model.pt"
            for name in ("fz", "fb", *CROSS_NAMES)
            if name in cfg.features
        ]
        for fold in cfg.folds:
            for name in names:
                packed = artifacts / member / name.format(fold=fold)
                packed.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(find(member, name.format(fold=fold)), packed)
    if cfg.frigid_rows or cfg.frigid_insert_slot:
        (artifacts / FP_PACKED).mkdir()
        for path in frigid_fp_files():
            shutil.copy2(path, artifacts / FP_PACKED / path.name)
    (artifacts / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    # NOTE: Kaggle は最上位のフォルダが 1 つだけの Model を平らに展開してフォルダの名前を消すので、cache を並べる
    (stage / "cache").mkdir()
    for path in (POOL, TRAIN_KEYS, POOL_RECORDS):
        shutil.copy2(path, stage / "cache" / path.name)
    if cfg.extlib_candidates:
        # 推論で要るのは外部図鑑の候補の表だけ。断片の配列は窓に入る構造の分だけ推論の中で作る
        (stage / "cache" / "extlib" / "candidates").mkdir(parents=True)
        shutil.copy2(
            EXTLIB_CANDIDATES / "candidates.parquet",
            stage / "cache" / "extlib" / "candidates" / "candidates.parquet",
        )
    if cfg.extlib_library:
        (stage / "cache" / "extlib" / "library").mkdir(parents=True)
        for name in ("meta.parquet", "offsets.npy", "mz.npy", "intensity.npy"):
            shutil.copy2(
                EXTLIB_LIBRARY / name, stage / "cache" / "extlib" / "library" / name
            )
