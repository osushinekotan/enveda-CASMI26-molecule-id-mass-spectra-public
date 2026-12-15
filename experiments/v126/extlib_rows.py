"""外部図鑑の構造を候補の表の行と同じ扱いで足し、学んだ ranker で点を付け直す。

足した行は作った候補の印も PubChem の種の印も 0。cfg.extlib_library なら外部図鑑のスペクトルとの図鑑の列を付け、そうでなければ図鑑のスペクトルはない（lib_n 0、ほかの図鑑の列は空）。
ranker は学び直さない。CV では足した行はいつも外れなので、学ばせると外部図鑑の行を外れと覚える。
"""

import json
import tempfile
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from multiprocessing.pool import Pool
from pathlib import Path

import numpy as np
import polars as pl

from .analog import Neighbors, analog_table
from .compare import compare_questions, grid_names, metric_work, work_with_grid
from .config import CROSS_NAMES, EXTRA_FEATURES, Config
from .contrast import contrast_table, row_grids
from .cross import load_cross, xe_table
from .evaluate import score_questions, summarize
from .extlib import CANDIDATES, read_extlib_candidates, read_extlib_library
from .extras import binned_features, formula_codes, question_items, words_as_bytes
from .features import library_table, load_library, read_questions
from .fingerprints import MORGAN, morgan_bits
from .forward import (
    Prepared,
    load_forward,
    load_training,
    predict_pairs,
    question_pairs,
    target_peaks,
)
from .fpnet import kind_slices, lift_table
from .fznet import fz_table, load_fz, make_source
from .generate import (
    PUBCHEM_MARKER,
    TWO_MARKER,
    WINDOW_MARKER,
    add_generated,
    read_two_only,
)
from .glacier import glacier_table, mask_columns, masked_questions
from .groups import group_table
from .library import Queries, make_library
from .mix import mixed_table, model_runs
from .pool import read_pool
from .questions import window_bounds
from .ranker import (
    GENERATED,
    assemble_rows,
    blend,
    frame_rows,
    join_tables,
    part_scores,
)
from .runs import find
from .spectra import Peaks, read_meta, read_peaks
from .structures import Structures, load_structures, write_structures

# 2,048 bit の Morgan を 64 bit ずつ詰めた語の数
MORGAN_WORDS = 2048 // 64


def extlib_windows(table: pl.DataFrame, mass: np.ndarray, cfg: Config) -> pl.DataFrame:
    """問いの表に、質量の順に並んだ外部図鑑の構造の中の窓 lo、hi を付ける。窓が空の問いは落とす。"""
    lo, hi = window_bounds(
        table["mass"].fill_null(0.0).to_numpy(), mass, cfg.window_ppm
    )
    return table.with_columns(
        lo=pl.Series(lo).cast(pl.Int64), hi=pl.Series(hi).cast(pl.Int64)
    ).filter((pl.col("hi") > pl.col("lo")) & pl.col("mass").is_not_null())


def extlib_forward(
    cfg: Config,
    run: str,
    data: Prepared,
    target: Peaks,
    windows: pl.DataFrame,
    structures_folder: Path,
    mass: np.ndarray,
    device: str,
    work: Callable[
        [tuple[int, np.ndarray, int]], tuple[int, np.ndarray, dict[str, np.ndarray]]
    ] = metric_work,
) -> pl.DataFrame:
    """窓の中の外部図鑑の構造の、順方向モデルの比べ方の表。pool_index は外部図鑑の構造の番号。cfg.folds のモデルが複数あれば平均する。列を平均する相手（model_runs）があれば、run ごとの表を平均する。work は compare_questions に渡す 1 問の比べ方。"""
    data = replace(data, structures=load_structures(structures_folder, mass, device))
    _, pair_row, pair_candidate = question_pairs(windows)
    print(f"extlib pairs {len(pair_row)}", flush=True)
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
                    target, offsets, mz, probability, windows, cfg.tolerance, work=work
                )
            )
        tables.append(
            pl.concat(parts)
            .group_by("question", "pool_index")
            .mean()
            .sort("question", "pool_index")
        )
    return mixed_table(tables)


def extlib_rows(forward: pl.DataFrame, base: int, columns: list[str]) -> pl.DataFrame:
    """順方向の列の表を、候補の表の行と同じ形の行にする。印は 0、図鑑のスペクトルはない。"""
    rows = forward.with_columns(pl.col("pool_index") + base, lib_n=pl.lit(0.0))
    for name in (GENERATED, PUBCHEM_MARKER, WINDOW_MARKER, TWO_MARKER):
        if name in columns:
            rows = rows.with_columns(pl.lit(0.0).alias(name))
    return rows


def with_library_columns(
    cfg: Config,
    added: pl.DataFrame,
    windows: pl.DataFrame,
    queries: Queries,
    ext_keys: np.ndarray,
    base: int,
    n_jobs: int = 30,
) -> pl.DataFrame:
    """足す外部図鑑の行に、外部図鑑のスペクトルとの図鑑の列を付ける。ext_keys は窓の番号の並びの構造の鍵で、行の pool_index はそれに base を足した番号。

    NOTE: 正解は train の構造で、外部図鑑の候補は train にない構造なので、問いのスペクトルを隠す必要はない
    """
    meta, peaks = read_extlib_library()
    position = dict(zip(ext_keys.tolist(), range(len(ext_keys)), strict=True))
    owner = (
        meta["key"]
        .replace_strict(position, default=-1, return_dtype=pl.Int64)
        .to_numpy()
    )
    library = make_library(peaks, meta, owner, len(ext_keys), cfg)
    asked = windows.filter(pl.col("question").is_in(added["question"].implode()))
    asked = asked.with_columns(
        pl.Series("hide_rows", [[]] * asked.height, dtype=pl.List(pl.Int64))
    )
    columns = library_table(asked, library, queries, cfg.tolerance, n_jobs)
    columns = columns.with_columns(pl.col("pool_index") + base)
    print(
        f"extlib rows with library spectra {int((columns['lib_n'] > 0).sum())}",
        flush=True,
    )
    return added.drop("lib_n").join(columns, on=["question", "pool_index"], how="left")


def drop_duplicate_keys(
    rows: pl.DataFrame,
    added: pl.DataFrame,
    keys: np.ndarray,
    ext_keys: np.ndarray,
    base: int,
) -> pl.DataFrame:
    """足す外部図鑑の行のうち、同じ問いのほかの行（候補の表と作った候補）と採点の鍵が同じものを落とす。keys は番号 base 未満の行の鍵。

    NOTE: 作った候補は候補の表の鍵としか重複を落としていないので、外部図鑑と同じ構造が作った候補にもありうる。残すと同じ SMILES がリストに 2 つ入り、提出の形の確かめで落ちる
    """
    known = rows.select(
        "question",
        pl.Series("key", keys[rows["pool_index"].to_numpy()], dtype=pl.String),
    )
    added = added.with_columns(
        pl.Series(
            "key", ext_keys[added["pool_index"].to_numpy() - base], dtype=pl.String
        )
    )
    kept = added.join(known.unique(), on=["question", "key"], how="anti")
    print(f"extlib rows dropped as duplicates {added.height - kept.height}", flush=True)
    return kept.drop("key")


def drop_near_answers(
    rows: pl.DataFrame, table: pl.DataFrame, bits: np.ndarray, base: int, near: float
) -> pl.DataFrame:
    """class3 の問いで、正解と Tanimoto が near 以上の外部図鑑の行を落とす（窓の作りと同じ）。"""
    morgan = np.load(MORGAN, mmap_mode="r")
    answers = table.filter(pl.col("mode") == "class3").select(
        "question", "window_answer"
    )
    pairs = rows.select("question", "pool_index").join(answers, on="question")
    if pairs.height == 0:
        return rows
    a = np.asarray(morgan[pairs["window_answer"].to_numpy()])
    b = bits[pairs["pool_index"].to_numpy() - base]
    both = np.bitwise_count(a & b).sum(1)
    either = np.bitwise_count(a).sum(1) + np.bitwise_count(b).sum(1) - both
    dropped = pairs.filter(pl.Series(both / np.maximum(either, 1) >= near))
    return rows.join(
        dropped.select("question", "pool_index"),
        on=["question", "pool_index"],
        how="anti",
    )


def framed_with_extlib(
    run: str, cfg: Config, device: str = "cuda", inner: int | None = None
) -> tuple[pl.DataFrame, list[str], pl.DataFrame, int]:
    """fold の問いの、外部図鑑の行を足した（cfg.extlib_candidates のときだけ）文脈つきの行と列の名前、問いの表、外部図鑑の行の番号の始まり。inner を渡すと、その組の問いだけで組む。

    NOTE: 文脈の列は問いごとに作り、class3 の写しは元の問いと同じ組に入るので、組ごとに分けて組んでも値は変わらない（v084 で確かめた）。fold の全部で組むとメモリが 31 GB に近い
    """
    assert cfg.fp_kinds == ("morgan",) and cfg.generate_groups
    table = read_questions(run, cfg)
    if inner is not None:
        table = table.filter(pl.col("inner") == inner)
    asked = table["question"].implode()
    pool = read_pool()
    candidates = pl.read_parquet(find(run, "generated/candidates.parquet"))
    base = pool.height + candidates.height
    assert candidates["pool_index"].max() == base - 1
    tables = [
        pl.read_parquet(find(run, f"features/{name}.parquet"))
        for name in cfg.features
        if name not in EXTRA_FEATURES
    ]
    rows = add_generated(
        cfg,
        join_tables(tables).filter(pl.col("question").is_in(asked)),
        table,
        candidates,
        pl.read_parquet(find(run, "features/generated.parquet")),
        pl.read_parquet(find(run, "generated/near.parquet")),
        pl.read_parquet(find(run, "frigid/questions.parquet"))["question"]
        if cfg.frigid_rows
        else None,
        read_two_only(run, cfg),
    )
    ext = (
        read_extlib_candidates()
        if cfg.extlib_candidates
        else read_extlib_candidates().head(0)
    )
    ext_grid = None
    ext_bits = (
        np.load(CANDIDATES / "morgan.npy")
        if cfg.extlib_candidates
        else np.zeros((0, MORGAN_WORDS), dtype=np.uint64)
    )
    present = table.filter(
        pl.col("question").is_in(rows["question"].unique().implode())
    )
    if cfg.extlib_candidates or cfg.frigid_rows:
        _, data = load_training(cfg, pool, device)
        meta = read_meta()
        target = target_peaks(
            read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
        )
    if cfg.extlib_candidates:
        windows = extlib_windows(present, ext["mass"].to_numpy(), cfg)
        forward = extlib_forward(
            cfg,
            run,
            data,
            target,
            windows,
            CANDIDATES / "structures",
            ext["mass"].to_numpy(),
            device,
            work_with_grid if "ct" in cfg.features else metric_work,
        )
        if "ct" in cfg.features:
            ext_grid = forward.select(
                "question", pl.col("pool_index") + base, *grid_names()
            )
            forward = forward.drop(grid_names())
        added = drop_near_answers(
            extlib_rows(forward, base, rows.columns),
            table,
            ext_bits,
            base,
            cfg.near_answer,
        )
        keys = np.concatenate([pool["key"].to_numpy(), candidates["key"].to_numpy()])
        added = drop_duplicate_keys(rows, added, keys, ext["key"].to_numpy(), base)
        if cfg.extlib_library:
            library = load_library(cfg, pool)
            queries = Queries(
                library.peaks, library.negative, library.adduct, library.energy
            )
            added = with_library_columns(
                cfg, added, windows, queries, ext["key"].to_numpy(), base
            )
            # NOTE: 図鑑は類似構造の列で行の番号の対応だけを使うので、ピークを持ったまま行を組まない
            del library, queries
        print(
            f"extlib rows {added.height} questions {added['question'].n_unique()}",
            flush=True,
        )
        rows = pl.concat([rows, added], how="diagonal").sort("question", "pool_index")
    # FRIGID の行は束の行のうしろの番号に置く（frigid.py。問いの順に並んだ表で、窓はその問いの塊）
    frigid_base = base + ext.height
    frigid = pl.DataFrame(
        schema={
            "question": pl.Int64,
            "smiles": pl.String,
            "key": pl.String,
            "mass": pl.Float64,
            "formula": pl.String,
        }
    )
    frigid_bits = np.zeros((0, MORGAN_WORDS), dtype=np.uint64)
    if cfg.frigid_rows:
        folder = find(run, "frigid")
        frigid = pl.read_parquet(folder / "candidates.parquet")
        frigid_bits = np.load(folder / "morgan.npy")
    if frigid.height:
        # NOTE: frigid.py はこのファイルの関数を使うので、循環しないようここで読む
        from .frigid import frigid_windows, with_marker

        forward = extlib_forward(
            cfg,
            run,
            data,
            target,
            frigid_windows(present, frigid),
            folder / "structures",
            frigid["mass"].to_numpy(),
            device,
            work_with_grid if "ct" in cfg.features else metric_work,
        )
        if "ct" in cfg.features:
            frigid_grid = forward.select(
                "question", pl.col("pool_index") + frigid_base, *grid_names()
            )
            ext_grid = (
                frigid_grid if ext_grid is None else pl.concat([ext_grid, frigid_grid])
            )
            forward = forward.drop(grid_names())
        keys = np.concatenate(
            [
                pool["key"].to_numpy(),
                candidates["key"].to_numpy(),
                ext["key"].to_numpy(),
            ]
        )
        added = drop_duplicate_keys(
            rows,
            with_marker(cfg, extlib_rows(forward, frigid_base, rows.columns)),
            keys,
            frigid["key"].to_numpy(),
            frigid_base,
        )
        print(
            f"frigid rows {added.height} questions {added['question'].n_unique()}",
            flush=True,
        )
        rows = pl.concat([rows, added], how="diagonal").sort("question", "pool_index")
    pairs = rows.select("question", "pool_index")
    items = question_items(pairs, table)
    bits = np.concatenate(
        [
            np.load(MORGAN),
            morgan_bits(candidates["smiles"].to_list()),
            ext_bits,
            frigid_bits,
        ]
    )
    formulas = pl.concat(
        [pool["formula"], candidates["formula"], ext["formula"], frigid["formula"]]
    )
    extras = []
    if "analog" in cfg.features:
        saved = np.load(find(run, "analog/neighbors.npz"))
        extras.append(
            analog_table(
                items,
                Neighbors(saved["rows"], saved["reference"], saved["similarity"]),
                bits,
                load_library(cfg, pool).pool_index,
                cfg.near_answer,
            )
        )
    # 学習したモデルの列は、モデルを読む run ごとに表を作ってから平均する（mix.py）
    members = model_runs(cfg, run)
    if "fl" in cfg.features:
        fold = cfg.folds[0]
        extras.append(
            mixed_table(
                [
                    lift_table(
                        items,
                        np.load(
                            find(source, f"fp/fold{fold}/logits.npy"), mmap_mode="r"
                        ),
                        np.load(find(source, f"fp/fold{fold}/rows.npy")),
                        np.load(find(source, f"fp/fold{fold}/prior.npy")),
                        words_as_bytes(bits),
                        formula_codes(formulas),
                        kind_slices(cfg.fp_kinds),
                    )
                    for source in members
                ]
            )
        )
    if "fz" in cfg.features:
        meta = read_meta()
        spectra = make_source(
            cfg,
            meta,
            target_peaks(
                read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
            ),
            device,
        )
        extras.append(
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
    if "fb" in cfg.features:
        extras.append(
            mixed_table(
                [
                    binned_features(
                        cfg,
                        source,
                        items,
                        words_as_bytes(bits),
                        read_meta(),
                        read_peaks(),
                        device,
                    )
                    for source in members
                ]
            )
        )
    if "fg" in cfg.features:
        extras.append(
            group_table(
                items,
                np.concatenate(
                    [
                        pool["smiles"].to_numpy(),
                        candidates["smiles"].to_numpy(),
                        ext["smiles"].to_numpy(),
                        frigid["smiles"].to_numpy(),
                    ]
                ),
                read_meta(),
                read_peaks(),
                cfg.tolerance,
            )
        )
    if "ct" in cfg.features:
        meta = read_meta()
        extras.append(
            contrast_table(
                items,
                target_peaks(
                    read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
                ),
                formula_codes(formulas),
                partial(
                    row_grids,
                    table=table,
                    pool_grid=pl.read_parquet(find(run, "ct/pool_grid.parquet")),
                    made_grid=pl.read_parquet(find(run, "ct/made_grid.parquet")),
                    pool_height=pool.height,
                    ext_grid=ext_grid,
                    ext_base=base,
                ),
            )
        )
    for name in CROSS_NAMES:
        if name not in cfg.features:
            continue
        # NOTE: 候補の表の行と作った候補の行の列は rank の段と同じ値なので、保存した表から読み、束の行だけを計算する
        parts = [
            pl.read_parquet(find(run, f"features/generated_{name}.parquet")).join(
                pairs, on=["question", "pool_index"], how="semi"
            )
        ]
        added_pairs = pairs.filter(pl.col("pool_index") >= base)
        if added_pairs.height:
            added_items = question_items(added_pairs, table)
            added_structures = load_structures(
                CANDIDATES / "structures", ext["mass"].to_numpy(), device
            )
            parts.append(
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
                            added_items,
                            [(base, added_structures)],
                            cfg.forward_batch_fragments,
                            device,
                            name,
                        )
                        for source in members
                    ]
                )
            )
        extras.append(pl.concat(parts))
    if "gl" in cfg.features:
        extras.append(
            glacier_table(
                items,
                np.concatenate(
                    [
                        pool["smiles"].to_numpy(),
                        candidates["smiles"].to_numpy(),
                        ext["smiles"].to_numpy(),
                        frigid["smiles"].to_numpy(),
                    ]
                ),
                read_meta(),
                read_peaks(),
                pl.scan_parquet(find(run, "glacier/predictions.parquet")),
            )
        )
    masses = pl.concat(
        [
            pool.select("mass", "formula"),
            candidates.select("mass", "formula"),
            ext.select("mass", "formula"),
            frigid.select("mass", "formula"),
        ]
    )
    raw, columns = assemble_rows(
        [join_tables([rows, *extras])], table, masses, read_meta()
    )
    if "gl" in cfg.features:
        raw = mask_columns(raw, masked_questions(table, cfg.glacier_mask))
    framed, columns = frame_rows(cfg, raw, columns)
    if frigid.height:
        # NOTE: 当たりの印は行の番号が正解の番号と同じかで付くので、正解と同じ構造の FRIGID の行（class3 の問いで作れたとき）は鍵で付け直す
        index = framed["pool_index"].to_numpy() - frigid_base
        made = index >= 0
        row_key = np.where(
            made, frigid["key"].to_numpy()[np.where(made, index, 0)], None
        )
        framed = (
            framed.join(
                table.select("question", answer_key="key"),
                on="question",
                maintain_order="left",
            )
            .with_columns(
                label=pl.col("label")
                | (
                    pl.Series(row_key, dtype=pl.String) == pl.col("answer_key")
                ).fill_null(False)
            )
            .drop("answer_key")
        )
    return framed, columns, table, base


def rescore_with_extlib(
    run: str, cfg: Config, folder: Path, device: str = "cuda"
) -> None:
    """fold の問いに外部図鑑の行を足し（cfg.extlib_candidates のときだけ）、列を作り直して、学んだ ranker の OOF の分け方で点を付け直す。"""
    weights = find(run, "ranker").parent
    expected = json.loads((weights / "ranker" / "features.json").read_text())
    parts, tables = [], []
    for part in range(cfg.rank_folds):
        held, columns, table, base = framed_with_extlib(run, cfg, device, part)
        if columns != expected:
            raise ValueError("列が学習のときと違う")
        boosted, listwise = part_scores(cfg, weights, part, held, columns, device)
        parts.append(
            held.select("question", "pool_index", "label").with_columns(
                xgboost=pl.Series(boosted), listwise=pl.Series(listwise)
            )
        )
        tables.append(table)
        print(f"part {part}: rows {held.height}", flush=True)
        del held
    table = pl.concat(tables)
    scored_rows = blend(pl.concat(parts).sort("question", "pool_index"))
    out = folder / "rescored"
    out.mkdir(parents=True, exist_ok=True)
    scored_rows.write_parquet(out / "oof.parquet")
    scored = score_questions(scored_rows, "blend", table)
    scored.write_parquet(out / "scored_blend.parquet")
    with pl.Config(tbl_rows=40):
        print(summarize(scored))
    if cfg.extlib_candidates:
        top = (
            scored_rows.sort("question", "blend", descending=[False, True])
            .group_by("question", maintain_order=True)
            .first()
        )
        share = (top["pool_index"].to_numpy() >= base).mean()
        print("外部図鑑の行が 1 位の問いの割合", round(float(share), 4))


def add_extlib_for_test(
    cfg: Config,
    run: str,
    table: pl.DataFrame,
    rows: pl.DataFrame,
    candidates: pl.DataFrame,
    keys: np.ndarray,
    data: Prepared,
    target: Peaks,
    queries: Queries,
    workers: Pool,
    device: str,
) -> tuple[pl.DataFrame, pl.DataFrame, Structures | None]:
    """テストの問いの行に、窓に入る外部図鑑の構造を足し、足した構造の断片の配列（足す構造がなければ None）も返す。candidates は候補の表の続きに作った候補を足した表（smiles、mass、formula）で、keys はその行ごとの採点の鍵。断片の配列は窓に入る構造の分だけ作る。queries はテストのスペクトル。"""
    ext = read_extlib_candidates()
    windows = extlib_windows(table, ext["mass"].to_numpy(), cfg)
    if windows.height == 0:
        return rows, candidates, None
    used = np.unique(
        np.concatenate(
            [np.arange(lo, hi) for lo, hi in windows.select("lo", "hi").iter_rows()]
        )
    )
    subset = ext[used.tolist()]
    # NOTE: 窓は質量の順の連続した範囲なので、使う構造だけに詰めても問いごとの範囲は連続のまま
    windows = windows.with_columns(
        lo=pl.Series(np.searchsorted(used, windows["lo"].to_numpy())),
        hi=pl.Series(np.searchsorted(used, windows["hi"].to_numpy() - 1) + 1),
    )
    with tempfile.TemporaryDirectory() as folder:
        write_structures(subset["smiles"].to_list(), workers, Path(folder))
        forward = extlib_forward(
            cfg,
            run,
            data,
            target,
            windows,
            Path(folder),
            subset["mass"].to_numpy(),
            device,
            work_with_grid if "ct" in cfg.features else metric_work,
        )
        structures = load_structures(Path(folder), subset["mass"].to_numpy(), device)
    added = drop_duplicate_keys(
        rows,
        extlib_rows(forward, candidates.height, rows.columns),
        keys,
        subset["key"].to_numpy(),
        candidates.height,
    )
    if cfg.extlib_library:
        added = with_library_columns(
            cfg,
            added,
            windows,
            queries,
            subset["key"].to_numpy(),
            candidates.height,
            n_jobs=1,
        )
    print(
        f"extlib rows {added.height} questions {added['question'].n_unique()}",
        flush=True,
    )
    return (
        pl.concat([rows, added], how="diagonal").sort("question", "pool_index"),
        pl.concat([candidates, subset.select(candidates.columns)]),
        structures,
    )
