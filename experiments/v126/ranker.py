"""並べ替えのモデル。特徴量の表を読み、XGBoost と NN で並べて、問いの分子を学んでいないモデルの点（OOF）で測る。

特徴量は作り手ごとに 1 つの表で、列は生の値だけを持つ。問いの中の z と順位はここで一律に足す。
学習は問いの分子のハッシュ（inner）で分ける。

NOTE: fold をそのまま分け方にすると、np を解くモデルの学習に np が 1 問も入らず、1 fold で回すときと条件が変わるので使わない
"""

import json
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl
import torch
import xgboost as xgb

from .config import EXTRA_FEATURES, Config
from .evaluate import main_score, score_questions, summarize
from .features import read_questions
from .generate import (
    PUBCHEM_MARKER,
    TWO_MARKER,
    WINDOW,
    WINDOW_MARKER,
    add_generated,
    read_two_only,
)
from .glacier import mask_columns, masked_questions
from .listwise import Listwise, fit_listwise, make_lists, predict
from .pool import read_pool
from .prior import movable_rows, reorder_by_records
from .questions import stable_hash
from .relatives import relative_boost
from .runs import find
from .spectra import read_meta

MODELS = ("xgboost", "listwise")
INPUT_CHUNK = 262_144
CONTEXT_BATCH = 2


# 問い全体で同じ値の列。問いの中の文脈は作らない
QUERY_COLUMNS = (
    "log_window",
    "q_n_spectra",
    "q_peaks",
    "q_energy_mean",
    "q_energy_range",
    "q_negative",
    "q_metal",
    "q_mass",
)
# 作った候補の印。全部の行で 0 か 1 なので、問いの中の文脈は作らない
GENERATED = "generated"
# 同じ分子式の候補の中では同じ値か意味のない列。問いの中の文脈だけを作る
WINDOW_ONLY = ("mass_error_ppm", "lib_n")
# 構造の数と、その数に掛けた列。同じ分子式の候補（異性体）との比べにだけ意味があるので、問いの中の文脈は作らない
FORMULA_ONLY = ("grp_", "match_")
METAL_ADDUCTS = ("[M+Na]+", "[M+K]+")


def question_wide(name: str) -> bool:
    """問い全体で同じ値か、全部の行で 0 か 1 で、問いの中の文脈を作らない列か。"""
    return (
        name
        in (
            *QUERY_COLUMNS,
            GENERATED,
            PUBCHEM_MARKER,
            WINDOW_MARKER,
            TWO_MARKER,
            "analog_top_sim",
        )
        or (name.startswith("fp_") and name.endswith("_entropy"))
        or name.startswith("q_loss_")
    )


def query_columns(table: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """問いのスペクトルから作る、問いごとの列。"""
    return (
        table.select("question", "rows", "mass")
        .explode("rows")
        .join(
            meta.select(pl.col("row").alias("rows"), "n_peaks", "ce", "mode", "adduct"),
            on="rows",
        )
        .group_by("question")
        .agg(
            pl.len().cast(pl.Float64).alias("q_n_spectra"),
            pl.col("n_peaks").mean().alias("q_peaks"),
            pl.col("ce").mean().alias("q_energy_mean"),
            (pl.col("ce").max() - pl.col("ce").min()).alias("q_energy_range"),
            pl.col("mode").eq("negative").mean().alias("q_negative"),
            pl.col("adduct").is_in(METAL_ADDUCTS).mean().alias("q_metal"),
            pl.col("mass").first().alias("q_mass"),
        )
    )


def join_tables(tables: list[pl.DataFrame]) -> pl.DataFrame:
    rows = tables[0]
    for other in tables[1:]:
        rows = rows.join(
            other, on=["question", "pool_index"], how="left", maintain_order="left"
        )
    return rows


def assemble_rows(
    tables: list[pl.DataFrame],
    table: pl.DataFrame,
    pool: pl.DataFrame,
    meta: pl.DataFrame,
) -> tuple[pl.DataFrame, list[str]]:
    """問いと候補の行に、特徴量の表と問いの列をつなぐ。列の名前の一覧も返す。pool は候補の行ごとの質量と分子式で、meta は問いのスペクトルの表。"""
    mass = pool["mass"].to_numpy()
    rows = join_tables(tables)
    columns = [name for name in rows.columns if name not in ("question", "pool_index")]
    questions = table.select(
        "question",
        pl.col("pool_index").alias("answer"),
        pl.col("mass").alias("question_mass"),
        (pl.col("hi") - pl.col("lo")).alias("window"),
    )
    index = rows["pool_index"].to_numpy()
    rows = (
        rows.join(questions, on="question", maintain_order="left")
        .join(
            query_columns(table, meta),
            on="question",
            how="left",
            maintain_order="left",
        )
        .with_columns(
            candidate_mass=pl.Series(mass[index]),
            formula=pl.Series(pool["formula"].to_numpy()[index]),
        )
        .with_columns(
            (pl.col("pool_index") == pl.col("answer")).fill_null(False).alias("label"),
            (
                (pl.col("candidate_mass") - pl.col("question_mass"))
                / pl.col("question_mass")
                * 1e6
            )
            .abs()
            .alias("mass_error_ppm"),
            pl.col("window").cast(pl.Float64).log1p().alias("log_window"),
        )
    )
    return rows.drop("answer", "question_mass", "window", "candidate_mass"), [
        *columns,
        "mass_error_ppm",
        *QUERY_COLUMNS,
    ]


def load_rows(
    run: str, cfg: Config, table: pl.DataFrame, pool: pl.DataFrame
) -> tuple[pl.DataFrame, list[str]]:
    """cfg.features の表を読んで、問いと候補の行にする。cfg.generate_groups があれば作った候補の行も足す。"""
    if not cfg.generate_groups:
        tables = [
            pl.read_parquet(find(run, f"features/{name}.parquet"))
            for name in cfg.features
        ]
        return assemble_rows(tables, table, pool, read_meta())
    tables = [
        pl.read_parquet(find(run, f"features/{name}.parquet"))
        for name in cfg.features
        if name not in EXTRA_FEATURES
    ]
    candidates = pl.read_parquet(find(run, "generated/candidates.parquet"))
    rows = add_generated(
        cfg,
        join_tables(tables),
        table,
        candidates,
        pl.read_parquet(find(run, "features/generated.parquet")),
        pl.read_parquet(find(run, "generated/near.parquet")),
        two_only=read_two_only(run, cfg),
    )
    extras = [
        pl.read_parquet(find(run, f"features/generated_{name}.parquet"))
        for name in cfg.features
        if name in EXTRA_FEATURES
    ]
    rows, columns = assemble_rows(
        [join_tables([rows, *extras])],
        table,
        pl.concat(
            [pool.select("mass", "formula"), candidates.select("mass", "formula")]
        ),
        read_meta(),
    )
    if "gl" in cfg.features:
        rows = mask_columns(rows, masked_questions(table, cfg.glacier_mask))
    return rows, columns


def context_columns(
    value: pl.Expr, group: list[str], prefix: str, outside: pl.Expr | None = None
) -> list[pl.Expr]:
    """value の、group の中での z、順位、一番高い値との差。

    outside（行ごとの真偽）を渡すと、outside の行を除いた行を基準にする。outside の行の値も同じ基準で付けるので、順位は「自分より高い基準の行の数 + 1」、差は負にもなる。
    """
    base = value if outside is None else pl.when(~outside).then(value)
    spread = base.std().over(group)
    # NOTE: 全部同じ値の組は丸めの誤差で平均とずれ、0 で割ると inf になるので、広がりのない組は 0 にする
    z = (
        pl.when(spread > 1e-9)
        .then((value - base.mean().over(group)) / spread)
        .otherwise(0.0)
    )
    rank = value.rank("min", descending=True).over(group)
    if outside is not None:
        # 全部の行の中の順位から、自分より高い outside の行の数を引くと、基準の行の中の順位になる
        above = pl.when(outside).then(value).rank("min", descending=True).over(group)
        rank = (
            pl.when(outside)
            .then(rank - above + 1)
            .otherwise(base.rank("min", descending=True).over(group))
        )
    return [
        pl.when(value.is_null())
        .then(None)
        .otherwise(z)
        .cast(pl.Float32)
        .alias(f"{prefix}_z"),
        rank.cast(pl.Float32).alias(f"{prefix}_rank"),
        (base.max().over(group) - value).cast(pl.Float32).alias(f"{prefix}_gap"),
    ]


def add_context(
    rows: pl.DataFrame, columns: list[str], skip: str | None = None
) -> tuple[pl.DataFrame, list[str]]:
    """列ごとに、問いの中と同じ分子式の中での z、順位、一番高い値との差を足す。skip は、基準から外す行の印の列（1 の行を外す）。

    NOTE: 列が多く行も多いので、全部の列を float32 で持つ。XGBoost の入力は前から float32 で、値は変わらない
    NOTE: CONTEXT_BATCH 列ずつ足す。全部の式を 1 回の with_columns で並べると、並列に回る式の途中の値で常駐が 27.6 GB まで上がった（できる表は 7.1 GB）。2 列ずつで 17.0 GB、8 列ずつで 20.9 GB で、時間は同じだった
    """
    outside = None if skip is None else pl.col(skip) == 1
    names = []
    for start in range(0, len(columns), CONTEXT_BATCH):
        extra = []
        for name in columns[start : start + CONTEXT_BATCH]:
            if question_wide(name):
                continue
            value = pl.col(name).fill_nan(None)
            if not name.startswith(FORMULA_ONLY):
                extra += context_columns(value, ["question"], name, outside)
            if name not in WINDOW_ONLY:
                extra += context_columns(
                    value, ["question", "formula"], f"{name}_f", outside
                )
        rows = rows.with_columns(extra)
        names += [item.meta.output_name() for item in extra]
    return rows.with_columns(pl.col(columns).cast(pl.Float32)), [*columns, *names]


def frame_rows(
    cfg: Config, rows: pl.DataFrame, columns: list[str]
) -> tuple[pl.DataFrame, list[str]]:
    """文脈の列を足す。2 回の書き換えの行の印は、cfg.two_marker でなければ ranker に渡す列から外す（文脈の基準から外すためだけに行に持つ）。"""
    if not cfg.two_marker:
        columns = [name for name in columns if name != TWO_MARKER]
    return add_context(rows, columns, TWO_MARKER if cfg.context_skip_two else None)


def question_weights(
    table: pl.DataFrame,
    shares: dict[str, float],
    np_share: float,
    boost: dict[int, float] | None = None,
) -> dict[int, float]:
    """問いごとの学習の重み。モードごとの問いの重みの合計を shares の比に、np の問いの重みの合計を np_share にそろえる。平均は 1。boost は問いごとの倍率で、モードの中の配分だけを変える。

    NOTE: np は全部 fold 0 にあるので、そろえないと学習の中の np の割合が 1 fold（5%）と全部の fold（1%）で変わり、np の点も変わる
    """
    is_np = table["box"].eq("np").to_numpy()
    mode = table["mode"].to_numpy()
    scale = np.array([(boost or {}).get(item, 1.0) for item in table["question"]])
    weights = np.zeros(table.height)
    for name, share in shares.items():
        mask = mode == name
        weights[mask] = share * scale[mask] / max(scale[mask].sum(), 1e-12)
    if is_np.any():
        weights[is_np] *= np_share / weights[is_np].sum()
        weights[~is_np] *= (1 - np_share) / weights[~is_np].sum()
    weights *= table.height / weights.sum()
    return dict(zip(table["question"].to_list(), weights.tolist(), strict=True))


def fit_xgboost(
    cfg: Config,
    features: np.ndarray,
    columns: list[str],
    label: np.ndarray,
    question: np.ndarray,
    weights: dict[int, float],
    fit: np.ndarray,
    stop: np.ndarray,
    held: np.ndarray,
    path: Path,
) -> tuple[np.ndarray, dict[str, float]]:
    def matrix(mask: np.ndarray) -> xgb.DMatrix:
        groups = np.unique(question[mask])
        return xgb.DMatrix(
            features[mask],
            label=label[mask],
            qid=question[mask],
            weight=np.array([weights[int(item)] for item in groups]),
            feature_names=columns,
            nthread=16,
        )

    params = {
        "objective": "rank:ndcg",
        "eval_metric": "ndcg@25",
        "lambdarank_pair_method": "topk",
        "lambdarank_num_pair_per_sample": 25,
        "tree_method": "hist",
        "device": "cuda",
        "learning_rate": cfg.rank_learning_rate,
        "max_depth": cfg.rank_max_depth,
        "min_child_weight": cfg.rank_min_child_weight,
        "subsample": cfg.rank_subsample,
        "colsample_bytree": cfg.rank_colsample,
        "seed": cfg.seed,
    }
    booster = xgb.train(
        params,
        matrix(fit),
        num_boost_round=cfg.rank_rounds,
        evals=[(matrix(stop), "valid")],
        early_stopping_rounds=cfg.rank_early_stopping,
        verbose_eval=False,
    )
    model = booster[: booster.best_iteration + 1]
    model.save_model(path)
    print(
        f"  xgboost rounds {booster.best_iteration + 1} valid {booster.best_score:.4f}",
        flush=True,
    )
    return model.predict(
        xgb.DMatrix(features[held], feature_names=columns, nthread=16)
    ), cast("dict[str, float]", model.get_score(importance_type="total_gain"))


def scaled_inputs(
    features: np.ndarray,
    scaling: dict[str, np.ndarray],
    rows: np.ndarray | None = None,
) -> np.ndarray:
    """NN の入力。平均と分散でそろえ、欠けている値は 0 にして欠けの印を足す。rows があればその行だけ作る。

    NOTE: 行のまとまりごとに書き込む。全部の行を一度に作ると、そろえた値、欠けの印、つないだ結果が同時にでき、ranker の最大メモリ（30.6 GB）を押し上げていた
    """
    picked = np.arange(len(features)) if rows is None else rows
    missing = np.flatnonzero(scaling["has_missing"])
    width = features.shape[1]
    out = np.empty((len(picked), width + len(missing)), dtype=np.float32)
    for start in range(0, len(picked), INPUT_CHUNK):
        block = features[picked[start : start + INPUT_CHUNK]]
        end = start + len(block)
        out[start:end, :width] = np.nan_to_num(
            (block - scaling["mean"]) / scaling["std"], copy=False
        )
        out[start:end, width:] = np.isnan(block[:, missing])
    return out


def input_scaling(features: np.ndarray, fit: np.ndarray) -> dict[str, np.ndarray]:
    """学習の行の平均と分散。

    NOTE: 集計だけ float64 で行う。float32 で足し上げると、行が多いので平均と分散の丸めの誤差が大きくなる
    """
    chosen = features[fit]
    std = np.nanstd(chosen, axis=0, dtype=np.float64).astype(features.dtype)
    return {
        "mean": np.nanmean(chosen, axis=0, dtype=np.float64).astype(features.dtype),
        "std": np.where(std > 0, std, 1.0).astype(features.dtype),
        "has_missing": np.isnan(chosen).any(0),
    }


def answers_in_group(
    rows: pl.DataFrame, candidates: pl.DataFrame, group: str
) -> pl.Series:
    """正解の行が作った候補の群 group にある問い。"""
    members = candidates.filter(pl.col("group") == group)["pool_index"]
    return (
        rows.filter(pl.col("label") & pl.col("pool_index").is_in(members.implode()))[
            "question"
        ]
        .unique()
        .sort()
    )


def fit_models(
    cfg: Config,
    rows: pl.DataFrame,
    features: np.ndarray,
    columns: list[str],
    table: pl.DataFrame,
    folder: Path,
    relatives: pl.DataFrame | None = None,
    easy_questions: pl.Series | None = None,
) -> pl.DataFrame:
    """分子で分けて学び、問いの分子を見ていないモデルの点を返す。rows は（question、pool_index、label）の列で、features は同じ行の列 columns の値。relatives があれば class2 の問いの重みを cfg.relative_shares にそろえる。

    クラス 3 役は cfg.class3_train の問いのうち、作った候補で正解に届く問いだけを学ぶ。届かない問いは行がない。
    easy_questions があれば、class3_easy はその問いだけを学ぶ。
    """
    question = rows["question"].to_numpy()
    index_of = {item: i for i, item in enumerate(table["question"].to_list())}
    position = np.array([index_of[int(item)] for item in question])
    split = table["inner"].to_numpy()[position]
    keys = table["key"].to_list()
    is_stop = np.array(
        [stable_hash(f"{key}/stop/{cfg.seed}") % 10 == 0 for key in keys]
    )[position]
    label = rows["label"].to_numpy()
    shares = {"class1": cfg.share_class1, "class2": cfg.share_class2}
    if cfg.share_class3 > 0:
        shares[cfg.class3_train] = cfg.share_class3
    if cfg.share_class3_easy > 0:
        shares["class3_easy"] = cfg.share_class3_easy
    trained = table.filter(
        pl.col("box").is_in(list(cfg.train_boxes))
        & pl.col("mode").is_in(list(shares))
        & (
            pl.col("mode").is_in(["class1", "class2"])
            | pl.col("question").is_in(pl.Series(np.unique(question)).implode())
        )
    )
    if easy_questions is not None:
        trained = trained.filter(
            (pl.col("mode") != "class3_easy")
            | pl.col("question").is_in(easy_questions.implode())
        )
    in_train = np.isin(question, trained["question"].to_numpy())
    boost = (
        None
        if relatives is None
        else relative_boost(trained, relatives, cfg.relative_shares)
    )
    weights = question_weights(trained, shares, cfg.np_share, boost)
    weights.update(
        {item: 1.0 for item in table["question"].to_list() if item not in weights}
    )
    scores = {name: np.zeros(len(rows)) for name in MODELS}
    importance: dict[str, float] = {}
    out = folder / "ranker"
    out.mkdir(parents=True, exist_ok=True)
    for part in np.unique(split):
        held = split == part
        fit = ~held & in_train & ~is_stop
        stop = ~held & in_train & is_stop
        print(
            f"split {part}: train {len(np.unique(question[fit]))} stop {len(np.unique(question[stop]))} held {len(np.unique(question[held]))}",
            flush=True,
        )
        predicted, gain = fit_xgboost(
            cfg,
            features,
            columns,
            label.astype(np.float32),
            question,
            weights,
            fit,
            stop,
            held,
            out / f"xgboost_{part}.ubj",
        )
        scores["xgboost"][held] = predicted
        for name, value in gain.items():
            importance[name] = importance.get(name, 0.0) + value
        scaling = input_scaling(features, fit)
        fit_lists, stop_lists, held_lists = (
            make_lists(
                scaled_inputs(features, scaling, np.flatnonzero(mask)),
                question[mask],
                label[mask],
                weights,
            )
            for mask in (fit, stop, held)
        )
        model = fit_listwise(fit_lists, stop_lists, cfg, cfg.seed)
        scores["listwise"][held] = predict(model, held_lists, "cuda")
        torch.save(
            {"model": model.state_dict(), **scaling}, out / f"listwise_{part}.pt"
        )
        # NOTE: 残すと次の組の XGBoost の段まで入力（9 GB ほど）を持ち越す（v089 の 2 本目で学習の段が 18 GB から 27 GB に上がった）
        del fit_lists, stop_lists, held_lists
    total = sum(importance.values()) or 1.0
    (out / "features.json").write_text(json.dumps(columns))
    (out / "gain.json").write_text(
        json.dumps(
            {
                name: value / total
                for name, value in sorted(importance.items(), key=lambda item: -item[1])
            },
            indent=0,
        )
    )
    return rows.with_columns(
        xgboost=pl.Series(scores["xgboost"]), listwise=pl.Series(scores["listwise"])
    )


def question_z(name: str) -> pl.Expr:
    """列 name の問いの中の z。広がりのない問いは 0。"""
    return (
        (
            (pl.col(name) - pl.col(name).mean().over("question"))
            / pl.col(name).std().over("question")
        )
        .fill_nan(0)
        .fill_null(0)
    )


def blend(rows: pl.DataFrame) -> pl.DataFrame:
    """2 つの点を問いの中で z にして平均する。"""
    return rows.with_columns(blend=(question_z(MODELS[0]) + question_z(MODELS[1])) / 2)


def part_scores(
    cfg: Config,
    folder: Path,
    part: int,
    rows: pl.DataFrame,
    columns: list[str],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """分け方 part で学んだ XGBoost と NN の、rows の点。"""
    features = rows.select(columns).to_numpy()
    booster = xgb.Booster()
    booster.load_model(folder / "ranker" / f"xgboost_{part}.ubj")
    booster.set_param({"device": "cpu"})
    boosted = booster.predict(xgb.DMatrix(features, feature_names=columns, nthread=16))
    # NOTE: 保存した平均と分散は numpy の配列なので、weights_only では読めない
    saved = torch.load(
        folder / "ranker" / f"listwise_{part}.pt",
        map_location=device,
        weights_only=False,
    )
    inputs = scaled_inputs(features, saved)
    model = Listwise(inputs.shape[1], cfg).to(device)
    model.load_state_dict(saved["model"])
    question = rows["question"].to_numpy()
    lists = make_lists(
        inputs,
        question,
        rows["label"].to_numpy(),
        dict.fromkeys(question.tolist(), 1.0),
    )
    return boosted, predict(model, lists, device)


def saved_scores(
    cfg: Config,
    folder: Path,
    rows: pl.DataFrame,
    columns: list[str],
    device: str = "cuda",
) -> pl.DataFrame:
    """学習した全部のモデルで rows に点を付ける。

    分け方ごとのモデルの点を問いの中の z にして、XGBoost と NN のそれぞれで平均する。
    NOTE: NN の点の大きさはモデルごとに違うので、そのまま平均せず z にそろえる
    """
    scored = rows.select("question", "pool_index", "label")
    parts = range(cfg.rank_folds)
    for part in parts:
        boosted, listwise = part_scores(cfg, folder, part, rows, columns, device)
        scored = scored.with_columns(
            pl.Series(f"xgboost_{part}", boosted),
            pl.Series(f"listwise_{part}", listwise),
        )
    return scored.with_columns(
        pl.mean_horizontal(question_z(f"{name}_{part}") for part in parts).alias(name)
        for name in MODELS
    ).select("question", "pool_index", "label", *MODELS)


def report_generated(scored: pl.DataFrame, table: pl.DataFrame, n_pool: int) -> None:
    """作った候補が上位に入る問いの割合と、上位 25 個に占める割合。"""
    top = (
        scored.with_columns((pl.col("pool_index") >= n_pool).alias("made"))
        .sort("question", "blend", descending=[False, True])
        .group_by("question", maintain_order=True)
        .head(25)
        .group_by("question")
        .agg(
            pl.col("made").first().alias("made_top1"),
            pl.col("made").mean().alias("made_top25"),
        )
    )
    print(
        table.select("question", "box", "mode")
        .join(top, on="question")
        .group_by("box", "mode")
        .agg(pl.len().alias("n"), pl.col("made_top1", "made_top25").mean().round(4))
        .sort("box", "mode")
    )


def rank(run: str, cfg: Config, folder: Path) -> None:
    table = read_questions(run, cfg)
    pool = read_pool()
    framed, columns = frame_rows(cfg, *load_rows(run, cfg, table, pool))
    print(
        f"rows {framed.height} columns {len(columns)} questions {table.height}",
        flush=True,
    )
    rows = framed.select("question", "pool_index", "label")
    features = framed.select(columns).to_numpy()
    # NOTE: 表と配列を両方持つと、作った候補を足した行数では本体のメモリの 31 GB に収まらない
    del framed
    relatives = (
        pl.read_parquet(find(run, "relatives.parquet")) if cfg.relative_shares else None
    )
    # NOTE: 正解が書き換えの候補の問いまで学ぶと、作った候補全体が上がって class2 が下がった（v070 の w05）
    easy_questions = (
        answers_in_group(
            rows, pl.read_parquet(find(run, "generated/candidates.parquet")), WINDOW
        )
        if cfg.class3_easy_window_only
        else None
    )
    scored_rows = blend(
        fit_models(
            cfg, rows, features, columns, table, folder, relatives, easy_questions
        )
    )
    del features
    scored_rows.write_parquet(folder / "ranker" / "oof.parquet")
    reports = {}
    with pl.Config(tbl_rows=100, tbl_width_chars=120):
        for name in (*MODELS, "blend"):
            scored = score_questions(scored_rows, name, table)
            scored.write_parquet(folder / "ranker" / f"scored_{name}.parquet")
            report = summarize(scored)
            reports[name] = report.to_dicts()
            print(
                name,
                f"main {main_score(report, cfg.share_class1, cfg.share_class2):.4f}",
            )
            print(report)
        print(
            summarize(
                score_questions(scored_rows, "blend", table), ("box", "mode", "family")
            )
        )
        if cfg.generate_groups:
            report_generated(scored_rows, table, pool.height)
    (folder / "ranker" / "metrics.json").write_text(json.dumps(reports, indent=1))


def rerank(run: str, cfg: Config, folder: Path) -> None:
    """親の run の最後のリスト（束の行まで付け直した OOF。なければ ranker の OOF）を、記録の数で並べ直して測る。

    NOTE: 推論と package は find(run, "ranker") で親の重みを探すので、結果は ranker/ ではなく final/ に書く
    """
    table = read_questions(run, cfg)
    try:
        oof = find(run, "rescored/oof.parquet")
    except FileNotFoundError:
        oof = find(run, "ranker/oof.parquet")
    window = pl.read_parquet(
        find(run, "generated/candidates.parquet"),
        columns=["pool_index", "smiles", "group"],
    ).filter(pl.col("group") == WINDOW)
    movable = movable_rows(cfg, window, n_jobs=30)
    rows = reorder_by_records(pl.read_parquet(oof), movable, cfg.prior_weight)
    scored = score_questions(rows, "blend", table)
    (folder / "final").mkdir(exist_ok=True)
    movable.write_parquet(folder / "final" / "movable.parquet")
    rows.write_parquet(folder / "final" / "oof.parquet")
    scored.write_parquet(folder / "final" / "scored_blend.parquet")
    report = summarize(scored)
    print(f"main {main_score(report, cfg.share_class1, cfg.share_class2):.4f}")
    with pl.Config(tbl_rows=100, tbl_width_chars=120):
        print(report)
    (folder / "final" / "metrics.json").write_text(
        json.dumps({"blend": report.to_dicts()}, indent=1)
    )
