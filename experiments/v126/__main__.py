"""実験のコマンド。段の順は pool → spectra → questions → features → rank。"""

import time
from pathlib import Path

import typer

from .config import Config
from .runs import open_run, parse_overrides

app = typer.Typer(no_args_is_help=True)
OVERRIDES = {"allow_extra_args": True, "ignore_unknown_options": True}
RUN = typer.Option("main", help="run の名前")


def report(start: float) -> None:
    print(f"{time.time() - start:.0f} s", flush=True)


@app.command()
def pool() -> None:
    """候補の表を作る。"""
    from .pool import build_pool

    start = time.time()
    build_pool()
    report(start)


@app.command()
def spectra() -> None:
    """train の全部のスペクトルを掃除する。"""
    from .spectra import build_spectra

    start = time.time()
    build_spectra(Config())
    report(start)


@app.command(context_settings=OVERRIDES)
def questions(ctx: typer.Context, run: str = RUN) -> None:
    """CV の問いの表を作る。"""
    from .pool import read_pool
    from .questions import make_questions, summary

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = make_questions(cfg, read_pool())
    table.write_parquet(folder / "questions.parquet")
    print(summary(table))
    report(start)


@app.command(context_settings=OVERRIDES)
def features(ctx: typer.Context, run: str = RUN) -> None:
    """図鑑との類似度の表を作る。cfg.folds の問いだけを解く。"""
    from .features import build_library_features

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_library_features(run, cfg, folder)
    report(start)


@app.command()
def records() -> None:
    """候補の表の全部の構造の、PubChem の記録の数の表を作る。"""
    from .prior import build_records

    start = time.time()
    build_records()
    report(start)


@app.command()
def structures() -> None:
    """候補の構造のグラフと断片の配列を作る。"""
    from .structures import build_structures

    start = time.time()
    build_structures()
    report(start)


@app.command()
def ceiling() -> None:
    """全部のスペクトルの重なりの天井を作る。"""
    from .forward import build_ceiling
    from .pool import read_pool

    start = time.time()
    build_ceiling(Config(), read_pool())
    report(start)


@app.command(context_settings=OVERRIDES)
def forward(ctx: typer.Context, run: str = RUN) -> None:
    """順方向モデルを、cfg.folds の問いの分子を外して学ぶ。"""
    from .features import read_all_questions
    from .forward import train_forward
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = read_all_questions(run)
    for fold in cfg.folds:
        train_forward(cfg, table, read_pool(), folder, fold)
    report(start)


@app.command("forward-predict", context_settings=OVERRIDES)
def forward_predict(ctx: typer.Context, run: str = RUN) -> None:
    """問いのスペクトルと候補の全部の組の予測を保存する。"""
    from .features import base_questions, read_all_questions
    from .forward import predict_questions
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = base_questions(read_all_questions(run))
    for fold in cfg.folds:
        predict_questions(cfg, table, read_pool(), folder, fold)
    report(start)


@app.command("forward-features", context_settings=OVERRIDES)
def forward_features(ctx: typer.Context, run: str = RUN) -> None:
    """保存した予測と問いのスペクトルを比べて、特徴量の表を作り、1 列ずつの MRR を出す。"""
    import polars as pl

    from .compare import build_forward_features, report_forward
    from .features import base_questions, read_all_questions

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = base_questions(read_all_questions(run))
    parts = [build_forward_features(cfg, table, folder, fold) for fold in cfg.folds]
    rows = pl.concat(parts).sort("question", "pool_index")
    (folder / "features").mkdir(parents=True, exist_ok=True)
    rows.write_parquet(folder / "features" / "forward.parquet")
    report_forward(rows, table.filter(pl.col("fold").is_in(list(cfg.folds))))
    report(start)


@app.command("forward-ranks", context_settings=OVERRIDES)
def forward_ranks(ctx: typer.Context, run: str = RUN) -> None:
    """保存した予測から、スペクトルごとの候補の順位を合わせた列の表を作る。"""
    import polars as pl

    from .compare import build_rank_features
    from .features import read_all_questions

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = read_all_questions(run)
    parts = [build_rank_features(cfg, table, folder, fold) for fold in cfg.folds]
    (folder / "features").mkdir(parents=True, exist_ok=True)
    pl.concat(parts).sort("question", "pool_index").write_parquet(
        folder / "features" / "ranks.parquet"
    )
    report(start)


@app.command()
def morgan() -> None:
    """候補の構造の Morgan 指紋を作る。"""
    from .fingerprints import build_morgan

    start = time.time()
    build_morgan()
    report(start)


@app.command()
def fingerprints() -> None:
    """候補の構造の全部の種類の分子指紋を作る。"""
    from .fingerprints import build_fingerprints

    start = time.time()
    build_fingerprints()
    report(start)


@app.command("frigid-fingerprints")
def frigid_fingerprints() -> None:
    """候補の構造の、FRIGID の decoder が受ける 4,096 ビットの指紋を作る（train の構造は普通の形で）。"""
    from .fingerprints import build_frigid_fingerprints

    start = time.time()
    build_frigid_fingerprints()
    report(start)


@app.command("frigid-candidates", context_settings=OVERRIDES)
def frigid_candidates(
    ctx: typer.Context, questions: Path, outputs: str = "", run: str = RUN
) -> None:
    """CV で足す FRIGID の候補の表を run の frigid/ に書く。questions は行を残す問い（id の列を持つ FRIGID の入力）、outputs は FRIGID の出力（envs/frigid/generate.py の parquet）で、なければ空の表にして標本の問いの行だけ残す。"""
    import polars as pl

    from .frigid import write_frigid_candidates

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    write_frigid_candidates(
        pl.read_parquet(outputs) if outputs else None,
        pl.read_parquet(questions)["id"],
        cfg.frigid_top_n,
        folder / "frigid",
    )
    report(start)


@app.command("fp-train", context_settings=OVERRIDES)
def fp_train(ctx: typer.Context, run: str = RUN) -> None:
    """指紋予測を、cfg.folds の問いの分子を外して学ぶ。"""
    from .features import read_all_questions
    from .fpnet import train_fingerprint
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = read_all_questions(run)
    for fold in cfg.folds:
        train_fingerprint(cfg, table, read_pool(), folder, fold)
    report(start)


@app.command("extlib-build", context_settings=OVERRIDES)
def extlib_build(ctx: typer.Context, run: str = RUN) -> None:
    """外部図鑑の学習用の組の、掃除したスペクトルと構造の指紋を書く。"""
    from .extlib import build_extlib

    start = time.time()
    cfg, _ = open_run(run, parse_overrides(ctx.args))
    build_extlib(cfg)
    report(start)


@app.command("extlib-candidates")
def extlib_candidates() -> None:
    """候補に足す外部図鑑の構造の表と、断片の配列と指紋を書く。"""
    from .extlib import build_extlib_candidates

    start = time.time()
    build_extlib_candidates()
    report(start)


@app.command("extlib-library", context_settings=OVERRIDES)
def extlib_library(ctx: typer.Context, run: str = RUN) -> None:
    """図鑑に足す外部図鑑のスペクトルを、全部の組から掃除して書く。"""
    from .extlib import build_extlib_library

    start = time.time()
    cfg, _ = open_run(run, parse_overrides(ctx.args))
    build_extlib_library(cfg)
    report(start)


@app.command("extlib-rows", context_settings=OVERRIDES)
def extlib_rows(ctx: typer.Context, run: str = RUN) -> None:
    """fold の問いに外部図鑑の行を足し（extlib_candidates のとき）、学んだ ranker の OOF の分け方で点を付け直す。"""
    from .extlib_rows import rescore_with_extlib

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    rescore_with_extlib(run, cfg, folder)
    report(start)


@app.command("fp-lift", context_settings=OVERRIDES)
def fp_lift(ctx: typer.Context, run: str = RUN) -> None:
    """予測した指紋から、ビットの出やすさの prior を引いた列の表を作る。"""
    from .features import read_all_questions
    from .fpnet import build_lift_features
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_lift_features(cfg, read_all_questions(run), read_pool(), folder)
    report(start)


@app.command("fz-train", context_settings=OVERRIDES)
def fz_train(ctx: typer.Context, run: str = RUN) -> None:
    """2 つ目の指紋予測を、cfg.folds の問いの分子を外して学ぶ。"""
    from .features import read_all_questions
    from .fznet import train_fz
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = read_all_questions(run)
    for fold in cfg.folds:
        train_fz(cfg, table, read_pool(), folder, fold)
    report(start)


@app.command("fb-train", context_settings=OVERRIDES)
def fb_train(ctx: typer.Context, run: str = RUN) -> None:
    """0.1 Da の順方向モデルを、cfg.folds の問いの分子を外して学ぶ。"""
    from .binned import train_binned
    from .features import read_all_questions
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = read_all_questions(run)
    for fold in cfg.folds:
        train_binned(cfg, table, read_pool(), folder, fold)
    report(start)


@app.command("fb-extras", context_settings=OVERRIDES)
def fb_extras(ctx: typer.Context, run: str = RUN) -> None:
    """全部の問いの、作った候補を含む 0.1 Da の順方向モデルの列の表を作る。"""
    from .extras import build_generated_fb

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_fb(run, cfg, folder)
    report(start)


@app.command("xe-train", context_settings=OVERRIDES)
def xe_train(ctx: typer.Context, run: str = RUN) -> None:
    """異性体の cross-encoder を、cfg.folds の問いの分子を外して学ぶ。"""
    from .cross import train_cross
    from .features import read_all_questions
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    table = read_all_questions(run)
    for fold in cfg.folds:
        train_cross(run, cfg, table, read_pool(), folder, fold)
    report(start)


@app.command("xe-extras", context_settings=OVERRIDES)
def xe_extras(ctx: typer.Context, run: str = RUN) -> None:
    """全部の問いの、作った候補を含む異性体の cross-encoder の列の表を作る。"""
    from .extras import build_generated_xe
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_xe(run, cfg, folder, read_pool())
    report(start)


@app.command("mix-features", context_settings=OVERRIDES)
def mix_features(ctx: typer.Context, run: str = RUN) -> None:
    """親の run と cfg.feature_members の run の列の表と当たりの表を平均して、この run に置く。ct の表は平均した当たりから作る。"""
    from .mix import mix_features as mix
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    mix(run, cfg, folder, read_pool())
    report(start)


@app.command("gl-extras", context_settings=OVERRIDES)
def gl_extras(
    ctx: typer.Context,
    run: str = RUN,
    rows_from: str = "main/ff/gpw/fl/fx/fz/cm/fb/ct/e0126/xd/xl,main/ff/gpw/fl_s1/fx/fz/cm/fb/ct/e0126/xd/xl",
) -> None:
    """GLACIER の予測を作り、全部の問いの、作った候補を含む gl_* の列の表を作る。rows_from（, 区切り）の run の OOF の行の構造も予測する。"""
    from .extras import build_generated_gl
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_gl(run, cfg, folder, read_pool(), rows_from.split(","))
    report(start)


@app.command("fg-extras", context_settings=OVERRIDES)
def fg_extras(ctx: typer.Context, run: str = RUN) -> None:
    """全部の問いの、作った候補を含む官能基と抜けた重さの列の表を作る。"""
    from .extras import build_generated_fg
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_fg(run, cfg, folder, read_pool())
    report(start)


@app.command("ct-extras", context_settings=OVERRIDES)
def ct_extras(ctx: typer.Context, run: str = RUN) -> None:
    """全部の問いの、作った候補を含む contrast の列の表と、束の行の段で使う強いピークごとの当たりの表を作る。"""
    from .contrast import build_generated_ct
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_ct(run, cfg, folder, read_pool())
    report(start)


@app.command("fz-extras", context_settings=OVERRIDES)
def fz_extras(ctx: typer.Context, run: str = RUN) -> None:
    """全部の問いの、作った候補を含む 2 つ目の指紋予測の列の表を作る。"""
    from .extras import build_generated_fz

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_fz(run, cfg, folder)
    report(start)


@app.command(context_settings=OVERRIDES)
def analog(ctx: typer.Context, run: str = RUN) -> None:
    """類似構造の伝播の表を作る。cfg.folds の問いだけを解く。"""
    from .analog import build_analog_features

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_analog_features(run, cfg, folder)
    report(start)


@app.command(context_settings=OVERRIDES)
def relatives(ctx: typer.Context, run: str = RUN) -> None:
    """問いの正解に一番近い図鑑の構造の Tanimoto の表を作る。cfg.folds の問いだけを解く。"""
    from .relatives import build_relatives

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_relatives(run, cfg, folder)
    report(start)


@app.command(context_settings=OVERRIDES)
def fragments(ctx: typer.Context, run: str = RUN) -> None:
    """断片で説明できる割合の表を作る。cfg.folds の問いだけを解く。"""
    from .features import read_all_questions
    from .forward import build_fragment_features
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_fragment_features(cfg, read_all_questions(run), read_pool(), folder)
    report(start)


@app.command(context_settings=OVERRIDES)
def generate(ctx: typer.Context, run: str = RUN) -> None:
    """作った候補の表と断片の配列、class3 を足した問いの表を作る。"""
    from .generate import build_generated
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated(run, cfg, folder, read_pool())
    report(start)


@app.command("two-only", context_settings=OVERRIDES)
def two_only(ctx: typer.Context, run: str = RUN) -> None:
    """class3 の見え方で 2 回の書き換えの側からしか見えない土台の群の行を、作る段の run に書く。"""
    from .generate import write_two_only

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    write_two_only(cfg, folder)
    report(start)


@app.command("generate-predict", context_settings=OVERRIDES)
def generate_predict(ctx: typer.Context, run: str = RUN) -> None:
    """作った候補と問いのスペクトルの全部の組の予測を保存する。"""
    from .generate import predict_generated
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    predict_generated(run, cfg, folder, read_pool())
    report(start)


@app.command("generate-features", context_settings=OVERRIDES)
def generate_features(ctx: typer.Context, run: str = RUN) -> None:
    """保存した予測と問いのスペクトルを比べて、作った候補の特徴量の表を作る。"""
    from .generate import build_generated_features
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_features(run, cfg, folder, read_pool())
    report(start)


@app.command("generate-extras", context_settings=OVERRIDES)
def generate_extras(ctx: typer.Context, run: str = RUN) -> None:
    """全部の問いの、作った候補を含む類似構造と指紋予測の列の表を作る。"""
    from .extras import build_generated_extras
    from .pool import read_pool

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    build_generated_extras(run, cfg, folder, read_pool())
    report(start)


@app.command("library-only", context_settings=OVERRIDES)
def library_only(ctx: typer.Context, run: str = RUN) -> None:
    """train の構造だけを図鑑との類似度の順に並べたリスト（probe と同じ作り）を CV で測る。"""
    from .features import evaluate_library_only

    start = time.time()
    cfg, _ = open_run(run, parse_overrides(ctx.args))
    evaluate_library_only(run, cfg)
    report(start)


@app.command(context_settings=OVERRIDES)
def rank(ctx: typer.Context, run: str = RUN) -> None:
    """並べ替えのモデルを学び、問いの分子を見ていないモデルの点で測る。"""
    from .ranker import rank as run_rank

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    run_rank(run, cfg, folder)
    report(start)


@app.command(context_settings=OVERRIDES)
def rerank(ctx: typer.Context, run: str = RUN) -> None:
    """親の run の最後のリストを PubChem の記録の数で並べ直し、同じ問いで測る。"""
    from .ranker import rerank as run_rerank

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    run_rerank(run, cfg, folder)
    report(start)


@app.command(context_settings=OVERRIDES)
def compare(ctx: typer.Context, a: str, b: str) -> None:
    """2 つの run の同じ問いでの差を出す。"""
    from .evaluate import compare_runs

    compare_runs(a, b, ctx.args[0] if ctx.args else "blend")


@app.command(context_settings=OVERRIDES)
def infer(ctx: typer.Context, run: str = "") -> None:
    """テストを解いて提出のファイルを書く。run を指定しなければ、詰めた設定（artifacts/config.json）を読む。"""
    from .infer import infer as run_infer

    start = time.time()
    cfg, folder = open_run(run, parse_overrides(ctx.args))
    run_infer(cfg, run, folder)
    report(start)


@app.command()
def package(
    stage: Path, run: str = typer.Option("main/probe", help="詰める run")
) -> None:
    """Kaggle に上げる中身を stage に置く。"""
    from .infer import package as run_package

    run_package(stage, run)


if __name__ == "__main__":
    app()
