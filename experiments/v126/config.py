"""パスと設定。"""

import os
from dataclasses import dataclass
from pathlib import Path

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
VERSION = Path(__file__).parent.name
ARTIFACTS = Path(__file__).parent / "artifacts"
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
# NOTE: Kaggle は最上位のフォルダが 1 つだけの Model を平らに展開して名前を消すので、提出では実験のフォルダと cache を並べる
CACHE = Path(__file__).parents[1] / "cache" if ON_KAGGLE else ARTIFACTS / "cache"
# NOTE: 構造とスペクトルの配列は合わせて 3.5 GB あり上げ直しに時間がかかるので、Kaggle では実験と別の Model（表）に平らに置き、ファイル名で探す
STRUCTURES = (
    next(Path("/kaggle/input").rglob("members_offsets.npy")).parent
    if ON_KAGGLE
    else CACHE / "structures"
)
SPECTRA = STRUCTURES if ON_KAGGLE else CACHE


def input_dir() -> Path:
    if not ON_KAGGLE:
        return Path("data/input") / COMPETITION
    # NOTE: 競技データの置き場所は notebook によって新旧 2 通りある
    candidates = [
        Path("/kaggle/input/competitions") / COMPETITION,
        Path("/kaggle/input") / COMPETITION,
    ]
    return next(path for path in candidates if path.exists())


def train_path() -> Path:
    return input_dir() / "train.parquet"


def test_path() -> Path:
    return input_dir() / "test.parquet"


def submission_path() -> Path:
    return Path("/kaggle/working/submission.csv")


def pubchem_seeds_path() -> Path:
    # NOTE: Kaggle では実験と別の Model（表）に置くので、ファイル名で探す
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("smiles_bytes.npy")).parent
    return Path("data/working/pubchem_seeds_v1")


def records_path() -> Path:
    # NOTE: Kaggle では実験と別の Model（表）に置くので、ファイル名で探す
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("key14.npy")).parent
    return Path("data/working/records_v1")


def seed_records_path() -> Path:
    # NOTE: Kaggle では実験と別の Model（表）に置くので、ファイル名で探す
    if ON_KAGGLE:
        return next(Path("/kaggle/input").rglob("seed_sid.npy")).parent
    return Path("data/working/seed_records_v1")


COCONUT_CSV = Path("data/external/coconut/coconut_csv_lite-10-2026.csv")
LITE_CSV = Path("data/external/pubchemlite/PubChemLite_CCSbase_20260925.csv")


# 作った候補の行にも問いごとに作る特徴量の表
# 異性体の cross-encoder の列の名前。2 つのモデルを並べて ranker に渡せるよう、名前を 2 つ持つ
CROSS_NAMES = ("xe", "xt")
EXTRA_FEATURES = ("analog", "fl", "fz", "fb", "fg", "ct", "gl", *CROSS_NAMES)


@dataclass(frozen=True)
class Config:
    seed: int = 0
    # 問いの作り
    n_folds: int = 5
    max_error_ppm: float = 5.0
    min_peaks: int = 6
    near_coconut: float = 0.5
    # 実験で解く fold。提出のときは全部にする
    folds: tuple[int, ...] = (0,)
    # スペクトルの掃除
    top_k: int = 128
    min_intensity: float = 0.01
    # 候補と図鑑の照合
    window_ppm: float = 10.0
    tolerance: float = 0.01
    precursor_margin: float = 1.6
    # 順方向モデル
    forward_dim: int = 256
    forward_layers: int = 4
    forward_blocks: int = 2
    # 同じ組（構造と測定条件）の断片どうしの注意の層の数。0 なら使わない
    forward_attention_layers: int = 0
    # 構造ごとに、全部の原子の断片（切らない分子そのもの）を 1 つ足すか
    forward_intact: bool = False
    forward_dropout: float = 0.1
    forward_steps: int = 20_000
    forward_batch_size: int = 1024
    forward_learning_rate: float = 0.001
    forward_weight_decay: float = 0.01
    forward_warmup: int = 1000
    forward_max_error_ppm: float = 20.0
    forward_min_peaks: int = 3
    forward_top_k: int = 128
    # 学習に使うスペクトルの重なりの天井の下限。0 なら全部使う
    forward_min_ceiling: float = 0.0
    # 学習のスペクトルを引く群の割合。COCONUT に載る分子、そのほかの図鑑、enveda-180 の順。空なら全部から一様に引く
    forward_group_shares: tuple[float, ...] = ()
    # 異性体を負例にする項。重みが 0 なら使わない
    forward_contrast_weight: float = 0.0
    forward_contrast_batch: int = 256
    forward_contrast_k: int = 4
    forward_contrast_temperature: float = 0.05
    # 負例を引く先。pool は候補の表の全部、train は学習のスペクトルがある構造だけ
    forward_contrast_source: str = "pool"
    # 続きから学ぶ run の名前。空なら最初から学ぶ
    forward_init: str = ""
    # 順方向モデルの 1 回の計算に入れる断片の数の上限
    forward_batch_fragments: int = 300_000
    # 指紋予測。種類は fingerprints.py の名前で、並べた順に 1 つのモデルで予測する
    fp_kinds: tuple[str, ...] = ("morgan",)
    fp_dim: int = 1024
    fp_blocks: int = 3
    fp_dropout: float = 0.1
    fp_steps: int = 30_000
    fp_batch_size: int = 1024
    fp_learning_rate: float = 0.001
    fp_weight_decay: float = 0.01
    fp_warmup: int = 1000
    # 指紋予測の学習に足す外部図鑑。"" なら足さず、"extlib" なら takumuhata の束の学習用の組を足す
    fp_extra: str = ""
    # 学習の束のうち外部図鑑から引く割合。0 なら train と区別せず一様に引く
    fp_extra_share: float = 0.0
    # 推論で、作った候補のあとに外部図鑑の構造（train にも候補の表にもない構造）を候補の表の行と同じ扱いで足す
    extlib_candidates: bool = False
    # 外部図鑑の、train にない構造のスペクトルを図鑑に足す。候補の表の行と外部図鑑の行の図鑑の列に入る
    extlib_library: bool = False
    # 読むためだけの形。class2 の問いで、正解の構造（train の構造）の外部図鑑のスペクトルも図鑑に残す。テストの分子が train になく外部図鑑にあるときにあたる
    extlib_answer_spectra: bool = False
    # FRIGID の作った構造を、ranker を学び直さずに候補の行として足す（frigid.py）。テストでは 1 回目の提出を書いたあとに FRIGID を回して足し、点を付け直す
    frigid_rows: bool = False
    # FRIGID の行の印。"" なら束の行と同じく 0、"generated" なら作った候補の印を立てる
    frigid_marker: str = ""
    # 問いごとに足す FRIGID の構造の数の上限（入力の指紋との類似の順）
    frigid_top_n: int = 10
    # テストで FRIGID を新しい問いに回さなくなる時刻（推論を始めてからの時間）。隠れた再実行と、それ以外（見える run と手元）
    frigid_hours: float = 7.0
    frigid_visible_hours: float = 0.5
    # FRIGID の 1 位を、門を通ったときだけ並びの frigid_insert_slot 位に差し込む（0 なら差し込まない。frigid_rows より先に見る）。門は、1 回目の 1 位の点が frigid_insert_top より低く（この問いだけ FRIGID を回す）、FRIGID の 1 位の入力の指紋との類似が frigid_insert_similarity 以上
    frigid_insert_slot: int = 0
    frigid_insert_similarity: float = 0.7
    frigid_insert_top: float = 3.22
    # GLACIER の予測スペクトルとの似方の列（glacier.py の gl_*）。CV では、正解の MassSpecGym の分割（漏れの表の msg_fold）が glacier_mask に入る問いの列を null にする（GLACIER が正解を学習で見たため）
    glacier_checkpoint: str = "data/external/glacier-mist/glacier_msg.ckpt"
    glacier_mask: tuple[str, ...] = ("train",)
    # 予測を分けて並べて回すプロセスの数
    glacier_shards: int = 3
    # 2 つ目の指紋予測（fznet.py）。ピークを 1 本ずつ読む Transformer を、train の構造の偽候補との対照学習で学ぶ
    fz_dim: int = 256
    fz_layers: int = 4
    fz_heads: int = 8
    fz_blocks: int = 2
    fz_dropout: float = 0.1
    fz_peaks: int = 64
    fz_steps: int = 20_000
    fz_batch_size: int = 1024
    fz_learning_rate: float = 0.001
    fz_weight_decay: float = 0.01
    fz_warmup: int = 1000
    fz_eval_every: int = 1000
    fz_negatives: int = 63
    # 偽候補を引く範囲。質量の順に並べた train の構造の、正解の前後この数まで
    fz_negative_span: int = 128
    fz_bce_weight: float = 0.01
    fz_peak_dropout: float = 0.3
    fz_intensity_jitter: float = 0.25
    fz_mz_jitter_ppm: float = 5.0
    # 同じ構造の学習スペクトルを足して 2〜fz_merge_max 本にし、埋め込みを平均する確率
    fz_merge_prob: float = 0.6
    fz_merge_max: int = 4
    # 0.1 Da 刻みの順方向モデル（binned.py）。候補の Morgan 指紋と測定条件から m/z と抜けの強度を出す
    fb_dim: int = 1024
    fb_blocks: int = 3
    fb_dropout: float = 0.1
    fb_steps: int = 20_000
    fb_batch_size: int = 1024
    fb_learning_rate: float = 0.001
    fb_weight_decay: float = 0.01
    fb_warmup: int = 1000
    fb_eval_every: int = 2000
    # 作った候補。問いごとに残す数は群ごとに決める
    generate_keep: int = 100
    generate_keep_addition: int = 20
    generate_keep_pubchem: int = 25
    # pubchem 群で、書き換えの窓ごとに種にする行の数
    generate_pubchem_seeds: int = 50
    generate_keep_window: int = 25
    # window 群で、問いの質量の窓から選ぶ行の数
    generate_window_rows: int = 100
    # window 群で、問いの質量の窓から記録（SID と PMID）の多い順に足す行の数。0 なら足さない
    generate_window_popular: int = 0
    # window 群の行を選ぶ点に足す f·z のモデルを持つ run の名前。指紋予測の点と f·z の点を、窓の中でそれぞれ z にして足す。空なら指紋予測の点だけ
    generate_window_fz: str = ""
    # 指紋予測と f·z の点を合わせた広い絞りの行の数。0 でなければ、window 群の行は指紋予測の点だけで選んだまま、広い絞りの行を別に数えて上位 generate_keep_wide 個だけ足す
    generate_window_wide: int = 0
    generate_keep_wide: int = 0
    # two 群（候補の表の構造に core の書き換えを 2 回当てた構造）で、2 回目を当てる途中の構造の数（指紋予測の点の上位）。問いごとに残す数は generate_keep_two
    generate_two_step: int = 0
    generate_keep_two: int = 0
    # 残した構造を使い回す run の名前。この run の群は作らない。推論では使わない
    generate_reuse: str = ""
    # 動作を確かめるときに作る分子の数。0 なら全部
    generate_limit: int = 0
    # class3 で、正解と似ているとみなして窓から外す Tanimoto の下限
    near_answer: float = 0.7
    # 並べ替え
    features: tuple[str, ...] = ("library",)
    # ranker に渡す作った候補の群。空なら渡さない
    generate_groups: tuple[str, ...] = ()
    # 作った候補の印（generated の列）を ranker に渡すか
    generated_marker: bool = True
    # PubChem の種の行の印（generated_pubchem の列）を ranker に渡すか
    pubchem_marker: bool = False
    # 窓の行の印（generated_window の列）を ranker に渡すか
    window_marker: bool = False
    # 2 回の書き換えの行の印（generated_two の列）を ranker に渡すか
    two_marker: bool = False
    # 文脈の列（問いの中の z、順位、差）を、2 回の書き換えの行を除いた行を基準に計算するか
    context_skip_two: bool = False
    train_boxes: tuple[str, ...] = ("np", "lib", "one")
    # テストのクラス 1 とクラス 2 の割合。学習の問いの重みと主の数字に使う（probe の LB 0.141 と、README の逆算）
    share_class1: float = 0.17
    share_class2: float = 0.34
    # 学習の class3 の問いの割合。主の数字には入れない。0 なら class3 の問いで学ばない
    share_class3: float = 0.0
    # 学習に使うクラス 3 役の問い。class3 は似た構造も外した問い、class3_easy は正解だけ外した問い
    class3_train: str = "class3"
    # 学習の class3_easy の問いの割合。正解が PubChem にだけある問いの役で、テストでの割合の見立てで決める。0 なら学ばない
    share_class3_easy: float = 0.0
    # 学習の class3_easy を、正解が窓の行（window 群）の問いだけにするか
    class3_easy_window_only: bool = False
    np_share: float = 0.05
    # class2 の学習の重みをそろえる先の、正解に一番近い図鑑の構造の Tanimoto の区間の割合（relatives.py の EDGES で分ける）。空なら変えない
    relative_shares: tuple[float, ...] = ()
    rank_folds: int = 5
    rank_rounds: int = 2000
    rank_early_stopping: int = 100
    rank_learning_rate: float = 0.05
    rank_max_depth: int = 6
    rank_min_child_weight: float = 1.0
    rank_subsample: float = 0.8
    rank_colsample: float = 0.8
    listwise_dim: int = 128
    listwise_layers: int = 2
    listwise_heads: int = 4
    listwise_dropout: float = 0.1
    listwise_learning_rate: float = 0.001
    listwise_epochs: int = 20
    listwise_patience: int = 3
    # 異性体の cross-encoder（cross.py）。断片の側は順方向モデルと同じ大きさで、cross_warm_start なら親の run の順方向モデルの重みから始める
    cross_layers: int = 2
    # この run で学ぶ cross-encoder の名前（CROSS_NAMES のどれか）。重みの置き場所と列の名前の頭になる
    cross_name: str = "xe"
    # 列の表を平均する相手の run（mix.py）。この run の親の表と、ここに並べた run の表を平均する
    feature_members: tuple[str, ...] = ()
    cross_warm_start: bool = True
    # 問い 1 つあたりの偽候補。正解に指紋が近い順の cross_hard 個と、同じ窓から無作為に引く cross_random 個
    cross_hard: int = 10
    cross_random: int = 5
    # 偽候補を引く先。pool は候補の表の全部、train は学習のスペクトルがある構造だけ
    cross_decoys: str = "pool"
    # 学習から外すもの。molecules は fold の問いの分子のスペクトルを全部、queries は問いのスペクトルだけ（テストの class1 のように、正解の分子をほかのスペクトルで見たモデルの読みに使う）
    cross_hidden: str = "molecules"
    cross_steps: int = 10_000
    cross_batch_size: int = 48
    cross_learning_rate: float = 0.0003
    # 最後の並べ替えで、上位の行の点の z に足す PubChem の記録の数（ln(1+SID) + ln(1+PMID)）の重み。記録がある候補の表の行と窓の行だけを、その席の中で並べ直す。0 なら足さない
    prior_weight: float = 0.0
    # 記録の数に、カタログ（COCONUT の AnalytiCon の collection）に載る構造の分を足すか
    prior_catalogue: bool = False
    # 提出の中身。空なら並べ替えの結果。train は train の構造だけを図鑑との類似度で並べた probe
    probe: str = ""
    probe_score: str = "lib_mean"
