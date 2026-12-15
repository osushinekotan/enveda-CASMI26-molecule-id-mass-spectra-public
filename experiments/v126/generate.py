"""作った候補。問いの質量から書き換え 1 回分ずらした窓の既知の構造を種にして新しい構造を作り、順方向モデルの重なりで絞る。

分子ごとに 1 回だけ作り、問いの種類ごとに使う候補を変える。
- class1、class2: 正解は候補の表にあるので、正解と同じ構造は使わない。順位は rank_all。
- class3_easy: 正解を候補の表から外したとみなす。順位は rank_easy。
- class3: さらに、正解と似た構造（Tanimoto が near_answer 以上）を窓から外し、それだけから作られた候補も使わない。順位は rank_far。
2 回の書き換えの群は、途中の構造を点の上位に絞るので、問いの種類ごとに作られる行が変わる。行ごとに、どの種類の問いに見せるかを持つ（two_step_products）。

pubchem 群は、候補の表にない PubChem の化合物を種にして、core の書き換えを当てる。窓が候補の表の約 100 倍あるので、指紋予測の点で窓ごとに上位の行だけを種にする。
window 群は、問いの質量の窓にある PubChem の行そのものを候補にする。
"""

import multiprocessing as mp
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from itertools import chain
from multiprocessing.pool import Pool
from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from .chem import canonical_tautomer, describe, flat_mol, plain_key
from .compare import compare_questions
from .config import ARTIFACTS, Config
from .features import read_questions
from .forward import (
    ForwardModel,
    Prepared,
    load_forward,
    load_training,
    mean_overlaps,
    predict_pairs,
    question_pairs,
    target_peaks,
)
from .fznet import load_fz, make_source, merged_reader
from .pubchem import (
    SeedRecords,
    SeedTable,
    Window,
    fused_sum,
    pick_rows,
    popularity_of,
    read_seed_records,
    read_seed_table,
    read_window,
    similarity_to,
    smiles_of,
    weighted_sum,
)
from .questions import stable_hash
from .rewrites import GROUPS, Edit, apply_edit
from .runs import find, read_config
from .spectra import read_meta, read_peaks
from .structures import (
    Structures,
    describe_structure,
    join_structures,
    load_structures,
    make_structures,
    write_structures,
)

PUBCHEM = "pubchem"
PUBCHEM_MARKER = "generated_pubchem"
WINDOW = "window"
WINDOW_MARKER = "generated_window"
# NOTE: 広い絞りの行は、絞るまでは別の群で数え、残したあとは窓の行にする（keep_candidates）。窓の行ごと選び直すと、今の行の 4 割が点の高い外れに入れ替わって、届いていた正解の順位が下がった（v113）
WIDE = "wide"
TWO = "two"
TWO_MARKER = "generated_two"
GROUP_NAMES = (*GROUPS, PUBCHEM, WINDOW, WIDE, TWO)
RANK_OF_MODE = {
    "class1": "rank_all",
    "class2": "rank_all",
    "class3": "rank_far",
    "class3_easy": "rank_easy",
}
# NOTE: 採点のキーの計算（1 構造 22 ms）は絞ったあとに行うので、候補の表と重なる分を見越して多めに残す
OVER_SELECT = 1.5
# 分子をこの数ずつ解いて途中の結果を書く。GPU より RDKit が速いと結果が本体のメモリにたまるので、ためる数の上限にもなる
SLICE = 256
PICKS = {
    "molecule": pl.Int64,
    "smiles": pl.String,
    "group": pl.String,
    "score": pl.Float64,
    "far": pl.Boolean,
    # class1 と class2 の問い（正解が候補の表にある）、class3_easy の問い（正解が候補の表にない）に見せる行か。2 回の書き換えの群のほかは、どちらも真
    "in_all": pl.Boolean,
    "in_easy": pl.Boolean,
}
_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

_smiles: np.ndarray
_keys: np.ndarray
_mass: np.ndarray
_window_ppm: float
_near: float
_edits: list[tuple[int, Edit]]
_seeds: SeedTable | None
_seed_count: int
_window_count: int
_records: SeedRecords | None
_popular_count: int
_wide_count: int
_two_count: int


def uses_seed_table(groups: Sequence[str]) -> bool:
    """PubChem の種の表を使う群があるか。"""
    return PUBCHEM in groups or WINDOW in groups


def uses_delta(groups: Sequence[str]) -> bool:
    """問いの指紋予測の logit を使う群があるか。"""
    return uses_seed_table(groups) or TWO in groups


def _share(
    pool: pl.DataFrame, cfg: Config, groups: tuple[str, ...] = tuple(GROUPS)
) -> None:
    global _smiles, _keys, _mass, _window_ppm, _near, _edits, _seeds, _seed_count
    global _window_count, _records, _popular_count, _wide_count, _two_count
    _smiles = pool["smiles"].to_numpy()
    _keys = pool["key"].to_numpy()
    _mass = pool["mass"].to_numpy()
    _window_ppm = cfg.window_ppm
    _near = cfg.near_answer
    _edits = [
        (index, edit)
        for index, name in enumerate(GROUP_NAMES)
        if name in groups
        for edit in GROUPS.get(name, ())
    ]
    _seeds = read_seed_table() if uses_seed_table(groups) else None
    _seed_count = cfg.generate_pubchem_seeds if PUBCHEM in groups else 0
    _window_count = cfg.generate_window_rows if WINDOW in groups else 0
    _popular_count = cfg.generate_window_popular if WINDOW in groups else 0
    _wide_count = cfg.generate_window_wide if WINDOW in groups else 0
    _two_count = cfg.generate_two_step if TWO in groups else 0
    _records = read_seed_records() if _popular_count else None
    # NOTE: 記録の表と種の表は別々に置くので、行でそろっていることをここで確かめる
    assert _records is None or (
        _seeds is not None and len(_records.sid) == len(_seeds.mass)
    )


def open_workers(pool: pl.DataFrame, cfg: Config, groups: tuple[str, ...]) -> Pool:
    """書き換えを当てるプロセスを開く。

    NOTE: CUDA を使う前に fork して、子は RDKit と numpy だけを使う
    """
    _share(pool, cfg, groups)
    return mp.get_context("fork").Pool(len(os.sched_getaffinity(0)))


def closeness_to(answer_mol: Chem.Mol | None) -> Callable[[Chem.Mol], float]:
    """互変異性体を直した構造と正解の Tanimoto を返す関数。正解がなければ 0 を返す。"""
    if answer_mol is None:
        return lambda _: 0.0
    answer_fp = _generator.GetFingerprint(canonical_tautomer(answer_mol))
    return lambda mol: DataStructs.TanimotoSimilarity(
        _generator.GetFingerprint(mol), answer_fp
    )


def pick_seed_rows(
    window: Window,
    scores: np.ndarray,
    count: int,
    known: set[str],
    answer_mol: Chem.Mol | None,
) -> np.ndarray:
    """窓の行のうち、行ごとの点 scores の上位 count 行。

    class3 のために、全部の行の上位と、正解と似ていない行の上位を両方取る。正解がなければ（テスト）全部の行の上位だけ。
    """
    assert _seeds is not None
    rows = pick_rows(_seeds, window, scores, count, known)
    if answer_mol is None:
        return rows
    closeness = closeness_to(answer_mol)
    answer_on = _generator.GetFingerprintAsNumPy(answer_mol).astype(np.float64)
    far_rows = pick_rows(
        _seeds,
        window,
        scores,
        count,
        known,
        similarity_to(window, answer_on) < _near,
        lambda mol: closeness(canonical_tautomer(mol)) < _near,
    )
    return np.union1d(rows, far_rows)


def window_structures(
    mass: float,
    delta: np.ndarray,
    answer_mol: Chem.Mol | None,
    known: set[str],
    extra: np.ndarray | None = None,
) -> list[tuple[str, tuple[int, float]]]:
    """問いの質量の窓の PubChem の行を候補にした構造と、その（群、正解との Tanimoto）。known のキーの構造は使わない。広い絞りの行は別の群で、窓の行と同じ構造も入る。

    NOTE: 候補の表の SMILES は互変異性体を直してあるので、行も直した形で順方向と指紋の列を作る
    """
    assert _seeds is not None
    tolerance = mass * _window_ppm * 1e-6
    lo, hi = np.searchsorted(_seeds.mass, [mass - tolerance, mass + tolerance])
    if hi <= lo:
        return []
    closeness = closeness_to(answer_mol)
    window = read_window(_seeds, int(lo), int(hi))
    # NOTE: extra（f·z の logit）があれば、指紋予測の点と窓の中で z にして足す。指紋予測の点だけだと、上位 200 行に正解が入る割合が 0.63〜0.90 で、足すと同じ行数で 0.04〜0.09 上がる（攻めの計画の 1 の数え上げ）
    fused = None if extra is None else fused_sum(window, delta, extra)
    scores = weighted_sum(window, delta) if fused is None or _wide_count else fused
    rows = pick_seed_rows(window, scores, _window_count, known, answer_mol)
    if _popular_count:
        # NOTE: 記録の多い行は、指紋予測の点と混ぜずに別の枠で足す。混ぜると、スペクトルに合う行の枠を記録の多い行が取る
        assert _records is not None
        popular = pick_seed_rows(
            window,
            popularity_of(_records, int(lo), int(hi)),
            _popular_count,
            known,
            answer_mol,
        )
        rows = np.union1d(rows, popular)
    picked = [(WINDOW, rows)]
    if _wide_count:
        assert fused is not None, "generate_window_wide には generate_window_fz が要る"
        picked.append(
            (WIDE, pick_seed_rows(window, fused, _wide_count, known, answer_mol))
        )
    out: list[tuple[str, tuple[int, float]]] = []
    for name, chosen in picked:
        group = GROUP_NAMES.index(name)
        found: dict[str, tuple[int, float]] = {}
        for text in smiles_of(_seeds, chosen):
            mol = flat_mol(text)
            if mol is None:
                continue
            fixed = canonical_tautomer(mol)
            found[Chem.MolToSmiles(fixed)] = (group, closeness(fixed))
        out += found.items()
    return out


def add_pubchem_products(
    raw: dict[str, tuple[int, float]],
    mass: float,
    delta: np.ndarray,
    answer_mol: Chem.Mol | None,
) -> None:
    """PubChem の種から作った構造を raw に足す。すでにある構造は群を変えない。delta は問いの指紋予測の、prior を引いた logit。

    NOTE: 親は互変異性体を直してから書き換えを当て、正解と比べる。行は直していないので、そのまま比べると近い親を遠く数える（同じ分子で Tanimoto 0.5〜0.7 ほどになる）。候補の表の種は直してあるので、そのまま使う
    """
    assert _seeds is not None
    group = GROUP_NAMES.index(PUBCHEM)
    tolerance = mass * _window_ppm * 1e-6
    closeness = closeness_to(answer_mol)
    for edit in GROUPS["core"]:
        low, high = mass - edit.mass - tolerance, mass - edit.mass + tolerance
        lo, hi = np.searchsorted(_seeds.mass, [low, high])
        if hi <= lo:
            continue
        window = read_window(_seeds, int(lo), int(hi))
        first, last = np.searchsorted(_mass, [low, high])
        known = {
            plain_key(mol)
            for mol in (flat_mol(_smiles[row]) for row in range(first, last))
            if mol is not None
        }
        rows = pick_seed_rows(
            window, weighted_sum(window, delta), _seed_count, known, answer_mol
        )
        for text in smiles_of(_seeds, rows):
            mol = flat_mol(text)
            if mol is None:
                continue
            parent = canonical_tautomer(mol)
            similarity = closeness(parent)
            try:
                for product in apply_edit(parent, edit):
                    made = raw.get(product)
                    raw[product] = (
                        (group, similarity)
                        if made is None
                        else (made[0], min(made[1], similarity))
                    )
            # NOTE: PubChem の行には、直した形で反応を当てると芳香環を解釈し直せない構造がわずかにある
            except (ValueError, RuntimeError):
                continue


def two_step_products(
    mass: float,
    delta: np.ndarray,
    answer: int | None,
    answer_fp: DataStructs.ExplicitBitVect | None,
) -> list[tuple[str, tuple[int, float, bool, bool]]]:
    """候補の表の構造に core の書き換えを 2 回当てた構造と、その（群、一番遠い親と正解の Tanimoto、class1 と class2 の問いに見せるか、class3_easy の問いに見せるか）。delta は問いの指紋予測の、prior を引いた logit。

    2 回目の書き換えごとに、1 回目でできた途中の構造（質量が「問いの質量 − 2 回目の質量」）を集め、指紋予測の点の上位 _two_count 個にだけ 2 回目を当てる。
    上位の取り方は、推論で起こる 3 つの場合に合わせて 3 つ持つ。正解が候補の表にある場合（class1、class2）は正解も親にした全部の途中の構造、正解が候補の表にない場合（class3_easy）は正解を親にしない全部の途中の構造、正解に似た親もない場合（class3）は遠い親のある途中の構造。
    1 回の書き換えで作れる構造は外す。ただし、1 回では正解に似た親からしか作れず、2 回なら遠い親から作れる構造は、class3 の問いのためにだけ残す。
    NOTE: 途中の構造を絞らずに 2 回目を当てると、1 分子で 3 万個ほどの途中の構造から数十万個の構造ができて、順方向モデルで点を付けられない
    NOTE: 2 回の質量の和が 0 の組（水酸基を付けて別の所から外す、など）では、親の窓が問いの窓と同じになり、正解も親になる。推論では正解を見分けられないので、正解が候補の表にあれば正解の異性体ができる。v115 は CV で正解を親から外していて、class1 と class2 の問いがこの行を一度も見なかった（写しだけ隠す形で下がった 22 分子のうち 20 分子は、この行が正解の上に入っていた）
    """
    tolerance = mass * _window_ppm * 1e-6
    edits = GROUPS["core"]

    def parents(shift: float) -> Iterator[tuple[Chem.Mol, float | None]]:
        """窓の親と、正解との Tanimoto。正解そのものは None。"""
        first = np.searchsorted(_mass, mass - shift - tolerance, side="left")
        last = np.searchsorted(_mass, mass - shift + tolerance, side="right")
        for seed in range(first, last):
            mol = flat_mol(_smiles[seed])
            if mol is None:
                continue
            if seed == answer:
                yield mol, None
            elif answer_fp is None:
                yield mol, 0.0
            else:
                yield (
                    mol,
                    DataStructs.TanimotoSimilarity(
                        _generator.GetFingerprint(mol), answer_fp
                    ),
                )

    one: dict[str, float] = {}
    for edit in edits:
        for mol, similarity in parents(edit.mass):
            if similarity is None:
                continue
            for text in apply_edit(mol, edit):
                one[text] = min(one.get(text, 1.0), similarity)
    # NOTE: 書き換えの順を入れ替えた組は同じ窓を引くので、窓ごとに組をまとめて、親を 1 回だけ読む
    pairs: dict[float, list[tuple[int, int]]] = {}
    for second, last_edit in enumerate(edits):
        for first, edit in enumerate(edits):
            pairs.setdefault(round(edit.mass + last_edit.mass, 5), []).append(
                (first, second)
            )
    # middle は正解のほかの親から作れる途中の構造と、その一番遠い親。own は正解を親にして作れる途中の構造
    middle: dict[tuple[str, int], float] = {}
    own: set[tuple[str, int]] = set()
    for shift, members in pairs.items():
        for mol, similarity in parents(shift):
            texts: dict[int, list[str]] = {}
            for first, second in members:
                if first not in texts:
                    texts[first] = list(set(apply_edit(mol, edits[first])))
                for text in texts[first]:
                    slot = (text, second)
                    if similarity is None:
                        own.add(slot)
                    else:
                        middle[slot] = min(middle.get(slot, 1.0), similarity)
    # NOTE: 途中の構造は 1 分子で 3 万個ほど（多い分子では数十万個）できる。分子の形のまま持つと 1 プロセスで 1 GB を超え、32 プロセスで本体のメモリを使い切るので、点だけを持つ
    scores: dict[str, float] = {}
    for text in {text for text, _ in chain(middle, own)}:
        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            on = list(_generator.GetFingerprint(mol).GetOnBits())
            scores[text] = float(delta[on].sum())
    order = sorted(
        (slot for slot in middle.keys() | own if slot[0] in scores),
        key=lambda slot: (-scores[slot[0]], slot),
    )
    others = [slot for slot in order if slot in middle]
    with_answer, without_answer = set(order[:_two_count]), set(others[:_two_count])
    far_parents: set[tuple[str, int]] = set()
    if answer_fp is not None:
        far_parents = set(
            [slot for slot in others if middle[slot] < _near][:_two_count]
        )
    # NOTE: 同じ鍵の表記が 2 つできたときは先に作ったほうが残る（make_products）。点の順に当てると、正解も親にした上位が先に来て、class1 と class2 に見せる行は推論（正解が候補の表にある場合）と表記まで同じになる。ほかの 2 つの見え方では、正解から作った表記が残ることがまれにある（60 分子で 13,572 行のうち 10 行）
    used = with_answer | without_answer | far_parents
    chosen = [slot for slot in order if slot in used]
    made: dict[str, tuple[float, bool, bool]] = {}
    for slot in chosen:
        text, second = slot
        for product in apply_edit(Chem.MolFromSmiles(text), edits[second]):
            similarity, in_all, in_easy = made.get(product, (1.0, False, False))
            made[product] = (
                min(similarity, middle.get(slot, 1.0)),
                in_all or slot in with_answer,
                in_easy or slot in without_answer,
            )
    group = GROUP_NAMES.index(TWO)
    rows = []
    for text, (similarity, in_all, in_easy) in made.items():
        if text not in one:
            rows.append((text, (group, similarity, in_all, in_easy)))
        elif similarity < _near <= one[text]:
            # NOTE: 1 回で作れる構造は、正解に似た親が見える問いでは 1 回の行として作られるので、2 回の行としては class3 の問いにだけ見せる
            rows.append((text, (group, similarity, False, False)))
    return rows


def make_products(
    job: tuple[int, float, int, int, int | None, np.ndarray | None, np.ndarray | None],
) -> dict:
    """1 分子の作った構造と断片の配列。answer が None なら（テスト）、正解との比較はしない。delta があれば PubChem の種も使う。

    NOTE: 種の窓は質量が書き換えの分だけずれているので、正解は種に入らない
    """
    rdBase.DisableLog("rdApp.*")
    start = time.time()
    question, mass, lo, hi, answer, delta, extra = job
    answer_mol = None if answer is None else flat_mol(_smiles[answer])
    answer_fp = None if answer_mol is None else _generator.GetFingerprint(answer_mol)
    answer_keys = (
        set() if answer_mol is None else {plain_key(answer_mol), _keys[answer]}
    )
    window_keys = set()
    for index in range(lo, hi):
        mol = None if index == answer else flat_mol(_smiles[index])
        if mol is not None:
            window_keys.add(plain_key(mol))
    tolerance = mass * _window_ppm * 1e-6
    raw: dict[str, tuple[int, float]] = {}
    for group, edit in _edits:
        first = np.searchsorted(_mass, mass - edit.mass - tolerance, side="left")
        last = np.searchsorted(_mass, mass - edit.mass + tolerance, side="right")
        for seed in range(first, last):
            mol = flat_mol(_smiles[seed])
            if mol is None:
                continue
            similarity = None
            for text in apply_edit(mol, edit):
                if similarity is None:
                    similarity = (
                        0.0
                        if answer_fp is None
                        else DataStructs.TanimotoSimilarity(
                            _generator.GetFingerprint(mol), answer_fp
                        )
                    )
                known = raw.get(text)
                # NOTE: 群をまたいで作れる構造は、残す数の多い先の群に入れる。似ているかは一番遠い親で決める
                raw[text] = (
                    (group, similarity)
                    if known is None
                    else (known[0], min(known[1], similarity))
                )
    if delta is not None and _seed_count:
        add_pubchem_products(raw, mass, delta, answer_mol)
    window_rows: list[tuple[str, tuple[int, float]]] = []
    if delta is not None and _window_count:
        window_rows = window_structures(mass, delta, answer_mol, window_keys, extra)
    two_rows: list[tuple[str, tuple[int, float, bool, bool]]] = []
    if delta is not None and _two_count:
        two_rows = two_step_products(mass, delta, answer, answer_fp)
    # NOTE: 窓の行と 2 回の書き換えの行は、1 回の書き換えの行と別に数えて、どちらを残すかは rank_candidates で決める。ここで 1 つにすると、重なりで絞る前に行が消え、使い回す run と全部作る推論で行が変わる
    position_of: dict[tuple[int, str], int] = {}
    apart = {GROUP_NAMES.index(name) for name in (WINDOW, WIDE, TWO)}
    smiles, groups, closest, is_answer, masses, parts = [], [], [], [], [], []
    in_all: list[bool] = []
    in_easy: list[bool] = []
    failed = 0
    for text, (group, similarity, *seen) in chain(raw.items(), window_rows, two_rows):
        for_all, for_easy = seen or (True, True)
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            continue
        key = plain_key(mol)
        if not key or key in window_keys:
            continue
        slot = (group if group in apart else -1, key)
        known = position_of.get(slot)
        if known is not None:
            closest[known] = min(closest[known], similarity)
            in_all[known] |= for_all
            in_easy[known] |= for_easy
            continue
        try:
            part = describe_structure(text)
        except (ValueError, RuntimeError, OverflowError):
            failed += 1
            continue
        position_of[slot] = len(smiles)
        smiles.append(text)
        groups.append(group)
        closest.append(similarity)
        in_all.append(for_all)
        in_easy.append(for_easy)
        is_answer.append(key in answer_keys)
        masses.append(rdMolDescriptors.CalcExactMolWt(mol))
        parts.append(part)
    return {
        "question": question,
        "smiles": smiles,
        "group": np.array(groups, dtype=np.int64),
        "far": np.array(closest) < _near,
        "in_all": np.array(in_all, dtype=bool),
        "in_easy": np.array(in_easy, dtype=bool),
        "is_answer": np.array(is_answer, dtype=bool),
        "mass": np.array(masses),
        "arrays": join_structures(parts) if parts else {},
        "failed": failed,
        "seconds": time.time() - start,
    }


def near_rows(job: tuple[str, int, int, int]) -> list[tuple[str, int]]:
    """1 分子の窓の中で、正解と似た構造の行。"""
    rdBase.DisableLog("rdApp.*")
    key, lo, hi, answer = job
    answer_mol = flat_mol(_smiles[answer])
    if answer_mol is None:
        return []
    answer_fp = _generator.GetFingerprint(answer_mol)
    out = []
    for index in range(lo, hi):
        mol = None if index == answer else flat_mol(_smiles[index])
        if (
            mol is not None
            and DataStructs.TanimotoSimilarity(
                _generator.GetFingerprint(mol), answer_fp
            )
            >= _near
        ):
            out.append((key, index))
    return out


def group_limits(cfg: Config) -> dict[str, int]:
    return {
        "core": cfg.generate_keep,
        "addition": cfg.generate_keep_addition,
        PUBCHEM: cfg.generate_keep_pubchem,
        WINDOW: cfg.generate_keep_window,
        WIDE: cfg.generate_keep_wide,
        TWO: cfg.generate_keep_two,
    }


def pick_top(
    scores: np.ndarray,
    groups: np.ndarray,
    is_answer: np.ndarray,
    far: np.ndarray,
    keep: dict[int, int],
    in_all: np.ndarray,
    in_easy: np.ndarray,
) -> np.ndarray:
    """問いの種類のどれかで残りうる構造の番号。群ごとに、class3_easy に見せる行、class1 と class2 に見せる行から正解を除いたもの、遠い親のあるものの上位を取る。"""
    chosen = []
    for group, count in keep.items():
        members = np.flatnonzero(groups == group)
        order = members[np.argsort(-scores[members], kind="stable")]
        chosen.append(order[in_easy[order]][:count])
        chosen.append(order[in_all[order] & ~is_answer[order]][:count])
        chosen.append(order[far[order]][:count])
    return np.unique(np.concatenate(chosen))


def product_stats(
    question: int,
    groups: np.ndarray,
    is_answer: np.ndarray,
    far: np.ndarray,
    scores: np.ndarray,
) -> dict:
    """1 分子の、作った構造の数と、絞る前の正解の順位（群の中）。正解は互変異性体を見分けていない。"""
    hits = np.flatnonzero(is_answer)
    rank = None
    if len(hits):
        hit = hits[np.argmax(scores[hits])]
        rank = int((scores[groups == groups[hit]] > scores[hit]).sum()) + 1
    return {
        "question": question,
        "products": len(groups),
        "made": len(hits) > 0,
        "made_far": bool(far[hits].any()),
        "answer_rank": rank,
    }


def pick_limits(cfg: Config, groups: tuple[str, ...]) -> dict[int, int]:
    limits = group_limits(cfg)
    out = {GROUP_NAMES.index(name): int(limits[name] * OVER_SELECT) for name in groups}
    if cfg.generate_window_wide and WINDOW in groups:
        # NOTE: 広い絞りの行は窓の行と重なる分が rank_candidates で落ちるので、ここでは窓の行と同じ数だけ残す
        out[GROUP_NAMES.index(WIDE)] = out[GROUP_NAMES.index(WINDOW)]
    return out


def delta_reader(
    logits: np.ndarray, saved_rows: np.ndarray, prior: np.ndarray
) -> Callable[[list[int]], np.ndarray]:
    """問いのスペクトルの行から、指紋予測の prior を引いた logit の平均を返す関数。logits は saved_rows の行の予測。"""

    def delta_of(rows: list[int]) -> np.ndarray:
        where = np.searchsorted(saved_rows, rows)
        return (np.asarray(logits[where]).astype(np.float64) - prior).mean(0)

    return delta_of


def make_jobs(
    molecules: pl.DataFrame,
    delta_of: Callable[[list[int]], np.ndarray] | None,
    extra_of: Callable[[list[int]], np.ndarray] | None = None,
) -> list[tuple]:
    """分子ごとの make_products の入力。extra_of は窓の行を選ぶ点に足す f·z の logit を返す関数。"""
    return [
        (
            question,
            mass,
            lo,
            hi,
            answer,
            delta_of(rows) if delta_of else None,
            extra_of(rows) if extra_of else None,
        )
        for question, mass, lo, hi, answer, rows in molecules.select(
            "question", "mass", "lo", "hi", "pool_index", "rows"
        ).iter_rows()
    ]


def pick_slice(
    cfg: Config,
    jobs: list[tuple],
    rows_of: dict[int, list[int]],
    model_of: dict[int, ForwardModel],
    data: Prepared,
    keep: dict[int, int],
    workers: Pool,
    device: str,
) -> tuple[list[pl.DataFrame], list[dict]]:
    """分子ごとに作った構造を重なりで絞り、残した構造の表と分子ごとの記録を返す。"""
    parts, stats = [], []
    for result in workers.imap_unordered(make_products, jobs):
        question = result["question"]
        scores = np.zeros(0)
        if result["smiles"]:
            scores = mean_overlaps(
                model_of[question],
                replace(
                    data,
                    structures=make_structures(
                        result["arrays"], result["mass"], device
                    ),
                ),
                np.array(rows_of[question]),
                cfg.tolerance,
                cfg.forward_batch_fragments,
                device,
            )
            picked = pick_top(
                scores,
                result["group"],
                result["is_answer"],
                result["far"],
                keep,
                result["in_all"],
                result["in_easy"],
            )
            parts.append(
                pl.DataFrame(
                    {
                        "molecule": np.full(len(picked), question),
                        "smiles": [result["smiles"][i] for i in picked],
                        "group": [GROUP_NAMES[result["group"][i]] for i in picked],
                        "score": scores[picked],
                        "far": result["far"][picked],
                        "in_all": result["in_all"][picked],
                        "in_easy": result["in_easy"][picked],
                    },
                    schema=PICKS,
                )
            )
        stats.append(
            product_stats(
                question, result["group"], result["is_answer"], result["far"], scores
            )
            | {"failed": result["failed"], "seconds": result["seconds"]}
        )
    return parts, stats


def score_products(
    cfg: Config,
    run: str,
    molecules: pl.DataFrame,
    workers: Pool,
    pool: pl.DataFrame,
    out: Path,
    device: str,
    groups: tuple[str, ...],
) -> pl.DataFrame:
    """分子ごとに群 groups の構造を作って重なりで絞る。途中で止まっても、書いた分はやり直さない。"""
    _, data = load_training(cfg, pool, device)
    models = {
        fold: load_forward(cfg, find(run, f"forward/fold{fold}/model.pt"), device)
        for fold in cfg.folds
    }
    keep = pick_limits(cfg, groups)
    delta_of = None
    if uses_delta(groups):
        saved = f"fp/fold{cfg.folds[0]}"
        delta_of = delta_reader(
            np.load(find(run, f"{saved}/logits.npy"), mmap_mode="r"),
            np.load(find(run, f"{saved}/rows.npy")),
            np.load(find(run, f"{saved}/prior.npy")).astype(np.float64),
        )
    rows_of = dict(molecules.select("question", "rows").iter_rows())
    model_of = {
        question: models[fold]
        for question, fold in molecules.select("question", "fold").iter_rows()
    }
    extra_of = None
    if cfg.generate_window_fz and WINDOW in groups:
        # NOTE: f·z のモデルは作る段より下流の run で学んでいるので、run の名前で指す。モデルの形もその run の設定で読む
        fz_cfg = read_config(ARTIFACTS / cfg.generate_window_fz / "config.json")
        meta = read_meta()
        extra_of = merged_reader(
            load_fz(
                fz_cfg,
                find(cfg.generate_window_fz, f"fz/fold{cfg.folds[0]}/model.pt"),
                device,
            ),
            make_source(
                fz_cfg,
                meta,
                target_peaks(
                    read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
                ),
                device,
            ),
            np.array(molecules["rows"].explode().to_list()),
            device,
        )
    jobs = make_jobs(molecules, delta_of, extra_of)
    folder = out / "picks"
    folder.mkdir(parents=True, exist_ok=True)
    (out / "stats").mkdir(exist_ok=True)
    begin = time.time()
    seconds, failed = [], 0
    for first in range(0, len(jobs), SLICE):
        path = folder / f"{first}.parquet"
        if path.exists():
            continue
        parts, stats = pick_slice(
            cfg,
            jobs[first : first + SLICE],
            rows_of,
            model_of,
            data,
            keep,
            workers,
            device,
        )
        seconds += [item["seconds"] for item in stats]
        failed += sum(item["failed"] for item in stats)
        pl.DataFrame(stats, infer_schema_length=None).write_parquet(
            out / "stats" / f"{first}.parquet"
        )
        pl.concat([pl.DataFrame(schema=PICKS), *parts]).write_parquet(path)
        print(
            f"{min(first + SLICE, len(jobs))}/{len(jobs)} {time.time() - begin:.0f} s, cpu per molecule {np.mean(seconds):.1f} s, failed {failed}, gpu {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
            flush=True,
        )
    return pl.read_parquet(folder / "*.parquet")


def describe_products(picks: pl.DataFrame, workers: Pool) -> pl.DataFrame:
    """残した構造の採点のキー、質量、分子式。"""
    texts = picks["smiles"].unique().sort().to_list()
    chunks = [texts[i : i + 500] for i in range(0, len(texts), 500)]
    rows = []
    for i, part in enumerate(workers.imap(describe, chunks)):
        rows.extend(part)
        if i % 100 == 0:
            print(f"keys {i}/{len(chunks)}", flush=True)
    return pl.DataFrame(
        rows, schema=["smiles", "key", "mass", "formula"], orient="row"
    ).drop_nulls("key")


def read_keys(picks: pl.DataFrame, workers: Pool, out: Path) -> pl.DataFrame:
    path = out / "keys.parquet"
    if path.exists():
        return pl.read_parquet(path)
    keys = describe_products(picks, workers)
    keys.write_parquet(path)
    return keys


def rank_candidates(
    picks: pl.DataFrame, answers: pl.DataFrame, known: pl.Series, keep_two: int = 0
) -> pl.DataFrame:
    """分子ごとに採点のキーで重複を除き、候補の表にある構造を落として、群の中の順位を付ける。

    picks は（molecule、smiles、group、score、far、in_all、in_easy、key、mass、formula）の列で、answers は（molecule、answer_key）の列。keep_two は 2 回の書き換えの群の上限（cfg.generate_keep_two）。
    正解だけは候補の表にあっても残す。class3 で正解の行になる。
    rank_all は class1 と class2 に見せる行（in_all）から正解を除いた順位、rank_easy は class3_easy に見せる行（in_easy）の順位、rank_far は遠い親のある構造の順位。見せない行の順位は空。

    NOTE: 同じ構造が窓の行と 1 回の書き換えの両方にあれば、書き換えの行を残す。印は候補ごとに立つので、窓の行を残すと、class3 の問いで書き換えから作れた正解にも印が立つ。class3 は PubChem に載らない役なので、窓の行の正解は使わない
    同じ構造が窓の行と広い絞りの行の両方にあれば、窓の行を残す。広い絞りの行は、窓の行にない構造だけを数える。
    NOTE: 同じ構造が 2 回の書き換えとほかの群の両方にあれば、ほかの群の行を残す。2 回の行を窓の行より先にすると、窓の行の正解が印を失い、2 回の群の上限から落ちる（残す数 50 で窓の正解 3,865 のうち 140 が移り、8 が消えた）。窓の行の遠い親の扱いも 2 回の行からは引き継がない。届いていた窓の正解を動かさない（v113）
    NOTE: 1 回では似た親からしか作れず、2 回なら遠い親から作れる構造は、class3 では 2 回の群の上限 keep_two に入るときだけ見せる。似た親のないテストでは 2 回の行としてしか作れず、2 回の群の上限を通る必要がある。上限と比べる順位は、遠い親が 2 回の側にしかない構造の中での 2 回の行の点の順位
    """
    by_group = ["molecule", "group"]
    is_window = pl.col("group").is_in([WINDOW, WIDE])
    is_two = pl.col("group") == TWO
    order = pl.col("group").replace_strict(
        {WINDOW: 1, WIDE: 2, TWO: 3}, default=0, return_dtype=pl.Int64
    )
    via_two = pl.col("far_two") & ~pl.col("far") & ~is_window
    for_all = pl.col("in_all") & ~pl.col("answer")
    return (
        picks.join(answers, on="molecule", how="left")
        .with_columns(
            (pl.col("key") == pl.col("answer_key")).fill_null(False).alias("answer")
        )
        .filter(pl.col("answer") | ~pl.col("key").is_in(known.implode()))
        .with_columns(pl.col("far") & ~(is_window & pl.col("answer")))
        .sort(
            "molecule",
            order,
            "score",
            "smiles",
            descending=[False, False, True, False],
        )
        .group_by("molecule", "key", maintain_order=True)
        .agg(
            pl.col(
                "answer_key", "smiles", "group", "score", "answer", "mass", "formula"
            ).first(),
            (pl.col("far") & ~is_two).any().alias("far"),
            (pl.col("far") & is_two).any().alias("far_two"),
            pl.col("score").filter(is_two).max().alias("score_two"),
            # NOTE: 2 回の群のほかの行はどの問いにも見せる行なので、同じ鍵にほかの群の行があれば（その行が残る）真になる
            pl.col("in_all", "in_easy").any(),
        )
        .with_columns(via_two.alias("via_two"))
        .sort("molecule", "score_two", "key", descending=[False, True, False])
        .with_columns(
            pl.col("far")
            | (
                pl.col("via_two")
                & (pl.col("via_two").cum_sum().over("molecule") <= keep_two)
            )
        )
        .drop("far_two", "score_two", "via_two")
        .sort(
            "molecule", "group", "score", "key", descending=[False, False, True, False]
        )
        .with_columns(
            pl.when(pl.col("in_easy"))
            .then(pl.col("in_easy").cum_sum().over(by_group))
            .alias("rank_easy"),
            pl.when(for_all).then(for_all.cum_sum().over(by_group)).alias("rank_all"),
            pl.when(pl.col("far"))
            .then(pl.col("far").cum_sum().over(by_group))
            .alias("rank_far"),
        )
        .drop("in_all", "in_easy")
    )


def keep_candidates(ranked: pl.DataFrame, cfg: Config, n_pool: int) -> pl.DataFrame:
    """問いの種類のどれかで上限に入る候補に、作った候補の中の番号 local と、候補の表の続きの番号 pool_index を付ける。広い絞りの行は、残したあと窓の行にする。

    NOTE: 広い絞りの行の順位は、上限を超えたら空にしてから群を窓の行に替える。add_generated は順位を群の上限と比べるので、空にしないと、ある種類の問いで残った行が、ほかの種類の問いでも窓の行の上限で通る
    """
    limit = pl.col("group").replace_strict(group_limits(cfg), return_dtype=pl.Int64)
    ranks = ("rank_easy", "rank_all", "rank_far")
    return (
        ranked.filter(pl.min_horizontal(ranks) <= limit)
        .with_columns(
            pl.when((pl.col("group") == WIDE) & (pl.col(name) > limit))
            .then(None)
            .otherwise(pl.col(name))
            .alias(name)
            for name in ranks
        )
        .with_columns(pl.col("group").replace(WIDE, WINDOW))
        .with_row_index("local")
        .with_columns(pl.col("local").cast(pl.Int64))
        .with_columns((pl.col("local") + n_pool).alias("pool_index"))
    )


def with_ranges(molecules: pl.DataFrame, candidates: pl.DataFrame) -> pl.DataFrame:
    """問いの表に、作った候補の中の番号の範囲 lo、hi を付ける。作った候補のない問いは落とす。"""
    ranges = candidates.group_by("molecule").agg(
        pl.col("local").min().alias("lo"), (pl.col("local").max() + 1).alias("hi")
    )
    return (
        molecules.drop("lo", "hi", strict=False)
        .join(ranges, left_on="question", right_on="molecule")
        .sort("question")
    )


def class3_rows(
    table: pl.DataFrame, candidates: pl.DataFrame, easy_share: int = 3
) -> pl.DataFrame:
    """class2 の問いから、正解を候補の表から外した問いを作って足す。

    番号は今の問いの後ろに足す。class1 と class2 の番号を変えないので、前の run と同じ問いで比べられる。
    pool_index は作った候補の中の正解で、なければ空。source は写す元の class2 の問い、window_answer はその正解の行。
    class3_easy は読むためだけの問いで、np の全部とほかの箱の一部で作る。
    """
    answers = candidates.filter("answer").select(
        pl.col("answer_key").alias("key"), pl.col("pool_index").alias("made_answer")
    )
    source = (
        table.filter(pl.col("mode") == "class2")
        .join(answers, on="key", how="left", maintain_order="left")
        .with_columns(
            pl.col("question").alias("source"),
            pl.col("pool_index").alias("window_answer"),
            pl.col("made_answer").alias("pool_index"),
        )
        .drop("made_answer")
    )
    easy = source.filter(
        (pl.col("box") == "np")
        | pl.col("key").map_elements(
            lambda key: stable_hash(f"{key}/easy") % easy_share == 0,
            return_dtype=pl.Boolean,
        )
    )
    added = pl.concat(
        [
            source.with_columns(pl.lit("class3").alias("mode")),
            easy.with_columns(pl.lit("class3_easy").alias("mode")),
        ]
    )
    added = added.with_columns(
        (pl.int_range(pl.len(), dtype=pl.Int64) + table["question"].max() + 1).alias(
            "question"
        )
    )
    return pl.concat([table, added], how="diagonal")


def build_generated(
    run: str,
    cfg: Config,
    folder: Path,
    pool: pl.DataFrame,
    device: str = "cuda",
) -> None:
    """分子ごとに候補を作って絞り、作った候補の表と断片の配列、class3 を足した問いの表を書く。"""
    if (folder / "questions.parquet").exists():
        raise FileExistsError(f"run {run} の問いの表はもうある。新しい run を作る")
    table = read_questions(run, cfg)
    molecules = table.group_by("key", maintain_order=True).agg(
        pl.col("question", "rows", "mass", "lo", "hi", "pool_index", "fold").first()
    )
    if cfg.generate_limit:
        molecules = molecules.sample(cfg.generate_limit, seed=cfg.seed)
    print(f"molecules {molecules.height}", flush=True)
    out = folder / "generated"
    out.mkdir(parents=True, exist_ok=True)
    groups = cfg.generate_groups or tuple(GROUPS)
    reused = (
        read_config(ARTIFACTS / cfg.generate_reuse / "config.json").generate_groups
        if cfg.generate_reuse
        else ()
    )
    fresh = tuple(name for name in groups if name not in reused)
    workers = open_workers(pool, cfg, fresh)
    picks = score_products(cfg, run, molecules, workers, pool, out, device, fresh)
    keys = read_keys(picks, workers, out)
    if cfg.generate_reuse:
        saved = ARTIFACTS / cfg.generate_reuse / "generated"
        old = pl.read_parquet(saved / "picks" / "*.parquet").filter(
            pl.col("molecule").is_in(molecules["question"].implode())
        )
        if "in_all" not in old.columns:
            # NOTE: v115 までの行には見え方の列がない。2 回の群のほかの行はどの問いにも見せるので真で埋める。2 回の群の行は見え方が分からないので使い回さない
            if TWO in reused:
                raise ValueError(
                    f"{cfg.generate_reuse} の 2 回の群の行は見え方の列を持たない"
                )
            old = old.with_columns(
                pl.lit(True).alias("in_all"), pl.lit(True).alias("in_easy")
            )
        picks = pl.concat([old.select(picks.columns), picks])
        keys = pl.concat([pl.read_parquet(saved / "keys.parquet"), keys]).unique(
            "smiles"
        )
    print(f"picks {picks.height}", flush=True)
    ranked = rank_candidates(
        picks.join(keys, on="smiles"),
        molecules.select(
            pl.col("question").alias("molecule"), pl.col("key").alias("answer_key")
        ),
        pool["key"],
        cfg.generate_keep_two,
    )
    candidates = keep_candidates(ranked, cfg, pool.height)
    candidates.write_parquet(out / "candidates.parquet")
    with pl.Config(tbl_width_chars=120):
        print(
            candidates.group_by("group")
            .agg(pl.len(), pl.col("answer").sum(), pl.col("far").mean())
            .sort("group")
        )
    write_structures(candidates["smiles"].to_list(), workers, out / "structures")
    with_ranges(
        molecules.select("question", "key", "rows", "fold"), candidates
    ).write_parquet(out / "molecules.parquet")
    near = workers.imap_unordered(
        near_rows,
        molecules.select("key", "lo", "hi", "pool_index").iter_rows(),
        chunksize=16,
    )
    pl.DataFrame(
        [row for part in near for row in part],
        schema={"key": pl.String, "pool_index": pl.Int64},
        orient="row",
    ).write_parquet(out / "near.parquet")
    workers.close()
    class3_rows(table, candidates).write_parquet(folder / "questions.parquet")


def generate_for_test(
    cfg: Config,
    table: pl.DataFrame,
    data: Prepared,
    model: ForwardModel,
    pool: pl.DataFrame,
    workers: Pool,
    device: str,
    delta_of: Callable[[list[int]], np.ndarray] | None = None,
    extra_of: Callable[[list[int]], np.ndarray] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, Structures]:
    """テストの問いの作った候補の表、作った候補の範囲を付けた問いの表、断片の配列。CV と同じ関数を通す。

    NOTE: テストには正解がないので、似た構造は外せない。CV の問いでは class3_easy の形にあたる
    """
    molecules = table.filter(pl.col("mass").is_not_null())
    rows_of = dict(molecules.select("question", "rows").iter_rows())
    jobs = make_jobs(molecules, delta_of, extra_of)
    keep = pick_limits(cfg, cfg.generate_groups)
    parts: list[pl.DataFrame] = []
    for first in range(0, len(jobs), SLICE):
        picked, _ = pick_slice(
            cfg,
            jobs[first : first + SLICE],
            rows_of,
            dict.fromkeys(rows_of, model),
            data,
            keep,
            workers,
            device,
        )
        parts += picked
        print(f"generate {min(first + SLICE, len(jobs))}/{len(jobs)}", flush=True)
    picks = pl.concat([pl.DataFrame(schema=PICKS), *parts])
    candidates = keep_candidates(
        rank_candidates(
            picks.join(describe_products(picks, workers), on="smiles"),
            molecules.select(
                pl.col("question").alias("molecule"),
                pl.lit(None, dtype=pl.String).alias("answer_key"),
            ),
            pool["key"],
            cfg.generate_keep_two,
        ),
        cfg,
        pool.height,
    )
    with tempfile.TemporaryDirectory() as folder:
        write_structures(candidates["smiles"].to_list(), workers, Path(folder))
        structures = load_structures(
            Path(folder), candidates["mass"].to_numpy(), device
        )
    return candidates, with_ranges(molecules, candidates), structures


def generated_source(run: str) -> Path:
    """作った候補の置き場所。順方向モデルだけを替える子の run でも、絞り直さずに親の run の作った候補を使う。"""
    return find(run, "generated/molecules.parquet").parent


def generated_predictions(folder: Path, fold: int) -> Path:
    """作った候補の予測の置き場所。予測は、作った候補の run ではなく、予測した run に書く。"""
    return folder / "forward" / f"fold{fold}" / "generated"


def predict_generated(
    run: str, cfg: Config, folder: Path, pool: pl.DataFrame, device: str = "cuda"
) -> None:
    """作った候補と問いのスペクトルの全部の組の予測を保存する。"""
    source = generated_source(run)
    molecules = pl.read_parquet(source / "molecules.parquet")
    _, data = load_training(cfg, pool, device)
    data = replace(
        data,
        structures=load_structures(
            source / "structures",
            pl.read_parquet(source / "candidates.parquet", columns=["mass"])[
                "mass"
            ].to_numpy(),
            device,
        ),
    )
    for fold in cfg.folds:
        model = load_forward(cfg, find(run, f"forward/fold{fold}/model.pt"), device)
        _, pair_row, pair_candidate = question_pairs(
            molecules.filter(pl.col("fold") == fold)
        )
        print(f"pairs {len(pair_row)}", flush=True)
        offsets, mz, probability = predict_pairs(
            model,
            data,
            pair_row,
            pair_candidate,
            cfg.forward_top_k,
            device,
            cfg.forward_batch_fragments,
        )
        saved = generated_predictions(folder, fold)
        saved.mkdir(parents=True, exist_ok=True)
        np.save(saved / "pair_offsets.npy", offsets)
        np.save(saved / "predicted_mz.npy", mz)
        np.save(saved / "predicted_probability.npy", probability)


def build_generated_features(
    run: str, cfg: Config, folder: Path, pool: pl.DataFrame
) -> None:
    """保存した予測と問いのスペクトルを比べて、作った候補の特徴量の表を書く。question は molecules の番号。"""
    molecules = pl.read_parquet(generated_source(run) / "molecules.parquet")
    meta = read_meta()
    target = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    parts = []
    for fold in cfg.folds:
        saved = generated_predictions(folder, fold)
        parts.append(
            compare_questions(
                target,
                np.load(saved / "pair_offsets.npy"),
                np.load(saved / "predicted_mz.npy", mmap_mode="r"),
                np.load(saved / "predicted_probability.npy", mmap_mode="r"),
                molecules.filter(pl.col("fold") == fold),
                cfg.tolerance,
            )
        )
    (folder / "features").mkdir(parents=True, exist_ok=True)
    pl.concat(parts).with_columns(pl.col("pool_index") + pool.height).sort(
        "pool_index"
    ).write_parquet(folder / "features" / "generated.parquet")


def two_marked(cfg: Config) -> bool:
    """2 回の書き換えの行を見分ける列（generated_two）を行に持たせるか。ranker に渡すときと、文脈の列の基準から外すときに要る。"""
    return TWO in cfg.generate_groups and (cfg.two_marker or cfg.context_skip_two)


def two_only_rows(
    candidates: pl.DataFrame, base_picks: pl.DataFrame, keys: pl.DataFrame
) -> pl.Series:
    """class3 の見え方で、2 回の書き換えの側からしか見えない土台の群の行の pool_index。

    重なりは土台の群（1 回の書き換え、PubChem の種、窓）の行を残すので、同じ構造が 2 回の書き換えでも作れると、行は土台の群のまま far だけが真になる。class3 の見え方は正解に似た親を隠すので、推論ならこの構造は 2 回の行として出てくる。base_picks は土台の群の、重なりを落とす前の行（molecule、smiles、far）。
    NOTE: 作る段で印を付けず、あとから引く。作る段を回し直さずに、もうある行で ranker から回せるようにするため
    """
    base_far = (
        base_picks.join(keys.select("smiles", "key"), on="smiles")
        .group_by("molecule", "key")
        .agg(pl.col("far").any().alias("base_far"))
    )
    rows = candidates.filter(pl.col("group") != TWO).join(
        base_far, on=["molecule", "key"], how="left"
    )
    return rows.filter(pl.col("far") & ~pl.col("base_far").fill_null(False))[
        "pool_index"
    ]


def write_two_only(cfg: Config, folder: Path) -> None:
    """two_only_rows の結果を、作る段の run（folder）の generated/two_only.parquet に書く。土台の群の行は、この run の行と使い回した run の行の両方から読む。"""
    out = folder / "generated"
    sources = [out]
    if cfg.generate_reuse:
        sources.append(ARTIFACTS / cfg.generate_reuse / "generated")
    picks = pl.concat(
        pl.read_parquet(source / "picks" / "*.parquet").select(
            "molecule", "smiles", "group", "far"
        )
        for source in sources
    ).filter(pl.col("group") != TWO)
    keys = pl.concat(
        pl.read_parquet(source / "keys.parquet", columns=["smiles", "key"])
        for source in sources
    ).unique("smiles")
    candidates = pl.read_parquet(out / "candidates.parquet")
    rows = two_only_rows(candidates, picks, keys)
    pl.DataFrame({"pool_index": rows}).write_parquet(out / "two_only.parquet")
    marked = candidates.filter(pl.col("pool_index").is_in(rows.implode()))
    print(
        f"two only rows {len(rows)}, answers {int(marked['answer'].sum())}, groups {dict(marked.group_by('group').len().iter_rows())}",
        flush=True,
    )


def read_two_only(run: str, cfg: Config) -> pl.Series | None:
    """two_only_rows の保存した結果（two-only の command が書く）。印を使わない設定なら None。"""
    if not two_marked(cfg):
        return None
    return pl.read_parquet(find(run, "generated/two_only.parquet"))["pool_index"]


def with_made_rows(
    cfg: Config,
    known: pl.DataFrame,
    made: pl.DataFrame,
    candidates: pl.DataFrame,
    two_only: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """候補の表の行に作った候補の行を足す。作った候補には図鑑のスペクトルがない。cfg.generated_marker なら generated の列で見分け、cfg.pubchem_marker なら PubChem の種の行を generated_pubchem の列で、cfg.window_marker なら窓の行を generated_window の列で見分ける。candidates は作った候補の表（group、pool_index）。

    two_marked(cfg) なら、2 回の書き換えの行を generated_two の列で見分ける。two_only（question、pool_index）は、CV の class3 の問いで 2 回の書き換えの側からしか見えない土台の群の行で、2 回の行として扱う（generated_two は 1、PubChem の種と窓の印は 0）。推論では渡さない
    """
    rows = pl.concat(
        [
            known.with_columns(generated=pl.lit(0.0)),
            made.with_columns(generated=pl.lit(1.0), lib_n=pl.lit(0.0)),
        ],
        how="diagonal",
    ).sort("question", "pool_index")
    turned = pl.lit(False)
    if two_marked(cfg) and two_only is not None:
        rows = rows.join(
            two_only.select("question", "pool_index", pl.lit(True).alias("_two_only")),
            on=["question", "pool_index"],
            how="left",
            maintain_order="left",
        )
        turned = pl.col("_two_only").fill_null(False)
    for wanted, group, marker in (
        (cfg.pubchem_marker, PUBCHEM, PUBCHEM_MARKER),
        (cfg.window_marker, WINDOW, WINDOW_MARKER),
    ):
        if wanted:
            members = candidates.filter(pl.col("group") == group)["pool_index"]
            rows = rows.with_columns(
                (pl.col("pool_index").is_in(members.implode()) & ~turned)
                .cast(pl.Float64)
                .alias(marker)
            )
    if two_marked(cfg):
        members = candidates.filter(pl.col("group") == TWO)["pool_index"]
        rows = rows.with_columns(
            (pl.col("pool_index").is_in(members.implode()) | turned)
            .cast(pl.Float64)
            .alias(TWO_MARKER)
        ).drop("_two_only", strict=False)
    return rows if cfg.generated_marker else rows.drop("generated")


def add_generated(
    cfg: Config,
    rows: pl.DataFrame,
    table: pl.DataFrame,
    candidates: pl.DataFrame,
    features: pl.DataFrame,
    near: pl.DataFrame,
    keep: pl.Series | None = None,
    two_only: pl.Series | None = None,
) -> pl.DataFrame:
    """候補の表の行に、class3 の問いの行と作った候補の行を足す。

    class3 の行は class2 の行の写しで、正解の行（class3 では似た構造の行も）を落とす。
    作った候補で正解に届かない class3 の問いは、点が 0 と決まっているので行を作らない。keep の問いだけは、届かなくても行を作る（FRIGID の行を足して読む問い）。
    two_only は read_two_only の結果（class3 の問いで 2 回の行として扱う行の pool_index）。
    """
    usable = candidates.filter(pl.col("group").is_in(cfg.generate_groups)).with_columns(
        pl.col("group")
        .replace_strict(group_limits(cfg), return_dtype=pl.Int64)
        .alias("limit")
    )
    made = pl.concat(
        table.filter(pl.col("mode") == mode)
        .select(
            "question",
            pl.col("key").alias("answer_key"),
            pl.col("pool_index").alias("answer"),
        )
        .join(
            usable.filter(pl.col(column) <= pl.col("limit")).select(
                "answer_key", "pool_index"
            ),
            on="answer_key",
        )
        for mode, column in RANK_OF_MODE.items()
    )
    added = table.filter(pl.col("source").is_not_null())
    reached = made.filter(pl.col("pool_index") == pl.col("answer"))["question"]
    if keep is not None:
        reached = pl.concat([reached, keep.cast(reached.dtype)])
    reached = reached.implode()
    made = made.filter(
        ~pl.col("question").is_in(
            added.filter(~pl.col("question").is_in(reached))["question"].implode()
        )
    )
    copied = (
        rows.rename({"question": "source"})
        .join(
            added.filter(pl.col("question").is_in(reached)).select(
                "question", "source", "mode", "key", "window_answer"
            ),
            on="source",
        )
        .filter(pl.col("pool_index") != pl.col("window_answer"))
    )
    known = pl.concat(
        [
            rows,
            copied.filter(pl.col("mode") == "class3")
            .join(near, on=["key", "pool_index"], how="anti")
            .select(rows.columns),
            copied.filter(pl.col("mode") == "class3_easy").select(rows.columns),
        ]
    )
    turned = None
    if two_only is not None:
        class3 = table.filter(pl.col("mode") == "class3")["question"]
        turned = made.filter(
            pl.col("question").is_in(class3.implode())
            & pl.col("pool_index").is_in(two_only.implode())
        ).select("question", "pool_index")
    return with_made_rows(
        cfg,
        known,
        made.select("question", "pool_index").join(
            features.drop("question"), on="pool_index"
        ),
        candidates,
        turned,
    )
