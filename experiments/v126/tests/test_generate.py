from pathlib import Path

import numpy as np
import polars as pl
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from experiments.v126 import generate, runs
from experiments.v126.chem import canonical_tautomer
from experiments.v126.config import Config
from experiments.v126.fingerprints import N_BITS
from experiments.v126.generate import (
    GROUP_NAMES,
    PUBCHEM,
    TWO,
    WIDE,
    WINDOW,
    add_generated,
    class3_rows,
    delta_reader,
    generated_predictions,
    generated_source,
    keep_candidates,
    make_jobs,
    make_products,
    near_rows,
    pick_limits,
    pick_top,
    product_stats,
    rank_candidates,
    two_only_rows,
    with_made_rows,
    with_ranges,
)
from experiments.v126.pubchem import SeedRecords, SeedTable

GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def mass_of(smiles: str) -> float:
    return rdMolDescriptors.CalcExactMolWt(Chem.MolFromSmiles(smiles))


def share_pool(smiles: list[str], cfg: Config) -> None:
    ordered = sorted(smiles, key=mass_of)
    generate._share(
        pl.DataFrame(
            {
                "smiles": ordered,
                "key": [generate.plain_key(Chem.MolFromSmiles(s)) for s in ordered],
                "mass": [mass_of(s) for s in ordered],
            }
        ),
        cfg,
    )


def test_products_keep_the_answer_and_drop_what_the_window_already_has() -> None:
    # プロパノール（正解）とエチルメチルエーテルが同じ質量で、エタノールが 1 つ下の種になる
    pool = ["CCO", "CCCO", "CCOC"]
    share_pool(pool, Config())
    answer = sorted(pool, key=mass_of).index("CCCO")
    lo = 1
    result = make_products((7, mass_of("CCCO"), lo, 3, answer, None, None))
    made = dict(zip(result["smiles"], result["is_answer"], strict=True))
    assert result["question"] == 7
    assert made["CCCO"]
    # エタノールの O のメチル化でできるエーテルは窓にある
    assert "CCOC" not in made
    assert len(result["arrays"]["atoms_offsets"]) == len(made) + 1
    assert result["mass"].tolist() == pytest.approx(
        [mass_of(text) for text in result["smiles"]]
    )


def test_products_without_an_answer_are_all_far() -> None:
    pool = ["CCO", "CCCO", "CCOC"]
    share_pool(pool, Config())
    result = make_products((0, mass_of("CCCO"), 1, 3, None, None, None))
    assert not result["is_answer"].any()
    assert result["far"].all()


def test_products_come_only_from_the_given_groups() -> None:
    pool = ["c1ccccc1O", "COc1ccccc1"]
    ordered = sorted(pool, key=mass_of)
    generate._share(
        pl.DataFrame(
            {
                "smiles": ordered,
                "key": ordered,
                "mass": [mass_of(s) for s in ordered],
            }
        ),
        Config(),
        ("addition",),
    )
    # フェノールの硫酸エステルは付ける向き。フェニルメチルエーテルの脱メチルは core なので作らない
    result = make_products((0, mass_of("OS(=O)(=O)Oc1ccccc1"), 2, 2, None, None, None))
    assert "O=S(=O)(O)Oc1ccccc1" in result["smiles"]
    assert result["group"].tolist() == [1] * len(result["smiles"])
    generate._share(
        pl.DataFrame(
            {
                "smiles": ordered,
                "key": ordered,
                "mass": [mass_of(s) for s in ordered],
            }
        ),
        Config(),
        ("core",),
    )
    result = make_products((0, mass_of("OS(=O)(=O)Oc1ccccc1"), 2, 2, None, None, None))
    assert "O=S(=O)(O)Oc1ccccc1" not in result["smiles"]


def share_seeds(pool: list[str], seeds: list[str]) -> None:
    """候補の表 pool と PubChem の種の表 seeds を置く。種の点は上の行ほど高くなるよう delta で決めず、全部の行を使う。"""
    ordered = sorted(pool, key=mass_of)
    generate._share(
        pl.DataFrame(
            {
                "smiles": ordered,
                "key": [generate.plain_key(Chem.MolFromSmiles(s)) for s in ordered],
                "mass": [mass_of(s) for s in ordered],
            }
        ),
        Config(generate_pubchem_seeds=5),
        ("core",),
    )
    rows = sorted(seeds, key=mass_of)
    parts = [
        np.array(
            list(GENERATOR.GetFingerprint(Chem.MolFromSmiles(s)).GetOnBits()),
            dtype=np.int16,
        )
        for s in rows
    ]
    data = [s.encode() for s in rows]
    generate._seeds = SeedTable(
        mass=np.array([mass_of(s) for s in rows]),
        offsets=np.r_[0, np.cumsum([len(part) for part in parts])],
        bits=np.concatenate(parts),
        smiles_offsets=np.r_[0, np.cumsum([len(item) for item in data])],
        smiles_bytes=np.frombuffer(b"".join(data), dtype=np.uint8),
    )
    generate._seed_count = 5


def test_pubchem_seeds_make_products_in_their_own_group() -> None:
    # 候補の表にないトルエンの種のヒドロキシ化で、正解のクレゾールができる
    pool = ["Cc1ccc(O)cc1"]
    share_seeds(pool, ["Cc1ccccc1"])
    delta = np.zeros(2048)
    result = make_products((0, mass_of("Cc1ccc(O)cc1"), 0, 1, 0, delta, None))
    made = dict(zip(result["smiles"], result["group"], strict=True))
    assert made["Cc1ccc(O)cc1"] == GROUP_NAMES.index(PUBCHEM)
    assert dict(zip(result["smiles"], result["is_answer"], strict=True))["Cc1ccc(O)cc1"]


def test_pubchem_seeds_do_not_take_structures_from_the_core_group() -> None:
    # トルエンは候補の表にもあるので PubChem の種としては使わず、できる構造は core のまま
    pool = ["Cc1ccccc1", "Cc1ccc(O)cc1"]
    share_seeds(pool, ["Cc1ccccc1"])
    delta = np.zeros(2048)
    answer = sorted(pool, key=mass_of).index("Cc1ccc(O)cc1")
    result = make_products(
        (0, mass_of("Cc1ccc(O)cc1"), answer, answer + 1, answer, delta, None)
    )
    assert set(result["group"].tolist()) == {GROUP_NAMES.index("core")}


def test_pubchem_parent_is_compared_with_the_answer_after_fixing_its_form() -> None:
    # 親は正解のアミドと互変異性体の形だけが違う形で書かれている。そのまま比べると遠いが、直すと近い
    answer = "CC(=O)Nc1ccc(C)cc1"
    parent = "CC(O)=Nc1ccccc1"
    share_seeds([answer], [parent])
    delta = np.zeros(2048)
    result = make_products((0, mass_of(answer), 0, 1, 0, delta, None))
    assert list(result["smiles"]), "親から構造ができる"
    fixed = canonical_tautomer(Chem.MolFromSmiles(parent))
    expected = DataStructs.TanimotoSimilarity(
        generate._generator.GetFingerprint(fixed),
        generate._generator.GetFingerprint(
            canonical_tautomer(Chem.MolFromSmiles(answer))
        ),
    )
    assert result["far"].all() == (expected < Config().near_answer)


def test_only_the_named_groups_read_the_seed_table(monkeypatch) -> None:
    monkeypatch.setattr(generate, "read_seed_table", lambda: "table")
    pool = pl.DataFrame({"smiles": ["C"], "key": ["K"], "mass": [16.0]})
    cfg = Config(generate_pubchem_seeds=7, generate_window_rows=9)
    generate._share(pool, cfg, ("core",))
    assert (generate._seeds, generate._seed_count, generate._window_count) == (
        None,
        0,
        0,
    )
    generate._share(pool, cfg, (WINDOW,))
    assert (generate._seeds, generate._seed_count, generate._window_count) == (
        "table",
        0,
        9,
    )
    generate._share(pool, cfg, (PUBCHEM,))
    assert (generate._seeds, generate._seed_count, generate._window_count) == (
        "table",
        7,
        0,
    )


def test_window_rows_become_candidates_in_their_own_group() -> None:
    # 正解のクレゾールは候補の表にあり、窓の行にもある。異性体のベンジルアルコールは窓の行にだけある
    answer = "Cc1ccc(O)cc1"
    pool = [answer, "CC1CCCCC1"]
    share_seeds(pool, [answer, "OCc1ccccc1"])
    generate._seed_count = 0
    generate._window_count = 5
    index = sorted(pool, key=mass_of).index(answer)
    result = make_products(
        (0, mass_of(answer), index, index + 1, index, np.zeros(2048), None)
    )
    window = GROUP_NAMES.index(WINDOW)
    rows = {
        text: (is_answer, far)
        for text, group, is_answer, far in zip(
            result["smiles"],
            result["group"],
            result["is_answer"],
            result["far"],
            strict=True,
        )
        if group == window
    }
    assert set(rows) == {"Cc1ccc(O)cc1", "OCc1ccccc1"}
    assert rows["Cc1ccc(O)cc1"] == (True, False)
    assert rows["OCc1ccccc1"] == (False, True)
    generate._window_count = 0


def test_window_rows_skip_what_the_table_already_has() -> None:
    # 窓の異性体は候補の表にあるので候補にしない。正解がなければ（テスト）全部の行を遠いものとして扱う
    isomer = "OCc1ccccc1"
    answer = "Cc1ccc(O)cc1"
    pool = [isomer, answer]
    share_seeds(pool, [isomer, answer])
    generate._seed_count = 0
    generate._window_count = 5
    ordered = sorted(pool, key=mass_of)
    result = make_products(
        (0, mass_of(answer), 0, len(ordered), None, np.zeros(2048), None)
    )
    assert GROUP_NAMES.index(WINDOW) not in result["group"].tolist()
    generate._window_count = 0


def test_window_rows_are_counted_apart_from_the_products() -> None:
    # クレゾールは書き換えでも窓の行でも作れる。絞る前は両方の行を残す
    answer = "Cc1ccc(O)cc1"
    share_seeds(["Cc1ccccc1", "CC1CCCCC1"], [answer])
    generate._seed_count = 0
    generate._window_count = 5
    result = make_products((0, mass_of(answer), 0, 0, None, np.zeros(2048), None))
    groups = [
        group
        for text, group in zip(result["smiles"], result["group"], strict=True)
        if generate.plain_key(Chem.MolFromSmiles(text))
        == generate.plain_key(Chem.MolFromSmiles(answer))
    ]
    assert sorted(groups) == [GROUP_NAMES.index("core"), GROUP_NAMES.index(WINDOW)]
    generate._window_count = 0


def test_window_form_is_fixed_before_it_becomes_a_candidate() -> None:
    # 窓の行は互変異性体の形が違っていても、直した形で候補にする
    answer = "CC(=O)Nc1ccccc1"
    share_seeds(["CC1CCCCCCC1"], ["CC(O)=Nc1ccccc1"])
    generate._seed_count = 0
    generate._window_count = 5
    result = make_products((0, mass_of(answer), 0, 0, None, np.zeros(2048), None))
    assert result["smiles"] == [
        Chem.MolToSmiles(canonical_tautomer(Chem.MolFromSmiles(answer)))
    ]
    generate._window_count = 0


def test_record_rich_window_rows_are_added_to_the_rows_picked_by_the_spectrum() -> None:
    # 点が同じなら表の上の行が先。枠が 1 つずつなら、指紋の点では表の上の行、記録の数ではいちばん多い行が入る
    seeds = ["Cc1ccc(O)cc1", "OCc1ccccc1", "COc1ccccc1"]
    share_seeds(["CC1CCCCC1"], seeds)
    order = sorted(seeds, key=mass_of)
    generate._seed_count = 0
    generate._window_count = 1
    generate._records = SeedRecords(
        sid=np.array([1, 2, 50], dtype=np.uint16), pmid=np.zeros(3, dtype=np.uint16)
    )
    job = (0, mass_of(seeds[0]), 0, 0, None, np.zeros(2048), None)
    generate._popular_count = 0
    assert make_products(job)["smiles"] == [Chem.CanonSmiles(order[0])]
    generate._popular_count = 1
    assert sorted(make_products(job)["smiles"]) == sorted(
        Chem.CanonSmiles(text) for text in (order[0], order[2])
    )
    generate._window_count = 0
    generate._popular_count = 0


def test_wide_rows_are_picked_by_both_scores_and_leave_the_window_rows_as_they_were() -> (
    None
):
    # 指紋予測の点は全部 0 で、窓の行は表の上の 1 行。f·z の点はアニソールだけが持つビットに付ける
    seeds = ["Cc1ccc(O)cc1", "OCc1ccccc1", "COc1ccccc1"]
    share_seeds(["CC1CCCCC1"], seeds)
    order = sorted(seeds, key=mass_of)
    on = [
        {
            bit % N_BITS
            for bit in GENERATOR.GetFingerprint(Chem.MolFromSmiles(s)).GetOnBits()
        }
        for s in seeds
    ]
    extra = np.zeros(N_BITS)
    extra[min(on[2] - on[0] - on[1])] = 5.0
    generate._seed_count = 0
    generate._window_count = 1
    generate._wide_count = 1
    result = make_products((0, mass_of(seeds[0]), 0, 0, None, np.zeros(N_BITS), extra))
    found = dict(zip(result["smiles"], result["group"], strict=True))
    assert found == {
        Chem.CanonSmiles(order[0]): GROUP_NAMES.index(WINDOW),
        Chem.CanonSmiles(seeds[2]): GROUP_NAMES.index(WIDE),
    }
    # 広い絞りに窓の行と同じ構造が入っても、絞る前は両方の行を残す
    generate._wide_count = 3
    result = make_products((0, mass_of(seeds[0]), 0, 0, None, np.zeros(N_BITS), extra))
    groups = [
        group
        for text, group in zip(result["smiles"], result["group"], strict=True)
        if text == Chem.CanonSmiles(order[0])
    ]
    assert sorted(groups) == [GROUP_NAMES.index(WINDOW), GROUP_NAMES.index(WIDE)]
    generate._window_count = 0
    generate._wide_count = 0


def test_pick_limits_give_wide_rows_as_many_slots_as_window_rows() -> None:
    cfg = Config(generate_keep_window=50, generate_keep_wide=5)
    window, wide = GROUP_NAMES.index(WINDOW), GROUP_NAMES.index(WIDE)
    assert pick_limits(cfg, (WINDOW,)) == {window: 75}
    wide_cfg = Config(
        generate_keep_window=50, generate_keep_wide=5, generate_window_wide=1000
    )
    assert pick_limits(wide_cfg, (WINDOW,)) == {window: 75, wide: 75}
    assert pick_limits(wide_cfg, ("core",)) == {GROUP_NAMES.index("core"): 150}


def two_step_group(result: dict) -> dict[str, bool]:
    """2 回の書き換えの群に入った構造と、遠い親があるか。"""
    two = GROUP_NAMES.index(TWO)
    return {
        text: bool(far)
        for text, group, far in zip(
            result["smiles"], result["group"], result["far"], strict=True
        )
        if group == two
    }


def test_two_rewrites_reach_what_one_rewrite_cannot() -> None:
    # トルエンに水酸基を 2 回付けるとオルシノールになる。p-クレゾールからは 1 回では作れない
    target = "Cc1cc(O)cc(O)c1"
    share_pool(["Cc1ccccc1", "Cc1ccc(O)cc1", "CC1CCCCC1"], Config())
    generate._two_count = 50
    job = (0, mass_of(target), 0, 0, None, np.zeros(N_BITS), None)
    made = two_step_group(make_products(job))
    assert Chem.CanonSmiles(target) in made
    # 4-メチルカテコールは p-クレゾールから 1 回で作れるので、2 回の群には入れない
    assert Chem.CanonSmiles("Cc1ccc(O)c(O)c1") not in made
    generate._two_count = 0
    assert two_step_group(make_products(job)) == {}


def test_two_rewrites_keep_a_one_rewrite_structure_only_when_they_add_a_far_parent() -> (
    None
):
    # 正解の 4-メチルカテコールは、似た親の p-クレゾールから 1 回、遠い親のトルエンから 2 回で作れる
    answer, near_parent, far_parent = "Cc1ccc(O)c(O)c1", "Cc1ccc(O)cc1", "Cc1ccccc1"
    pool = [answer, near_parent, far_parent]
    share_pool(pool, Config())
    fps = [GENERATOR.GetFingerprint(Chem.MolFromSmiles(s)) for s in pool]
    near, far = (DataStructs.TanimotoSimilarity(fps[0], fp) for fp in fps[1:])
    assert far < near
    generate._near = (near + far) / 2
    generate._two_count = 50
    index = sorted(pool, key=mass_of).index(answer)
    job = (0, mass_of(answer), index, index + 1, index, np.zeros(N_BITS), None)
    made = two_step_group(make_products(job))
    assert made[Chem.CanonSmiles(answer)] is True
    # 遠い親の側の道がなければ、1 回で作れる構造は 2 回の群に入らない
    generate._near = far / 2
    assert Chem.CanonSmiles(answer) not in two_step_group(make_products(job))
    generate._two_count = 0


def test_two_rewrites_from_the_answer_are_shown_only_where_the_answer_is_a_candidate() -> (
    None
):
    # p-クレゾールに水酸基を付けて別の所から外すと m-クレゾールになる。親は正解の p-クレゾールだけ
    answer, isomer = "Cc1ccc(O)cc1", Chem.CanonSmiles("Cc1cccc(O)c1")
    share_pool([answer], Config())
    generate._two_count = 50
    two = GROUP_NAMES.index(TWO)

    def shown(result: dict) -> dict[str, tuple[bool, bool, bool]]:
        columns = (
            result[name] for name in ("smiles", "group", "in_all", "in_easy", "far")
        )
        return {
            text: (bool(in_all), bool(in_easy), bool(far))
            for text, group, in_all, in_easy, far in zip(*columns, strict=True)
            if group == two
        }

    # CV: 正解から作った行は、正解が候補の表にある問い（class1、class2）にだけ見せる。遠い親のある行にも数えない
    made = shown(make_products((0, mass_of(answer), 0, 1, 0, np.zeros(N_BITS), None)))
    assert made[isomer] == (True, False, False)
    # 推論: 正解を見分けられないので、候補の表の構造は全部が親になり、作った行は全部見せる
    made = shown(
        make_products((0, mass_of(answer), 0, 1, None, np.zeros(N_BITS), None))
    )
    assert made[isomer][:2] == (True, True)
    generate._two_count = 0


def test_rank_candidates_ranks_two_rewrite_rows_only_among_the_rows_each_kind_sees() -> (
    None
):
    picks = pl.DataFrame(
        {
            "molecule": [0] * 6,
            "smiles": ["t1", "t2", "t3", "t4", "c1", "t5"],
            "group": [TWO, TWO, TWO, TWO, "core", TWO],
            "score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            "far": [False] * 6,
            "in_all": [True, False, True, False, True, False],
            "in_easy": [False, True, True, False, True, False],
            "key": ["OWN", "EASY", "BOTH", "NONE", "MERGED", "MERGED"],
            "mass": [1.0] * 6,
            "formula": ["C"] * 6,
        }
    )
    answers = pl.DataFrame(
        {"molecule": [0], "answer_key": [None]},
        schema={"molecule": pl.Int64, "answer_key": pl.String},
    )
    ranked = rank_candidates(picks, answers, pl.Series(["KNOWN"]))
    two = ranked.filter(pl.col("group") == TWO)
    assert two["key"].to_list() == ["OWN", "EASY", "BOTH", "NONE"]
    assert two["rank_all"].to_list() == [1, None, 2, None]
    assert two["rank_easy"].to_list() == [None, 1, 2, None]
    # 同じ鍵に 1 回の書き換えの行があれば、その行が残って、どの問いにも見せる
    merged = ranked.filter(pl.col("key") == "MERGED")
    assert merged["group"].to_list() == ["core"]
    assert merged.select("rank_all", "rank_easy").row(0) == (1, 1)


def test_jobs_carry_the_delta_only_when_asked() -> None:
    molecules = pl.DataFrame(
        {
            "question": [3],
            "mass": [100.0],
            "lo": [1],
            "hi": [2],
            "pool_index": [7],
            "rows": [[5, 6]],
        }
    )
    assert make_jobs(molecules, None)[0][5] is None
    logits = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 8.0]])
    delta_of = delta_reader(logits, np.array([4, 5, 6]), np.array([1.0, 1.0]))
    assert make_jobs(molecules, delta_of)[0][5].tolist() == [3.0, 5.0]
    # 窓の行を選ぶ点に足す logit は、問いのスペクトルの行から別の関数で引く
    jobs = make_jobs(molecules, delta_of, lambda rows: np.array([float(len(rows))]))
    assert jobs[0][6].tolist() == [float(len(molecules["rows"][0]))]
    assert make_jobs(molecules, delta_of)[0][6] is None


def test_near_rows_find_structures_like_the_answer_and_skip_the_answer() -> None:
    # Tanimoto は、1 つ炭素の位置が違う長い鎖のアルコールどうしで高く、環とでは低い
    pool = ["CCCCCCCCCCO", "CC(C)CCCCCCCO", "C1CCCCCCCCC1O"]
    share_pool(pool, Config(near_answer=0.3))
    ordered = sorted(pool, key=mass_of)
    answer = ordered.index("CCCCCCCCCCO")
    rows = near_rows(("k", 0, 3, answer))
    assert [index for _, index in rows] == [ordered.index("CC(C)CCCCCCCO")]


def test_pick_top_keeps_the_runner_up_for_each_kind_of_question() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    groups = np.array([0, 0, 0, 0, 1])
    is_answer = np.array([True, False, False, False, False])
    far = np.array([True, False, False, True, False])
    shown = np.ones(5, dtype=bool)
    # 全部の 1 位は 0、正解を除いた 1 位は 1、遠い親のある 1 位は 0。群 1 は別に残す
    picked = pick_top(scores, groups, is_answer, far, {0: 1, 1: 1}, shown, shown)
    assert picked.tolist() == [0, 1, 4]
    far = np.array([False, False, False, True, False])
    picked = pick_top(scores, groups, is_answer, far, {0: 1, 1: 0}, shown, shown)
    assert picked.tolist() == [0, 1, 3]
    # 見せない行は、その種類の問いの上位に数えない。class1 と class2 には 2、class3_easy には 1 が 1 位になる
    in_all = np.array([True, False, True, True, True])
    in_easy = np.array([False, True, True, True, True])
    far = np.zeros(5, dtype=bool)
    picked = pick_top(scores, groups, is_answer, far, {0: 1}, in_all, in_easy)
    assert picked.tolist() == [1, 2]


def test_product_stats_rank_the_answer_within_its_group() -> None:
    stats = product_stats(
        3,
        np.array([0, 0, 0, 1]),
        np.array([False, True, False, False]),
        np.array([True, False, True, True]),
        np.array([0.9, 0.5, 0.1, 0.99]),
    )
    assert stats == {
        "question": 3,
        "products": 4,
        "made": True,
        "made_far": False,
        "answer_rank": 2,
    }
    empty = np.zeros(0)
    nothing = product_stats(
        4, empty.astype(int), empty.astype(bool), empty.astype(bool), empty
    )
    assert nothing["made"] is False
    assert nothing["answer_rank"] is None


def picks_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "molecule": [0, 0, 0, 0, 0, 0],
            "smiles": ["a", "a2", "b", "c", "known", "d"],
            "group": ["core", "core", "core", "core", "core", "addition"],
            "score": [0.5, 0.9, 0.8, 0.7, 0.95, 0.1],
            "far": [True, False, True, False, True, True],
            "in_all": [True] * 6,
            "in_easy": [True] * 6,
            "key": ["KA", "KA", "ANSWER", "KC", "KNOWN", "KD"],
            "mass": [1.0] * 6,
            "formula": ["F"] * 6,
        }
    )


def test_rank_candidates_merges_keys_drops_known_and_ranks_per_kind() -> None:
    ranked = rank_candidates(
        picks_frame(),
        pl.DataFrame({"molecule": [0], "answer_key": ["ANSWER"]}),
        pl.Series(["KNOWN", "ANSWER"]),
    )
    core = ranked.filter(pl.col("group") == "core")
    # KA は高いほうの表記を残し、親の一方が遠いので遠い構造に数える。KNOWN は候補の表にある
    assert core["key"].to_list() == ["KA", "ANSWER", "KC"]
    assert core["smiles"].to_list() == ["a2", "b", "c"]
    assert core["far"].to_list() == [True, True, False]
    assert core["answer"].to_list() == [False, True, False]
    assert core["rank_easy"].to_list() == [1, 2, 3]
    assert core["rank_all"].to_list() == [1, None, 2]
    assert core["rank_far"].to_list() == [1, 2, None]
    # 群ごとに順位を付ける
    assert ranked.filter(pl.col("group") == "addition")["rank_all"].to_list() == [1]


def test_rank_candidates_keeps_the_product_when_a_window_row_has_the_same_key() -> None:
    picks = pl.DataFrame(
        {
            "molecule": [0, 0, 0],
            "smiles": ["w1", "p1", "w2"],
            "group": [WINDOW, "core", WINDOW],
            "score": [0.9, 0.2, 0.5],
            "far": [False, True, True],
            "key": ["SAME", "SAME", "OTHER"],
            "mass": [1.0, 1.0, 1.0],
            "formula": ["C", "C", "C"],
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame(
            {"molecule": [0], "answer_key": [None]},
            schema={"molecule": pl.Int64, "answer_key": pl.String},
        ),
        pl.Series(["KNOWN"]),
    )
    # 窓の行の点のほうが高くても書き換えの行を残し、遠い親があるので遠い構造に数える
    same = ranked.filter(pl.col("key") == "SAME")
    assert same["group"].to_list() == ["core"]
    assert same["smiles"].to_list() == ["p1"]
    assert same["far"].to_list() == [True]
    assert ranked.filter(pl.col("key") == "OTHER")["group"].to_list() == [WINDOW]


def test_rank_candidates_keeps_the_other_row_over_the_two_rewrite_row() -> None:
    picks = pl.DataFrame(
        {
            "molecule": [0, 0, 0, 0],
            "smiles": ["t1", "c1", "t2", "w2"],
            "group": [TWO, "core", TWO, WINDOW],
            "score": [0.9, 0.2, 0.5, 0.8],
            "far": [True, False, True, False],
            "key": ["SAME", "SAME", "OTHER", "OTHER"],
            "mass": [1.0] * 4,
            "formula": ["C"] * 4,
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame(
            {"molecule": [0], "answer_key": [None]},
            schema={"molecule": pl.Int64, "answer_key": pl.String},
        ),
        pl.Series(["KNOWN"]),
        keep_two=1,
    )
    # 1 回の書き換えの行を残し、2 回の側に遠い親があれば遠い構造に数える
    same = ranked.filter(pl.col("key") == "SAME")
    assert same["group"].to_list() == ["core"]
    assert same["far"].to_list() == [True]
    # 窓の行と重なれば窓の行を残し、遠い親の扱いは 2 回の行から引き継がない
    other = ranked.filter(pl.col("key") == "OTHER")
    assert other["group"].to_list() == [WINDOW]
    assert other["far"].to_list() == [False]


def test_rank_candidates_shows_class3_only_the_two_rewrite_rows_within_the_count() -> (
    None
):
    picks = pl.DataFrame(
        {
            "molecule": [0] * 6,
            "smiles": ["c1", "t1", "t2", "t3", "c4", "t4"],
            "group": ["core", TWO, TWO, TWO, "core", TWO],
            "score": [0.3, 0.3, 0.9, 0.5, 0.1, 0.95],
            "far": [False, True, True, True, True, True],
            "key": ["MERGED", "MERGED", "TOP", "MIDDLE", "ONE", "ONE"],
            "mass": [1.0] * 6,
            "formula": ["C"] * 6,
        }
    )
    answers = pl.DataFrame(
        {"molecule": [0], "answer_key": [None]},
        schema={"molecule": pl.Int64, "answer_key": pl.String},
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        answers,
        pl.Series(["KNOWN"]),
        keep_two=2,
    )
    far = dict(zip(ranked["key"], ranked["far"], strict=True))
    # 遠い親が 2 回の側にしかない構造を 2 回の行の点で並べる（TOP、MIDDLE、MERGED）。ONE は 1 回で遠い親から作れるので、この順位に数えない
    assert far == {"TOP": True, "MIDDLE": True, "MERGED": False, "ONE": True}
    two = ranked.filter(pl.col("group") == TWO)
    assert two["key"].to_list() == ["TOP", "MIDDLE"]
    assert two["rank_easy"].to_list() == [1, 2]
    wider = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        answers,
        pl.Series(["KNOWN"]),
        keep_two=3,
    )
    # 上限に入れば、1 回の書き換えの群の中で遠い構造として順位が付く
    core = wider.filter(pl.col("group") == "core")
    assert core["key"].to_list() == ["MERGED", "ONE"]
    assert core["rank_far"].to_list() == [1, 2]


def test_rank_candidates_leaves_a_window_answer_unusable_when_two_rewrites_make_it() -> (
    None
):
    picks = pl.DataFrame(
        {
            "molecule": [0, 0],
            "smiles": ["answer", "t1"],
            "group": [WINDOW, TWO],
            "score": [0.9, 0.9],
            "far": [True, True],
            "key": ["ANSWER", "ANSWER"],
            "mass": [1.0, 1.0],
            "formula": ["C", "C"],
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame({"molecule": [0], "answer_key": ["ANSWER"]}),
        pl.Series(["KNOWN"]),
        keep_two=5,
    )
    # 窓の行のまま残り、class3 では使わない（印の付いた正解を見せない）
    assert ranked["group"].to_list() == [WINDOW]
    assert ranked["rank_easy"].to_list() == [1]
    assert ranked["rank_far"].to_list() == [None]


def test_rank_candidates_never_lets_class3_use_the_answer_as_a_window_row() -> None:
    picks = pl.DataFrame(
        {
            "molecule": [0, 0],
            "smiles": ["answer", "other"],
            "group": [WINDOW, WINDOW],
            "score": [0.9, 0.5],
            # NOTE: 形の違いで遠いと数えられた正解の行でも、class3 では使わない
            "far": [True, True],
            "key": ["ANSWER", "OTHER"],
            "mass": [1.0, 1.0],
            "formula": ["C", "C"],
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame({"molecule": [0], "answer_key": ["ANSWER"]}),
        pl.Series(["KNOWN"]),
    )
    answer = ranked.filter("answer")
    assert answer["rank_far"].to_list() == [None]
    assert answer["rank_easy"].to_list() == [1]
    assert ranked.filter(~pl.col("answer"))["rank_far"].to_list() == [1]


def test_window_group_keeps_its_own_count() -> None:
    picks = pl.DataFrame(
        {
            "molecule": [0] * 3,
            "smiles": ["a", "b", "c"],
            "group": [WINDOW] * 3,
            "score": [0.9, 0.5, 0.1],
            "far": [True] * 3,
            "key": ["KA", "KB", "KC"],
            "mass": [1.0] * 3,
            "formula": ["C"] * 3,
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame(
            {"molecule": [0], "answer_key": [None]},
            schema={"molecule": pl.Int64, "answer_key": pl.String},
        ),
        pl.Series(["KNOWN"]),
    )
    kept = keep_candidates(ranked, Config(generate_keep_window=2), 1000)
    assert kept["key"].to_list() == ["KA", "KB"]


def test_wide_rows_fill_their_own_count_with_structures_the_window_rows_lack() -> None:
    picks = pl.DataFrame(
        {
            "molecule": [0] * 6,
            "smiles": ["a", "b", "c", "a2", "d", "e"],
            "group": [WINDOW, WINDOW, WINDOW, WIDE, WIDE, WIDE],
            "score": [0.9, 0.5, 0.1, 0.95, 0.8, 0.7],
            "far": [True] * 6,
            "key": ["KA", "KB", "KC", "KA", "KD", "KE"],
            "mass": [1.0] * 6,
            "formula": ["C"] * 6,
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame(
            {"molecule": [0], "answer_key": [None]},
            schema={"molecule": pl.Int64, "answer_key": pl.String},
        ),
        pl.Series(["KNOWN"]),
    )
    # 窓の行と同じ構造は、広い絞りの側の点が高くても窓の行を残す
    assert ranked.filter(pl.col("key") == "KA")["smiles"].to_list() == ["a"]
    kept = keep_candidates(
        ranked, Config(generate_keep_window=2, generate_keep_wide=1), 1000
    )
    # 窓の行は上位 2 つのまま、広い絞りからは窓の行にない構造の上位 1 つだけが、窓の行として足される
    assert sorted(kept["key"].to_list()) == ["KA", "KB", "KD"]
    assert kept["group"].unique().to_list() == [WINDOW]


def test_wide_rows_kept_for_one_kind_of_question_do_not_pass_for_the_others() -> None:
    picks = pl.DataFrame(
        {
            "molecule": [0] * 3,
            "smiles": ["answer", "d", "e"],
            "group": [WIDE] * 3,
            "score": [0.9, 0.8, 0.7],
            "far": [True] * 3,
            "key": ["ANSWER", "KD", "KE"],
            "mass": [1.0] * 3,
            "formula": ["C"] * 3,
        }
    )
    ranked = rank_candidates(
        picks.with_columns(in_all=True, in_easy=True),
        pl.DataFrame({"molecule": [0], "answer_key": ["ANSWER"]}),
        pl.Series(["KNOWN"]),
    )
    kept = keep_candidates(
        ranked, Config(generate_keep_window=50, generate_keep_wide=1), 1000
    )
    # d は正解を除いた 1 位で残るが、全部の中では 2 位。窓の行の上限 50 で class3_easy に通らないよう、その順位は空にする
    row = kept.filter(pl.col("key") == "KD")
    assert row["rank_all"].to_list() == [1]
    assert row["rank_easy"].to_list() == [None]
    assert kept.filter(pl.col("key") == "KE").height == 0


def test_candidates_at_test_time_rank_every_product_and_number_after_the_pool() -> None:
    ranked = rank_candidates(
        picks_frame().filter(pl.col("key") != "ANSWER"),
        pl.DataFrame(
            {"molecule": [0], "answer_key": [None]},
            schema={"molecule": pl.Int64, "answer_key": pl.String},
        ),
        pl.Series(["KNOWN"]),
    )
    kept = keep_candidates(ranked, Config(generate_keep=1), 1000)
    assert kept["key"].to_list() == ["KD", "KA"]
    assert kept["local"].to_list() == [0, 1]
    assert kept["pool_index"].to_list() == [1000, 1001]
    assert kept["rank_all"].to_list() == kept["rank_easy"].to_list()
    ranged = with_ranges(
        pl.DataFrame(
            {"question": [0, 5], "rows": [[1], [2]], "lo": [7, 8], "hi": [9, 9]}
        ),
        kept,
    )
    assert ranged["question"].to_list() == [0]
    assert ranged["lo"].to_list() == [0]
    assert ranged["hi"].to_list() == [2]


def test_made_rows_are_flagged_sorted_and_have_no_library_values() -> None:
    known = pl.DataFrame(
        {
            "question": [0, 1],
            "pool_index": [5, 6],
            "lib_n": [2.0, 1.0],
            "lib_max": [0.5, 0.6],
            "ff_cos_mean": [0.1, 0.2],
        }
    )
    made = pl.DataFrame({"question": [0], "pool_index": [100], "ff_cos_mean": [0.9]})
    candidates = pl.DataFrame({"pool_index": [100, 101], "group": ["core", "pubchem"]})
    rows = with_made_rows(Config(), known, made, candidates)
    assert rows.columns == [*known.columns, "generated"]
    assert rows["question"].to_list() == [0, 0, 1]
    assert rows["generated"].to_list() == [0.0, 1.0, 0.0]
    assert rows["lib_n"].to_list() == [2.0, 0.0, 1.0]
    assert rows["lib_max"].to_list() == [0.5, None, 0.6]
    unmarked = with_made_rows(Config(generated_marker=False), known, made, candidates)
    assert unmarked.columns == known.columns
    assert unmarked["pool_index"].to_list() == [5, 100, 6]


def test_only_pubchem_seed_rows_get_the_pubchem_marker() -> None:
    known = pl.DataFrame({"question": [0], "pool_index": [5], "lib_n": [2.0]})
    made = pl.DataFrame({"question": [0, 0], "pool_index": [100, 101]})
    candidates = pl.DataFrame({"pool_index": [100, 101], "group": ["core", "pubchem"]})
    rows = with_made_rows(Config(pubchem_marker=True), known, made, candidates)
    assert rows.columns == [*known.columns, "generated", "generated_pubchem"]
    assert rows["generated"].to_list() == [0.0, 1.0, 1.0]
    assert rows["generated_pubchem"].to_list() == [0.0, 0.0, 1.0]


def test_only_window_rows_get_the_window_marker() -> None:
    known = pl.DataFrame({"question": [0], "pool_index": [5], "lib_n": [2.0]})
    made = pl.DataFrame({"question": [0, 0, 0], "pool_index": [100, 101, 102]})
    candidates = pl.DataFrame(
        {"pool_index": [100, 101, 102], "group": ["core", "pubchem", WINDOW]}
    )
    rows = with_made_rows(
        Config(pubchem_marker=True, window_marker=True), known, made, candidates
    )
    assert rows["generated"].to_list() == [0.0, 1.0, 1.0, 1.0]
    assert rows["generated_pubchem"].to_list() == [0.0, 0.0, 1.0, 0.0]
    assert rows["generated_window"].to_list() == [0.0, 0.0, 0.0, 1.0]
    assert "generated_window" not in with_made_rows(Config(), known, made, candidates)


def test_two_rewrite_rows_get_their_marker_only_when_a_switch_asks_for_it() -> None:
    known = pl.DataFrame({"question": [0], "pool_index": [5], "lib_n": [2.0]})
    made = pl.DataFrame({"question": [0, 0], "pool_index": [100, 101]})
    candidates = pl.DataFrame({"pool_index": [100, 101], "group": ["core", TWO]})
    groups = ("core", TWO)
    for cfg in (
        Config(generate_groups=groups, two_marker=True),
        Config(generate_groups=groups, context_skip_two=True),
    ):
        rows = with_made_rows(cfg, known, made, candidates)
        assert rows["generated_two"].to_list() == [0.0, 0.0, 1.0]
    plain = with_made_rows(Config(generate_groups=groups), known, made, candidates)
    assert "generated_two" not in plain.columns


def test_rows_class3_sees_only_through_two_rewrites_count_as_two_rewrite_rows() -> None:
    known = pl.DataFrame(
        {"question": [0, 1], "pool_index": [5, 5], "lib_n": [2.0, 2.0]}
    )
    made = pl.DataFrame({"question": [0, 0, 1, 1], "pool_index": [100, 101, 100, 101]})
    candidates = pl.DataFrame({"pool_index": [100, 101], "group": ["pubchem", "core"]})
    cfg = Config(
        generate_groups=("core", "pubchem", TWO), pubchem_marker=True, two_marker=True
    )
    turned = pl.DataFrame({"question": [1], "pool_index": [100]})
    rows = with_made_rows(cfg, known, made, candidates, turned)
    assert rows.columns == [
        "question",
        "pool_index",
        "lib_n",
        "generated",
        "generated_pubchem",
        "generated_two",
    ]
    assert rows["question"].to_list() == [0, 0, 0, 1, 1, 1]
    assert rows["generated_pubchem"].to_list() == [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert rows["generated_two"].to_list() == [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_two_only_rows_are_far_rows_no_base_group_makes_from_a_far_parent() -> None:
    candidates = pl.DataFrame(
        {
            "molecule": [0, 0, 0, 0, 1],
            "key": ["a", "b", "c", "d", "a"],
            "group": ["core", "core", "pubchem", TWO, "core"],
            "far": [True, True, True, True, False],
            "pool_index": [100, 101, 102, 103, 104],
        }
    )
    # a は 1 回の書き換えで遠い親から作れる。b は似た親からしか作れない。c は 1 回の書き換えの側が遠い親から作る
    picks = pl.DataFrame(
        {
            "molecule": [0, 0, 0, 0, 1],
            "smiles": ["A", "B", "C", "C2", "A"],
            "far": [True, False, False, True, False],
        }
    )
    keys = pl.DataFrame({"smiles": ["A", "B", "C", "C2"], "key": ["a", "b", "c", "c"]})
    assert two_only_rows(candidates, picks, keys).to_list() == [101]


def question_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "question": [0, 1, 2, 3],
            "key": ["A", "A", "B", "C"],
            "box": ["np", "np", "one", "one"],
            "mode": ["class1", "class2", "class2", "class2"],
            "pool_index": [5, 5, 6, 7],
            "fold": [0, 0, 0, 0],
        }
    )


def made_candidates() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "answer_key": ["A", "A", "A", "B"],
            "group": ["core", "core", "addition", "core"],
            "answer": [True, False, False, False],
            "pool_index": [100, 101, 102, 103],
            "rank_easy": [1, 2, 1, 1],
            "rank_all": [None, 1, 1, 1],
            "rank_far": [1, None, 1, 1],
        }
    )


def test_class3_rows_add_questions_without_touching_the_others() -> None:
    table = question_table()
    full = class3_rows(table, made_candidates(), easy_share=1)
    assert full.head(4).select(table.columns).equals(table)
    added = full.filter(pl.col("mode") == "class3").sort("source")
    assert added["question"].to_list() == [4, 5, 6]
    assert added["source"].to_list() == [1, 2, 3]
    assert added["window_answer"].to_list() == [5, 6, 7]
    # 正解を作れた問いは作った候補の行を、作れなかった問いは空を指す
    assert added["pool_index"].to_list() == [100, None, None]
    assert full.filter(pl.col("mode") == "class3_easy").height == 3


def test_class3_easy_takes_every_np_question_and_a_share_of_the_others() -> None:
    full = class3_rows(question_table(), made_candidates(), easy_share=10**9)
    assert full.filter(pl.col("mode") == "class3_easy")["box"].to_list() == ["np"]


def test_add_generated_builds_the_rows_of_every_kind_of_question() -> None:
    table = class3_rows(question_table(), made_candidates(), easy_share=1)
    rows = pl.DataFrame(
        {
            "question": [0, 0, 0, 1, 1, 1, 2, 3],
            "pool_index": [5, 8, 9, 5, 8, 9, 6, 7],
            "lib_n": [1.0] * 8,
            "lib_max": [0.5] * 8,
            "ff_cos_mean": [0.1 * i for i in range(8)],
        }
    )
    features = pl.DataFrame(
        {
            "question": [0, 0, 0, 2],
            "pool_index": [100, 101, 102, 103],
            "ff_cos_mean": [0.9, 0.8, 0.7, 0.6],
        }
    )
    # 分子 A の窓の 9 番は正解と似ている
    near = pl.DataFrame({"key": ["A"], "pool_index": [9]})
    cfg = Config(generate_groups=("core",), generate_keep=10)
    out = add_generated(cfg, rows, table, made_candidates(), features, near)

    def of(mode: str, key: str) -> list[int]:
        question = table.filter((pl.col("mode") == mode) & (pl.col("key") == key))
        return out.filter(pl.col("question") == question["question"].item())[
            "pool_index"
        ].to_list()

    # class1 と class2 は窓の全部と、正解を除いた作った候補
    assert of("class1", "A") == [5, 8, 9, 101]
    assert of("class2", "A") == [5, 8, 9, 101]
    # 正解の行は作った候補に移る。class3 は似た構造も遠い親のない候補も使わない
    assert of("class3_easy", "A") == [8, 9, 100, 101]
    assert of("class3", "A") == [8, 100]
    # 正解に届かない class3 の問いは行がない
    assert of("class2", "B") == [6, 103]
    assert of("class3", "B") == []
    assert of("class3_easy", "B") == []
    assert out["question"].is_sorted()
    made = out.filter(pl.col("generated") == 1.0)
    assert made["lib_n"].unique().to_list() == [0.0]
    assert made["lib_max"].null_count() == made.height
    assert made.filter(pl.col("pool_index") == 100)[
        "ff_cos_mean"
    ].unique().to_list() == [0.9]
    # 群の指定と残す数で絞れる
    both = add_generated(
        Config(generate_groups=("core", "addition"), generate_keep_addition=10),
        rows,
        table,
        made_candidates(),
        features,
        near,
    )
    assert 102 in both.filter(pl.col("question") == 0)["pool_index"].to_list()
    none = add_generated(
        Config(generate_groups=("addition",), generate_keep_addition=0),
        rows,
        table,
        made_candidates(),
        features,
        near,
    )
    assert none.filter(pl.col("generated") == 1.0).height == 0


def test_a_child_run_keeps_the_parent_candidates_after_writing_its_own_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "ARTIFACTS", tmp_path)
    parent = tmp_path / "a" / "generated"
    parent.mkdir(parents=True)
    (parent / "molecules.parquet").touch()
    generated_predictions(tmp_path / "a" / "b", 0).mkdir(parents=True)
    assert generated_source("a/b") == parent
    assert generated_predictions(tmp_path / "a" / "b", 0).is_relative_to(
        tmp_path / "a" / "b"
    )
