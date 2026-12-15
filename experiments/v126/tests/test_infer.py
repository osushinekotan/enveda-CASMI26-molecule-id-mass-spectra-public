from pathlib import Path

import numpy as np
import polars as pl
import pytest

from experiments.v126 import infer, runs
from experiments.v126.config import Config
from experiments.v126.infer import (
    GENERATING,
    NO_CANDIDATE,
    check_lists,
    generating_files,
    questions_of_test,
    spectra_of_test,
    top_lists,
)


def frame_of_test() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "molecule_id": ["m1", "m1", "m2", "m3"],
            "ms2_mzs": [[100.0, 50.0], [70.0], [60.0, 80.0], []],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [1.0, 0.2], []],
            "adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "unknown"],
            "ionization_mode": ["positive", "positive", "negative", "positive"],
            "precursor_mz": [201.0, 203.0, 99.0, 150.0],
            "collision_energy_ev": [[20.0, 40.0], [40.0], None, [10.0]],
            "instrument_type": ["timsTOF", "timsTOF", "timsTOF", "timsTOF"],
        },
        schema_overrides={
            "ms2_mzs": pl.List(pl.Float64),
            "ms2_normalized_intensities": pl.List(pl.Float64),
        },
    )


def pool_frame() -> pl.DataFrame:
    return pl.DataFrame({"mass": [100.0000, 200.9927, 200.9929, 300.0]})


def test_spectra_follow_the_columns_of_the_train_table() -> None:
    meta, peaks = spectra_of_test(Config(), frame_of_test())
    assert meta["row"].to_list() == [0, 1, 2, 3]
    assert meta["family"].unique().to_list() == ["timsTOF"]
    assert meta["ce"].to_list() == [30.0, 40.0, None, 10.0]
    assert meta["n_peaks"].to_list() == [2, 1, 2, 0]
    # m/z の順に並ぶ
    assert peaks.spectrum(0)[0].tolist() == [50.0, 100.0]


def test_questions_group_the_spectra_of_a_molecule_and_find_the_window() -> None:
    frame = frame_of_test()
    cfg = Config()
    meta, _ = spectra_of_test(cfg, frame)
    table = questions_of_test(cfg, frame, meta, pool_frame())
    assert table["molecule_id"].to_list() == ["m1", "m2", "m3"]
    assert table["rows"].to_list() == [[0, 1], [2], [3]]
    # m1 の質量は 2 本の中性の質量の中央値、m3 は付加イオンが分からないので候補がない
    assert table["mass"][0] == pytest.approx(200.992724, abs=1e-5)
    assert table["lo"].to_list()[0] == 1
    assert table["hi"].to_list()[0] == 3
    assert table["hi"][2] == table["lo"][2]
    assert table["pool_index"].to_list() == [None, None, None]
    assert table["hide_rows"].to_list() == [[], [], []]


def test_top_lists_order_by_score_and_fill_the_molecule_without_candidates() -> None:
    table = pl.DataFrame({"question": [0, 1], "molecule_id": ["m1", "m2"]})
    scored = pl.DataFrame(
        {"question": [0, 0, 0], "pool_index": [5, 6, 7], "blend": [0.1, 0.3, 0.2]}
    )
    smiles = np.array([f"S{i}" for i in range(8)])
    assert top_lists(scored, table, smiles) == {
        "m1": ["S6", "S7", "S5"],
        "m2": [NO_CANDIDATE],
    }


def test_top_lists_keep_at_most_25() -> None:
    table = pl.DataFrame({"question": [0], "molecule_id": ["m1"]})
    scored = pl.DataFrame(
        {
            "question": [0] * 30,
            "pool_index": list(range(30)),
            "blend": [float(i) for i in range(30)],
        }
    )
    lists = top_lists(scored, table, np.array([f"S{i}" for i in range(30)]))
    assert len(lists["m1"]) == 25
    assert lists["m1"][0] == "S29"


def test_check_lists_rejects_duplicates_and_empty_lists() -> None:
    check_lists({"m1": ["a", "b"]})
    with pytest.raises(ValueError, match="m1"):
        check_lists({"m1": ["a", "a"]})
    with pytest.raises(ValueError, match="m1"):
        check_lists({"m1": []})


def test_generating_model_is_the_one_of_the_run_that_made_the_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runs, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(infer, "ARTIFACTS", tmp_path)
    for name in ("a/forward/fold0", "a/b/generated", "a/b/c/forward/fold0"):
        (tmp_path / name).mkdir(parents=True)
    for name in (
        "a/forward/fold0/model.pt",
        "a/b/generated/molecules.parquet",
        "a/b/c/forward/fold0/model.pt",
    ):
        (tmp_path / name).touch()
    assert generating_files("a/b/c/d", 0) == (
        tmp_path / "a/b/config.json",
        tmp_path / "a/forward/fold0/model.pt",
    )


def test_generating_model_is_the_packed_one_without_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(infer, "ARTIFACTS", tmp_path)
    (tmp_path / GENERATING).mkdir()
    assert generating_files("", 0) == (
        tmp_path / GENERATING / "config.json",
        tmp_path / GENERATING / "forward/fold0/model.pt",
    )


def test_insert_at_keeps_a_structure_already_above_the_slot() -> None:
    items = ["A", "B", "C", "D"]
    assert infer.insert_at(items, list("abcd"), "B2", "b", 3) == "kept"
    assert items == ["A", "B", "C", "D"]


def test_insert_at_moves_a_structure_below_the_slot_up_to_it() -> None:
    items = ["A", "B", "C", "D"]
    assert infer.insert_at(items, list("abcd"), "D2", "d", 2) == "moved"
    assert items == ["A", "D2", "B", "C"]


def test_insert_at_inserts_and_drops_the_last_of_a_full_list() -> None:
    items = [f"S{i}" for i in range(infer.TOP_K)]
    keys = [f"k{i}" for i in range(infer.TOP_K)]
    assert infer.insert_at(items, keys, "X", "x", 3) == "inserted"
    assert items[:4] == ["S0", "S1", "X", "S2"]
    assert len(items) == infer.TOP_K and items[-1] == f"S{infer.TOP_K - 2}"


def test_insert_at_appends_to_a_list_shorter_than_the_slot() -> None:
    items = ["A"]
    assert infer.insert_at(items, ["a"], "X", "x", 3) == "inserted"
    assert items == ["A", "X"]
