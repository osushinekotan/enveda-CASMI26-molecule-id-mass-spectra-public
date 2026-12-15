import numpy as np
import polars as pl
import pytest

from experiments.v126.analog import (
    N_KEPT,
    Neighbors,
    analog_columns,
    analog_table,
    find_neighbors,
    question_analogs,
    representatives,
    tanimoto,
)
from experiments.v126.fingerprints import morgan_chunk
from experiments.v126.spectra import Peaks


def test_morgan_chunk_gives_words_that_tanimoto_can_compare() -> None:
    bits = morgan_chunk(["CCO", "CCO", "c1ccccc1"])
    assert bits.shape == (3, 32)
    values = tanimoto(bits[:1], bits)
    assert values[0, 1] == pytest.approx(1.0)
    assert values[0, 2] == 0.0


def peaks_of(spectra: list[list[tuple[float, float]]]) -> Peaks:
    lengths = [len(item) for item in spectra]
    return Peaks(
        np.r_[0, np.cumsum(lengths)],
        np.array([mz for item in spectra for mz, _ in item], dtype=np.float32),
        np.array([value for item in spectra for _, value in item], dtype=np.float32),
    )


def test_representatives_keep_one_spectrum_per_structure_and_polarity() -> None:
    meta = pl.DataFrame(
        {
            "row": [0, 1, 2, 3, 4, 5],
            "mode": ["positive"] * 5 + ["negative"],
            "family": ["orbitrap", "timsTOF", "low_res", "tof", "tof", "tof"],
            "n_peaks": [50, 5, 90, 10, 20, 10],
        }
    )
    pool_index = np.array([7, 7, 8, 9, -1, 7])
    # 構造 7 の positive は timsTOF を選び、構造 8 は低分解能しかなく、行 4 は候補の表にない
    assert representatives(meta, pool_index).tolist() == [1, 3, 5]


def search(
    query: Peaks, library: Peaks, library_precursor: list[float], mass: list[float]
) -> Neighbors:
    n = len(library)
    return find_neighbors(
        query,
        np.array([0]),
        np.array([300.0]),
        np.array([False]),
        np.array([300.0]),
        library,
        np.arange(n),
        np.array(library_precursor),
        np.zeros(n, dtype=bool),
        np.array(mass),
        "cpu",
    )


def test_neighbors_take_the_larger_of_the_mz_and_the_neutral_loss_cosine() -> None:
    query = peaks_of([[(100.0, 0.5), (200.0, 0.5)]])
    library = peaks_of(
        [
            [(100.0, 0.5), (200.0, 0.5)],
            # 同じ部分構造が抜けて、全部のピークが 14 Da 重い分子
            [(114.0, 0.5), (214.0, 0.5)],
            [(150.0, 1.0)],
        ]
    )
    found = search(query, library, [300.0, 314.0, 300.0], [300.0, 314.0, 300.0])
    assert found.reference.shape == (1, N_KEPT)
    assert found.reference[0, :2].tolist() in ([0, 1], [1, 0])
    assert found.similarity[0, :2] == pytest.approx([1.0, 1.0])
    assert found.similarity[0, 2] == 0.0


def test_neighbors_skip_masses_outside_the_span_and_the_other_polarity() -> None:
    query = peaks_of([[(100.0, 1.0)]])
    library = peaks_of([[(100.0, 1.0)], [(100.0, 1.0)]])
    found = find_neighbors(
        query,
        np.array([0]),
        np.array([300.0]),
        np.array([False]),
        np.array([300.0]),
        library,
        np.array([0, 1]),
        np.array([300.0, 300.0]),
        np.array([False, True]),
        np.array([900.0, 300.0]),
        "cpu",
    )
    assert (found.similarity == 0).all()


def test_question_analogs_merge_spectra_and_leave_out_hidden_rows() -> None:
    neighbors = Neighbors(
        np.array([10, 11]),
        np.array([[5, 6, 7], [6, 8, -1]]),
        np.array([[0.9, 0.2, 0.5], [0.8, 0.1, 0.0]], dtype=np.float32),
    )
    reference, similarity = question_analogs(
        neighbors, np.array([10, 11]), np.array([5])
    )
    assert reference.tolist() == [6, 7, 8]
    assert similarity == pytest.approx([0.8, 0.5, 0.1])


def test_tanimoto_counts_shared_bits() -> None:
    a = np.array([[0b1100, 0], [0, 0]], dtype=np.uint64)
    b = np.array([[0b0110, 0]], dtype=np.uint64)
    assert tanimoto(a, b).ravel().tolist() == pytest.approx([1 / 3, 0.0])


def test_columns_do_not_count_the_candidate_itself() -> None:
    bits = np.array([[0b11], [0b11], [0b01]], dtype=np.uint64)
    out = analog_columns(
        bits[:2],
        np.array([0, 1]),
        bits[[0, 2]],
        np.array([0, 2]),
        np.array([1.0, 0.5]),
    )
    # 候補 0 は一番似た類似構造そのもので、残りは候補 2 だけ
    assert out["analog_max"][0] == pytest.approx(0.5 * 0.5**3)
    assert out["analog_wmean"][0] == pytest.approx(0.5)
    assert np.isnan(out["analog_top"][0])
    # 候補 1 は両方を数える
    assert out["analog_max"][1] == pytest.approx(1.0)
    assert out["analog_sum"][1] == pytest.approx(1.0 + 0.5 * 0.5**3)
    assert out["analog_top"][1] == pytest.approx(1.0)
    assert out["analog_top_sim"].tolist() == [1.0, 1.0]


def test_columns_are_missing_without_analogs() -> None:
    bits = np.array([[1]], dtype=np.uint64)
    out = analog_columns(
        bits,
        np.array([0]),
        np.zeros((0, 1), dtype=np.uint64),
        np.zeros(0, dtype=np.int64),
        np.zeros(0),
    )
    assert all(np.isnan(values[0]) for values in out.values())


def test_analog_table_leaves_out_relatives_of_the_answer_on_request() -> None:
    bits = np.array([[0b1111], [0b1110], [0b0001], [0b0011]], dtype=np.uint64)
    neighbors = Neighbors(
        np.array([7]), np.array([[100, 101]]), np.array([[1.0, 0.5]], dtype=np.float32)
    )
    pool_index = np.full(102, -1)
    pool_index[100] = 1
    pool_index[101] = 2
    items = pl.DataFrame(
        {
            "question": [0, 1],
            "rows": [[7], [7]],
            "hide_rows": [[], []],
            "candidates": [[3], [3]],
            "answer": [-1, 0],
        },
        schema_overrides={"hide_rows": pl.List(pl.Int64)},
    )
    out = analog_table(items, neighbors, bits, pool_index, 0.7, n_jobs=1)
    # 問い 1 の正解（行 0）は行 1 と Tanimoto 0.75 なので、行 1 を類似構造から外す
    assert out["analog_top_sim"].to_list() == [1.0, 0.5]
