import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from experiments.v126.chem import plain_key
from experiments.v126.fingerprints import N_BITS, morgan_chunk
from experiments.v126.pubchem import (
    SeedRecords,
    SeedTable,
    fused_sum,
    pick_rows,
    popularity_of,
    read_window,
    row_key,
    similarity_to,
    smiles_of,
    weighted_sum,
)

GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def make_table(smiles: list[str], masses: list[float]) -> SeedTable:
    """SMILES ごとの 4096 ビットの指紋で表を作る。"""
    parts = [
        np.array(
            list(GENERATOR.GetFingerprint(Chem.MolFromSmiles(text)).GetOnBits()),
            dtype=np.int16,
        )
        for text in smiles
    ]
    data = [text.encode() for text in smiles]
    return SeedTable(
        mass=np.array(masses),
        offsets=np.r_[0, np.cumsum([len(part) for part in parts])],
        bits=np.concatenate(parts),
        smiles_offsets=np.r_[0, np.cumsum([len(item) for item in data])],
        smiles_bytes=np.frombuffer(b"".join(data), dtype=np.uint8),
    )


def test_row_key_equals_the_morgan_row_of_the_same_structure() -> None:
    smiles = ["CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1"]
    window = read_window(make_table(smiles, [1.0, 2.0, 3.0]), 0, 3)
    for row, packed in enumerate(morgan_chunk(smiles)):
        assert row_key(window, row) == packed.tobytes()


def test_weighted_sum_adds_the_weights_of_the_folded_bits() -> None:
    table = SeedTable(
        mass=np.array([1.0, 2.0]),
        offsets=np.array([0, 2, 3]),
        bits=np.array([3, N_BITS + 5, 7], dtype=np.int16),
        smiles_offsets=np.zeros(3, dtype=np.int64),
        smiles_bytes=np.zeros(0, dtype=np.uint8),
    )
    weights = np.zeros(N_BITS)
    weights[[3, 5, 7]] = [1.0, 10.0, 100.0]
    assert weighted_sum(read_window(table, 0, 2), weights).tolist() == [11.0, 100.0]


def test_fused_sum_puts_both_scores_on_the_same_scale_before_adding() -> None:
    # 4 行。3 行目は ON ビットがなく（読めなかった構造）、平均と標準偏差に入らない
    table = SeedTable(
        mass=np.arange(4.0),
        offsets=np.array([0, 1, 2, 2, 3]),
        bits=np.array([0, 1, 2], dtype=np.int16),
        smiles_offsets=np.zeros(5, dtype=np.int64),
        smiles_bytes=np.zeros(0, dtype=np.uint8),
    )
    first, second = np.zeros(N_BITS), np.zeros(N_BITS)
    # 1 つ目の点は 0 番の行、2 つ目の点は 3 番の行が高い。大きさは 1,000 倍違う
    first[[0, 1, 2]] = [3000.0, 0.0, 0.0]
    second[[0, 1, 2]] = [0.0, 0.0, 3.0]
    scores = fused_sum(read_window(table, 0, 4), first, second)
    assert scores[0] == pytest.approx(scores[3])
    assert scores[1] < scores[0]
    # 大きさをそろえないと、1 つ目の点だけで決まる
    assert scores[3] > scores[1]


def test_similarity_to_is_the_tanimoto_with_the_target() -> None:
    table = SeedTable(
        mass=np.array([1.0, 2.0]),
        offsets=np.array([0, 2, 4]),
        bits=np.array([1, 2, 2, 3], dtype=np.int16),
        smiles_offsets=np.zeros(3, dtype=np.int64),
        smiles_bytes=np.zeros(0, dtype=np.uint8),
    )
    on = np.zeros(N_BITS)
    on[[1, 2]] = 1.0
    found = similarity_to(read_window(table, 0, 2), on)
    assert found.tolist() == [1.0, pytest.approx(1 / 3)]


def test_pick_rows_merges_same_structures_and_skips_known_keys() -> None:
    # 行 0 と行 1 は立体だけ違う。行 2 と行 3 は互変異性体で、指紋は違うがキーは同じ
    smiles = ["C[C@H](N)O", "C[C@@H](N)O", "CC(=O)NC", "CC(O)=NC", "CCCO", "CCCCO"]
    table = make_table(smiles, [1.0] * 6)
    window = read_window(table, 0, 6)
    scores = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    assert pick_rows(table, window, scores, 3, set()).tolist() == [0, 2, 4]
    known = {plain_key(Chem.MolFromSmiles("CC(O)=NC"))}
    assert pick_rows(table, window, scores, 2, known).tolist() == [0, 4]


def test_pick_rows_keeps_only_allowed_rows_and_returns_table_rows() -> None:
    smiles = ["CCO", "CCCO", "CCCCO", "CCCCCO"]
    table = make_table(smiles, [1.0] * 4)
    window = read_window(table, 1, 4)
    allowed = np.array([False, True, True])
    picked = pick_rows(table, window, np.array([3.0, 2.0, 1.0]), 1, set(), allowed)
    assert picked.tolist() == [2]


def test_pick_rows_counts_only_accepted_structures() -> None:
    smiles = ["CCO", "CCCO", "CCCCO"]
    table = make_table(smiles, [1.0] * 3)
    window = read_window(table, 0, 3)
    picked = pick_rows(
        table,
        window,
        np.array([3.0, 2.0, 1.0]),
        1,
        set(),
        accept=lambda mol: mol.GetNumAtoms() > 3,
    )
    assert picked.tolist() == [1]


def test_pick_rows_skips_structures_without_bits() -> None:
    data = b"CCO"
    table = SeedTable(
        mass=np.array([1.0, 2.0]),
        offsets=np.array([0, 0, 1]),
        bits=np.array([3], dtype=np.int16),
        smiles_offsets=np.array([0, 0, 3]),
        smiles_bytes=np.frombuffer(data, dtype=np.uint8),
    )
    window = read_window(table, 0, 2)
    assert pick_rows(table, window, np.array([9.0, 1.0]), 2, set()).tolist() == [1]


def test_smiles_of_reads_the_rows() -> None:
    table = make_table(["CCO", "c1ccccc1"], [1.0, 2.0])
    assert smiles_of(table, np.array([1, 0])) == ["c1ccccc1", "CCO"]


def test_popularity_adds_the_logs_of_both_counts_for_the_rows_asked() -> None:
    records = SeedRecords(
        sid=np.array([0, 1, 9, 99], dtype=np.uint16),
        pmid=np.array([0, 0, 1, 9], dtype=np.uint16),
    )
    assert popularity_of(records, 1, 4) == pytest.approx(
        [np.log(2), np.log(10) + np.log(2), np.log(100) + np.log(10)]
    )
