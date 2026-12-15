import numpy as np
import polars as pl
import pytest
import torch

from experiments.v126.config import Config
from experiments.v126.cross import (
    CrossModel,
    batch_scores,
    build_decoys,
    listwise_loss,
    within_budget,
    xe_table,
)
from experiments.v126.forward import Prepared, Targets, make_conditions

from .test_forward import condition_frame
from .test_structures import as_structures

SMALL = Config(
    forward_dim=32,
    forward_layers=1,
    forward_blocks=1,
    forward_dropout=0.0,
    cross_layers=1,
    tolerance=0.02,
)


def packed(*rows: list[int]) -> np.ndarray:
    """ビットの番号の並びを、64 個ずつ詰めた指紋にする。"""
    bits = np.zeros((len(rows), 1), dtype=np.uint64)
    for i, row in enumerate(rows):
        for bit in row:
            bits[i, 0] |= np.uint64(1 << bit)
    return bits


def tiny_data() -> Prepared:
    # CCO（番号 0）の CH2OH にプロトンを足すと 32.026、メチル基は 16.031。999.5 に届く断片はない
    return Prepared(
        as_structures(["CCO", "CCC"]),
        make_conditions(pl.concat([condition_frame().head(1)] * 3), "cpu"),
        Targets(
            torch.tensor([0, 2, 3, 3]),
            torch.tensor([16.0308, 32.0257, 999.5]),
            torch.tensor([0.5, 0.5, 1.0]),
        ),
        torch.tensor([0, 0, 0]),
    )


def test_decoys_come_from_the_window_nearest_fingerprint_first() -> None:
    mass = np.array([100.0, 100.0002, 100.0004, 100.0006, 100.5])
    bits = packed([0, 1, 2], [0, 1, 2, 3], [0, 9], [0, 1], [0, 1, 2])
    decoys = build_decoys(
        np.array([0]), mass, bits, np.ones(5, dtype=bool), 10.0, 2, "cpu"
    )
    # 4 番は指紋が同じでも窓の外。1 番（Tanimoto 0.75）、3 番（0.67）、2 番（0.25）の順
    assert decoys.hard.tolist() == [[1, 3]]
    assert decoys.members[decoys.lo[0] : decoys.hi[0]].tolist() == [0, 1, 2, 3]


def test_decoys_skip_structures_outside_the_allowed_set_and_truths_without_any() -> (
    None
):
    mass = np.array([100.0, 100.0002, 100.0004, 300.0])
    bits = packed([0, 1], [0, 1], [0], [5])
    allowed = np.array([True, False, True, True])
    decoys = build_decoys(np.array([0, 3]), mass, bits, allowed, 10.0, 2, "cpu")
    # 0 番の偽候補は 2 番だけで、足りない分は空き。3 番は窓にほかの構造がないので使えない
    assert decoys.hard.tolist() == [[2, -1]]
    assert decoys.slot.tolist() == [0, -1, -1, -1]


def test_draw_does_not_use_empty_slots_or_repeats_of_the_truth_and_earlier_candidates() -> (
    None
):
    mass = np.array([100.0, 100.0002, 100.0004])
    decoys = build_decoys(
        np.array([0]),
        mass,
        packed([0], [0], [1]),
        np.ones(3, dtype=bool),
        10.0,
        3,
        "cpu",
    )
    torch.manual_seed(0)
    candidates, valid = decoys.draw(torch.tensor([0, 0, 0, 0]), 4)
    assert candidates[:, 0].tolist() == [0, 0, 0, 0]
    assert candidates[:, 1:4].tolist() == [[1, 2, -1]] * 4
    # 無作為に引いた 4 個は、正解か hard の 2 個のどれかと同じなので、どれも使わない
    assert valid.tolist() == [[True, True, True, False, False, False, False, False]] * 4


def test_listwise_loss_leaves_out_unused_candidates() -> None:
    scores = torch.tensor([[1.0, 9.0, 0.0], [0.0, 9.0, 1.0]])
    valid = torch.tensor([[True, False, True], [True, False, True]])
    loss, hit = listwise_loss(scores, valid)
    expected = (np.log(1 + np.exp(-1.0)) + np.log(1 + np.exp(1.0))) / 2
    assert loss.item() == pytest.approx(expected, abs=1e-5)
    assert hit.item() == pytest.approx(0.5)


def test_within_budget_keeps_the_questions_that_fit_and_at_least_one() -> None:
    sizes = torch.tensor([[10, 10], [10, 10], [10, 10]])
    valid = torch.tensor([[True, True], [True, False], [True, True]])
    assert within_budget(sizes, valid, 30) == 2
    assert within_budget(sizes, valid, 50) == 3
    assert within_budget(sizes, valid, 5) == 1


def test_scores_do_not_depend_on_the_other_pairs_in_the_batch() -> None:
    torch.manual_seed(0)
    data = tiny_data()
    model = CrossModel(SMALL).eval()
    rows = torch.tensor([0, 1, 2])
    structure = torch.tensor([0, 1, 0])
    with torch.no_grad():
        together = model(
            data.structures,
            structure,
            data.conditions.take(rows),
            data.targets.take(rows),
        )
        alone = torch.cat(
            [
                model(
                    data.structures,
                    structure[i : i + 1],
                    data.conditions.take(rows[i : i + 1]),
                    data.targets.take(rows[i : i + 1]),
                )
                for i in range(3)
            ]
        )
    # 2 番のスペクトルにはピークがなく、分子の token だけで点が出る
    assert torch.isfinite(together).all()
    assert together.tolist() == pytest.approx(alone.tolist(), abs=1e-5)


def test_the_model_learns_to_prefer_the_structure_that_explains_the_peaks() -> None:
    torch.manual_seed(0)
    data = tiny_data()
    model = CrossModel(SMALL)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    rows = torch.tensor([0])
    candidates = torch.tensor([[0, 1]])
    valid = torch.ones(1, 2, dtype=torch.bool)
    for _ in range(60):
        loss, _ = listwise_loss(
            batch_scores(model, data, rows, candidates, valid), valid
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    scores = batch_scores(model.eval(), data, rows, candidates, valid)
    assert scores[0, 0].item() > scores[0, 1].item() + 1.0


def test_xe_table_takes_the_mean_and_the_maximum_over_the_spectra() -> None:
    torch.manual_seed(0)
    data = tiny_data()
    made = as_structures(["CCC", "CCO"])
    model = CrossModel(SMALL).eval()
    items = pl.DataFrame({"question": [7], "candidates": [[1, 0, 3]], "rows": [[0, 1]]})
    table = xe_table(
        model,
        data.conditions,
        data.targets,
        items,
        [(0, data.structures), (2, made)],
        1_000_000,
        "cpu",
    )
    assert table.columns == ["question", "pool_index", "xe_mean", "xe_max"]
    assert table["question"].to_list() == [7, 7, 7]
    assert table["pool_index"].to_list() == [1, 0, 3]
    with torch.no_grad():
        rows = torch.tensor([0, 1])
        known = model(
            data.structures,
            torch.tensor([0, 0]),
            data.conditions.take(rows),
            data.targets.take(rows),
        )
        other = model(
            made,
            torch.tensor([1, 1]),
            data.conditions.take(rows),
            data.targets.take(rows),
        )
    # 候補の表の続きの 3 番は made の 1 番
    assert table["xe_mean"][1] == pytest.approx(known.mean().item(), abs=1e-5)
    assert table["xe_max"][1] == pytest.approx(known.max().item(), abs=1e-5)
    assert table["xe_mean"][2] == pytest.approx(other.mean().item(), abs=1e-5)
