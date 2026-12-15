import numpy as np
import polars as pl
import pytest
import torch
from torch import nn

from experiments.v126.config import Config
from experiments.v126.forward import (
    ForwardModel,
    Prepared,
    Targets,
    contrast_loss,
    fragment_batches,
    fragment_explained,
    make_conditions,
    make_isomers,
    make_sampler,
    mean_overlaps,
    overlap,
    pair_attention,
    peak_ceiling,
    slot_probabilities,
    target_peaks,
    training_groups,
)
from experiments.v126.spectra import Peaks
from experiments.v126.structures import N_KINDS

from .test_structures import as_structures


def test_slot_probabilities_sum_to_one_per_pair() -> None:
    logits = torch.tensor([0.0, 1.0, 5.0, 5.0])
    pair = torch.tensor([0, 0, 1, 1])
    probability = slot_probabilities(logits, pair, 2)
    assert probability[:2].sum().item() == pytest.approx(1.0)
    assert probability[2].item() == pytest.approx(0.5)


def test_overlap_is_one_for_a_perfect_prediction_and_zero_when_nothing_matches() -> (
    None
):
    owner = torch.tensor([0, 0, 1, 1])
    target_mz = torch.tensor([100.0, 200.0, 100.0, 200.0], dtype=torch.float64)
    share = torch.tensor([0.25, 0.75, 0.25, 0.75])
    probability = torch.tensor([0.25, 0.75, 1.0])
    mz = torch.tensor([100.001, 199.999, 300.0], dtype=torch.float64)
    pair = torch.tensor([0, 0, 1])
    values = overlap(probability, mz, pair, owner, target_mz, share, 2, 0.01)
    assert values[0].item() == pytest.approx(1.0, abs=1e-3)
    assert values[1].item() == pytest.approx(0.0, abs=1e-3)


def test_overlap_handles_a_single_peak_and_no_peaks_at_all() -> None:
    probability = torch.tensor([1.0])
    mz = torch.tensor([100.001], dtype=torch.float64)
    pair = torch.tensor([0])
    single = overlap(
        probability,
        mz,
        pair,
        torch.tensor([0]),
        torch.tensor([100.0], dtype=torch.float64),
        torch.tensor([1.0]),
        1,
        0.01,
    )
    assert single.item() == pytest.approx(1.0, abs=1e-3)
    empty = overlap(
        probability,
        mz,
        pair,
        torch.zeros(0, dtype=torch.long),
        torch.zeros(0, dtype=torch.float64),
        torch.zeros(0),
        1,
        0.01,
    )
    assert empty.item() == 0.0


def test_target_peaks_drop_the_precursor_and_sum_to_one() -> None:
    peaks = Peaks(
        np.array([0, 3]),
        np.array([100.0, 200.0, 300.0], dtype=np.float32),
        np.array([1.0, 1.0, 1.0], dtype=np.float32),
    )
    target = target_peaks(peaks, np.array([300.5]), 1.6)
    assert target.mz.tolist() == [100.0, 200.0]
    assert target.intensity.tolist() == pytest.approx([0.5, 0.5])


def test_training_groups_keep_the_order_of_the_rows() -> None:
    meta = pl.DataFrame(
        {
            "key": ["c", "a", "b", "a", "d"],
            "lib": ["enveda-180", "other", "enveda-180", "enveda-180", "other"],
        }
    )
    pool = pl.DataFrame(
        {"key": ["a", "b", "c", "d"], "in_coconut": [True, False, False, False]}
    )
    groups = training_groups(meta, pool, np.array([4, 3, 2, 1, 0]))
    assert groups.tolist() == [1, 0, 2, 0, 2]


def test_sampler_follows_the_shares_and_stays_inside_each_group() -> None:
    torch.manual_seed(0)
    rows = np.array([10, 11, 20, 30, 31, 32])
    group = np.array([0, 0, 1, 2, 2, 2])
    drawn = make_sampler(rows, group, (0.5, 0.5, 0.0), "cpu").draw(10_000)
    counts = {int(row): int((drawn == row).sum()) for row in drawn.unique()}
    assert set(counts) == {10, 11, 20}
    assert counts[20] == pytest.approx(5000, abs=300)
    assert counts[10] == pytest.approx(2500, abs=300)
    assert counts[11] == pytest.approx(2500, abs=300)


def test_isomers_are_other_structures_of_the_same_formula() -> None:
    torch.manual_seed(0)
    formula = np.array(["A", "B", "A", "C", "A", "B"])
    isomers = make_isomers(formula, np.ones(6, dtype=bool), "cpu")
    assert isomers.count.tolist() == [3, 2, 3, 1, 3, 2]
    drawn = isomers.sample(torch.tensor([0, 2, 4, 1, 5]), 200)
    assert set(drawn[0].tolist()) == {2, 4}
    assert set(drawn[1].tolist()) == {0, 4}
    assert set(drawn[2].tolist()) == {0, 2}
    assert set(drawn[3].tolist()) == {5}
    assert set(drawn[4].tolist()) == {1}


def test_isomers_leave_out_structures_outside_the_mask() -> None:
    formula = np.array(["A", "A", "A", "B"])
    isomers = make_isomers(formula, np.array([True, False, True, True]), "cpu")
    assert isomers.count.tolist() == [2, 0, 2, 1]
    assert set(isomers.sample(torch.tensor([0]), 50).flatten().tolist()) == {2}


def test_contrast_loss_is_small_when_the_answer_stands_out() -> None:
    negative = torch.tensor([[0.3, 0.3]])
    good = contrast_loss(torch.tensor([0.8]), negative, 0.05)
    bad = contrast_loss(torch.tensor([0.1]), negative, 0.05)
    assert good.item() < 1e-3
    assert bad.item() > 1.0


def condition_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "adduct": ["[M+H]+", "[M+Na]+", "[M-H]-"],
            "mode": ["positive", "positive", "negative"],
            "family": ["timsTOF", "tof", "orbitrap"],
            "precursor_mz": [47.05, 69.03, 45.03],
            "ce": [20.0, None, 40.0],
        }
    )


def test_conditions_hold_both_charge_carriers() -> None:
    conditions = make_conditions(condition_frame(), "cpu")
    assert conditions.carrier[0].item() == pytest.approx(conditions.proton[0].item())
    assert conditions.carrier[1].item() == pytest.approx(22.989218)
    assert conditions.proton[2].item() < 0
    assert conditions.instrument.tolist() == [1, 0, 0]
    assert conditions.numeric[1, 2].item() == 1.0


def test_model_places_slots_at_the_computed_mass_and_drops_duplicate_carriers() -> None:
    cfg = Config(
        forward_dim=16, forward_layers=1, forward_blocks=1, forward_dropout=0.0
    )
    structures = as_structures(["CCO", "CCC"])
    model = ForwardModel(cfg).eval()
    conditions = make_conditions(condition_frame(), "cpu")
    with torch.no_grad():
        logits, mz, pair = model(structures, torch.tensor([0, 0, 1]), conditions)
    n_fragments = int(structures.fragment_offsets[1] - structures.fragment_offsets[0])
    n_other = int(structures.fragment_offsets[2] - structures.fragment_offsets[1])
    # [M+H]+ と [M-H]- は運び手が 1 つなので枠は 5 通り、[M+Na]+ は 10 通り
    assert int((pair == 0).sum()) == n_fragments * 5
    assert int((pair == 1).sum()) == n_fragments * 10
    assert int((pair == 2).sum()) == n_other * 5
    assert len(logits) == len(mz)
    # 最初の断片（メチル基）に水素のずれ 0 とプロトンを足した m/z がある
    assert np.isclose(mz[pair == 0].numpy(), 15.0235 + 1.00728, atol=1e-3).any()


def test_peak_ceiling_counts_the_intensity_the_slots_can_reach() -> None:
    # メチル基にプロトンを足すと 16.0308。999.5 に届く断片はない
    data = Prepared(
        as_structures(["CCO"]),
        make_conditions(pl.concat([condition_frame().head(1)] * 3), "cpu"),
        Targets(
            torch.tensor([0, 1, 2, 4]),
            torch.tensor([16.0308, 999.5, 16.0308, 999.5]),
            torch.tensor([1.0, 1.0, 0.25, 0.75]),
        ),
        torch.tensor([0, 0, 0]),
    )
    values = peak_ceiling(data, np.array([0, 1, 2]), 0.01, "cpu")
    assert values.tolist() == pytest.approx([1.0, 0.0, 0.5])


def test_fragment_explained_weights_by_error_and_leaves_out_far_hydrogen_shifts() -> (
    None
):
    # メチル基にプロトンを足すと 16.0308。水素 2 個のずれの 18.0465 は数えず、16.0348 は誤差で薄める
    data = Prepared(
        as_structures(["CCO"]),
        make_conditions(pl.concat([condition_frame().head(1)] * 5), "cpu"),
        Targets(
            torch.tensor([0, 1, 3, 3, 4, 5]),
            torch.tensor([16.0308, 16.0308, 999.5, 18.0465, 16.0348]),
            torch.tensor([1.0, 0.25, 0.75, 1.0, 1.0]),
        ),
        torch.tensor([0, 0, 0, 0, 0]),
    )
    explained, counted = fragment_explained(
        data, np.arange(5), np.zeros(5, dtype=np.int64), 0.01, 1000, "cpu"
    )
    assert explained[[0, 1, 3]] == pytest.approx([1.0, 0.25, 0.0], abs=1e-3)
    assert counted[[0, 1, 3]] == pytest.approx([1.0, 0.5, 0.0], abs=1e-3)
    assert np.isnan(explained[2]) and np.isnan(counted[2])
    assert explained[4] == pytest.approx(np.exp(-1), abs=0.02)


def test_fragment_batches_stay_within_the_limits_and_cover_every_pair() -> None:
    sizes = np.array([100, 100, 500, 900, 10, 10, 10])
    batches = fragment_batches(sizes, 600, max_pairs=2)
    assert batches == [(0, 2), (2, 3), (3, 4), (4, 6), (6, 7)]
    assert fragment_batches(sizes, 10_000) == [(0, 7)]


def test_mean_overlaps_do_not_depend_on_the_batches() -> None:
    torch.manual_seed(0)
    cfg = Config(
        forward_dim=16, forward_layers=1, forward_blocks=1, forward_dropout=0.0
    )
    structures = as_structures(["CCO", "CCC"])
    conditions = make_conditions(condition_frame(), "cpu")
    data = Prepared(
        structures,
        conditions,
        Targets(
            torch.tensor([0, 2, 3, 4]),
            torch.tensor([16.03, 31.02, 16.03, 31.02]),
            torch.tensor([0.5, 0.5, 1.0, 1.0]),
        ),
        torch.tensor([0, 0, 0]),
    )
    model = ForwardModel(cfg).eval()
    rows = np.array([0, 1])
    together = mean_overlaps(model, data, rows, 0.02, 1_000_000, "cpu")
    apart = mean_overlaps(model, data, rows, 0.02, 1, "cpu")
    assert together.shape == (2,)
    assert together == pytest.approx(apart, abs=1e-5)


def test_the_model_can_learn_a_spectrum() -> None:
    torch.manual_seed(0)
    cfg = Config(
        forward_dim=32, forward_layers=1, forward_blocks=1, forward_dropout=0.0
    )
    structures = as_structures(["CCO"])
    model = ForwardModel(cfg)
    conditions = make_conditions(condition_frame().head(1), "cpu")
    target_mz = torch.tensor([16.03, 31.02], dtype=torch.float64)
    share = torch.tensor([0.5, 0.5])
    owner = torch.tensor([0, 0])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        logits, mz, pair = model(structures, torch.tensor([0]), conditions)
        value = overlap(
            slot_probabilities(logits, pair, 1),
            mz,
            pair,
            owner,
            target_mz,
            share,
            1,
            0.02,
        )
        optimizer.zero_grad()
        (1 - value.mean()).backward()
        optimizer.step()
    assert value.item() > 0.8


def test_intact_adds_the_whole_molecule_as_one_more_fragment() -> None:
    cfg = Config(
        forward_dim=16,
        forward_layers=1,
        forward_blocks=1,
        forward_dropout=0.0,
        forward_intact=True,
    )
    structures = as_structures(["CCO", "CCC"])
    model = ForwardModel(cfg).eval()
    conditions = make_conditions(condition_frame(), "cpu")
    with torch.no_grad():
        _, mz, pair = model(structures, torch.tensor([0, 0, 1]), conditions)
    n_fragments = int(structures.fragment_offsets[1] - structures.fragment_offsets[0])
    n_other = int(structures.fragment_offsets[2] - structures.fragment_offsets[1])
    assert int((pair == 0).sum()) == (n_fragments + 1) * 5
    assert int((pair == 2).sum()) == (n_other + 1) * 5
    # 構造の質量（as_structures では CCO を 46.0 とする）にプロトンを足した m/z
    assert np.isclose(mz[pair == 0].numpy(), 46.0 + 1.00728, atol=1e-3).any()
    assert model.kind.num_embeddings == N_KINDS + 1
    assert ForwardModel(Config(forward_dim=16)).kind.num_embeddings == N_KINDS


def test_pair_attention_matches_one_pair_at_a_time() -> None:
    torch.manual_seed(0)
    layer = nn.TransformerEncoderLayer(
        8, 2, 16, 0.0, batch_first=True, norm_first=True
    ).eval()
    sizes = torch.tensor([3, 0, 5, 1, 2])
    h = torch.randn(int(sizes.sum()), 8)
    starts = (torch.cumsum(sizes, 0) - sizes).tolist()
    with torch.no_grad():
        # 上限 6 なら、断片の数が 1 と 2、3、5 の組の 3 つの束に分かれる
        together = pair_attention(layer, h, sizes, tokens=6)
        apart = torch.cat(
            [
                layer(h[start : start + size][None])[0]
                for start, size in zip(starts, sizes.tolist(), strict=True)
                if size > 0
            ]
        )
    assert torch.allclose(together, apart, atol=1e-5)


def test_attention_and_intact_keep_the_pairs_apart_across_batches() -> None:
    torch.manual_seed(0)
    cfg = Config(
        forward_dim=16,
        forward_layers=1,
        forward_blocks=1,
        forward_dropout=0.0,
        forward_attention_layers=1,
        forward_intact=True,
    )
    data = Prepared(
        as_structures(["CCO", "CCC"]),
        make_conditions(condition_frame(), "cpu"),
        Targets(
            torch.tensor([0, 2, 3, 4]),
            torch.tensor([16.03, 31.02, 16.03, 31.02]),
            torch.tensor([0.5, 0.5, 1.0, 1.0]),
        ),
        torch.tensor([0, 0, 0]),
    )
    model = ForwardModel(cfg).eval()
    rows = np.array([0, 1])
    together = mean_overlaps(model, data, rows, 0.02, 1_000_000, "cpu")
    apart = mean_overlaps(model, data, rows, 0.02, 1, "cpu")
    assert together == pytest.approx(apart, abs=1e-5)
