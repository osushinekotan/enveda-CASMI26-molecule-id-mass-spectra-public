"""異性体の cross-encoder。問いのスペクトルのピークと候補の断片を一緒に読み、（スペクトル、候補）の組ごとに 1 つの点を出す（docs/plan_public_495.md の段 2）。

候補の側は順方向モデルと同じ断片の状態を使う。断片の枠（運び手と水素のずれ）の m/z が実測のピークに合えば、その断片の状態をピークの token に足し、組ごとの Transformer でまとめる。
学習は listwise で、同じ窓の候補（正解、正解に指紋が近い候補、無作為の候補）の中から正解を当てる。
"""

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .fingerprints import MORGAN
from .forward import (
    ATTENTION_HEADS,
    HYDROGEN_SHIFTS,
    N_CARRIERS,
    Conditions,
    ForwardModel,
    Prepared,
    Targets,
    fragment_batches,
    learning_rate_factor,
    load_training,
    make_sampler,
    mixed_precision,
    nearest_peak,
    slot_positions,
    slot_probabilities,
    training_rows,
)
from .fznet import FOURIER_PERIODS
from .runs import find
from .structures import Structures

N_SLOTS = len(HYDROGEN_SHIFTS) * N_CARRIERS
# 確かめに使う、学習から外した分子のスペクトルの数
CHECK_SAMPLE = 2048
LOG_EVERY = 500


def fourier(value: Tensor, frequency: Tensor) -> Tensor:
    """値（Da）の、周期ごとの sin と cos。

    NOTE: 値 × 周波数を float32 のまま角度にすると、m/z が数百のとき短い周期の位相が崩れるので、float64 で周期の余りを取ってから角度にする
    """
    cycles = torch.frac(value.double().unsqueeze(-1) * frequency)
    phase = (cycles * (2 * math.pi)).float()
    return torch.cat([phase.sin(), phase.cos()], dim=-1)


class CrossModel(nn.Module):
    frequency: Tensor

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        dim = cfg.forward_dim
        self.base = ForwardModel(cfg)
        self.tolerance = cfg.tolerance
        self.register_buffer(
            "frequency", torch.from_numpy(1 / FOURIER_PERIODS), persistent=False
        )
        self.slot = nn.Embedding(N_SLOTS, dim)
        self.match = nn.Linear(2, dim)
        self.attend = nn.Linear(dim, 1)
        self.peak = nn.Sequential(
            nn.Linear(4 * len(FOURIER_PERIODS) + 1, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.explained = nn.Embedding(2, dim)
        self.molecule = nn.Linear(dim, dim)
        layer = nn.TransformerEncoderLayer(
            dim,
            ATTENTION_HEADS,
            2 * dim,
            cfg.forward_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, cfg.cross_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    def evidence(
        self,
        states: Tensor,
        masses: Tensor,
        pair: Tensor,
        condition: Conditions,
        targets: tuple[Tensor, Tensor, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """実測のピークごとの、合った断片の枠のまとめと、合った枠があるかどうか。"""
        owner, target_mz, _ = targets
        n_pairs, n_peaks = len(condition.adduct), len(target_mz)
        device = states.device
        # NOTE: 2 つの運び手が同じ質量なら、同じ枠を 2 回数えないように 2 つ目を外す（順方向モデルと同じ）
        same = (condition.carrier - condition.proton).abs() < 1e-6
        second = torch.arange(N_SLOTS, device=device) % N_CARRIERS == 1
        keep = ~(second[None, :] & same[pair][:, None])
        fragment, slot = keep.nonzero(as_tuple=True)
        slot_pair = pair[fragment]
        mz = slot_positions(
            masses, condition.carrier[pair], condition.proton[pair]
        ).flatten(1)[keep]
        probability = slot_probabilities(
            self.base.head(states)[keep], slot_pair, n_pairs
        )
        nearest, matched = nearest_peak(mz, slot_pair, owner, target_mz, self.tolerance)
        peak = nearest[matched]
        detail = torch.stack(
            [
                (mz[matched] - target_mz[peak]).float() / self.tolerance,
                probability[matched].clamp(min=1e-6).log() / 10,
            ],
            dim=1,
        )
        found = (
            states[fragment[matched]] + self.slot(slot[matched]) + self.match(detail)
        )
        # ピークごとに、合った枠を注意の重みで足す
        logit = self.attend(found).squeeze(-1)
        top = torch.full((n_peaks,), -torch.inf, device=device).scatter_reduce(
            0, peak, logit, "amax"
        )
        weight = (logit - top[peak]).exp()
        total = torch.zeros(n_peaks, device=device).index_add_(0, peak, weight)
        pooled = torch.zeros(n_peaks, found.shape[1], device=device).index_add_(
            0, peak, found * (weight / total[peak])[:, None]
        )
        explained = torch.zeros(n_peaks, dtype=torch.long, device=device)
        explained[peak] = 1
        return pooled, explained

    def forward(
        self,
        structures: Structures,
        structure: Tensor,
        condition: Conditions,
        targets: tuple[Tensor, Tensor, Tensor],
    ) -> Tensor:
        """組 i（構造 structure[i]、測定条件 condition[i]）の点。targets は組ごとの実測のピーク（Targets.take の形）。"""
        owner, target_mz, share = targets
        n_pairs = len(structure)
        device = structure.device
        with mixed_precision():
            states, masses, pair = self.base.states(structures, structure, condition)
        # NOTE: このあとの足し込み（index_add_ など）は精度を落とさずに計算するので、float32 に戻す
        states = states.float()
        pooled, explained = self.evidence(states, masses, pair, condition, targets)
        precursor = (condition.numeric[:, 0].double() * 1000)[owner]
        tokens = (
            self.peak(
                torch.cat(
                    [
                        fourier(target_mz, self.frequency),
                        fourier(precursor - target_mz, self.frequency),
                        share.float().sqrt().unsqueeze(-1),
                    ],
                    dim=-1,
                )
            )
            + pooled
            + self.explained(explained)
        )
        count = torch.bincount(owner, minlength=n_pairs)
        position = (
            torch.arange(len(owner), device=device)
            - (torch.cumsum(count, 0) - count)[owner]
        )
        width = int(count.max()) if len(owner) else 0
        x = torch.zeros(n_pairs, width + 1, tokens.shape[1], device=device)
        x[owner, position + 1] = tokens
        size = torch.bincount(pair, minlength=n_pairs).clamp(min=1)
        mean = torch.zeros(n_pairs, states.shape[1], device=device).index_add_(
            0, pair, states
        )
        x[:, 0] = self.molecule(mean / size[:, None])
        empty = torch.ones(n_pairs, width + 1, dtype=torch.bool, device=device)
        empty[:, 0] = False
        empty[owner, position + 1] = False
        with mixed_precision():
            out = self.encoder(x, src_key_padding_mask=empty)
        return self.head(self.norm(out[:, 0].float())).squeeze(-1)


@dataclass(frozen=True)
class Decoys:
    """正解の構造ごとの、同じ窓の偽候補。slot は候補の表の行から正解の番号を引く表（偽候補がない構造は -1）。hard は正解に指紋が近い順の候補（足りない分は -1）、lo と hi は members の中の窓の範囲。"""

    slot: Tensor
    hard: Tensor
    lo: Tensor
    hi: Tensor
    members: Tensor

    def draw(self, truth: Tensor, n_random: int) -> tuple[Tensor, Tensor]:
        """正解ごとの候補の並び（先頭が正解、次に hard、最後に窓から無作為に引いた n_random 個）と、使う候補の印。空きと、正解や前の候補と同じ候補は使わない。"""
        index = self.slot[truth]
        lo, hi = self.lo[index], self.hi[index]
        offset = (
            torch.randint(1 << 62, (len(truth), n_random), device=truth.device)
            % (hi - lo)[:, None]
        )
        candidates = torch.cat(
            [truth[:, None], self.hard[index], self.members[lo[:, None] + offset]],
            dim=1,
        )
        repeated = (
            (candidates[:, :, None] == candidates[:, None, :]).tril(-1).any(dim=2)
        )
        return candidates, (candidates >= 0) & ~repeated


def build_decoys(
    truths: np.ndarray,
    mass: np.ndarray,
    bits: np.ndarray,
    allowed: np.ndarray,
    ppm: float,
    n_hard: int,
    device: str,
) -> Decoys:
    """正解の構造 truths（候補の表の行）ごとに、質量が ±ppm の窓の allowed な構造から偽候補を作る。bits は 64 個ずつ詰めた Morgan 指紋。"""
    members = np.flatnonzero(allowed)
    member_mass = mass[members]
    tolerance = mass[truths] * ppm * 1e-6
    lo = np.searchsorted(member_mass, mass[truths] - tolerance, "left")
    hi = np.searchsorted(member_mass, mass[truths] + tolerance, "right")
    hard = np.full((len(truths), n_hard), -1, dtype=np.int64)
    usable = np.zeros(len(truths), dtype=bool)
    for i, truth in enumerate(truths.tolist()):
        window = members[lo[i] : hi[i]]
        window = window[window != truth]
        if len(window) == 0:
            continue
        usable[i] = True
        common = np.bitwise_count(bits[window] & bits[truth]).sum(1)
        union = np.bitwise_count(bits[window] | bits[truth]).sum(1)
        # NOTE: 数は符号なしの整数で、そのまま負にすると大きい数に回るので、割ってから負にする
        similarity = common / np.maximum(union, 1)
        nearest = np.argsort(-similarity, kind="stable")[:n_hard]
        hard[i, : len(nearest)] = window[nearest]
    slot = np.full(len(mass), -1, dtype=np.int64)
    slot[truths[usable]] = np.arange(int(usable.sum()))
    return Decoys(
        *(
            torch.from_numpy(item).long().to(device)
            for item in (slot, hard[usable], lo[usable], hi[usable], members)
        )
    )


def listwise_loss(scores: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """候補の softmax の cross-entropy（正解は先頭の列）と、正解が 1 位の問いの割合。valid でない候補は外す。"""
    masked = scores.masked_fill(~valid, -torch.inf)
    target = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
    return F.cross_entropy(masked, target), (masked.argmax(1) == 0).float().mean()


def within_budget(sizes: Tensor, valid: Tensor, limit: int) -> int:
    """断片の数の合計が limit を超えない、先頭からの問いの数（1 つは必ず残す）。sizes は候補ごとの断片の数。"""
    total = torch.cumsum((sizes * valid).sum(1), 0)
    return max(int((total <= limit).sum()), 1)


def batch_scores(
    model: CrossModel, data: Prepared, rows: Tensor, candidates: Tensor, valid: Tensor
) -> Tensor:
    """問いのスペクトル rows[i] と候補 candidates[i, j] の点。valid でない候補の点は 0 のまま。"""
    query, column = valid.nonzero(as_tuple=True)
    row = rows[query]
    scores = torch.zeros(valid.shape, device=rows.device)
    scores[query, column] = model(
        data.structures,
        candidates[query, column],
        data.conditions.take(row),
        data.targets.take(row),
    )
    return scores


def fragment_counts(structures: Structures, intact: bool) -> Tensor:
    return (
        structures.fragment_offsets[1:] - structures.fragment_offsets[:-1] + int(intact)
    )


def train_cross(
    run: str,
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    fold: int,
    device: str = "cuda",
) -> None:
    """fold の問いの分子のスペクトルを全部外して学ぶ（cfg.cross_hidden が queries なら、問いのスペクトルだけを外す）。外したスペクトルで、同じ作りの候補の中の正解の当たりを見る。"""
    start = time.time()
    meta, data = load_training(cfg, pool, device)
    asked = table.filter(pl.col("fold") == fold)
    target_counts = (data.targets.offsets[1:] - data.targets.offsets[:-1]).cpu().numpy()
    usable = training_rows(cfg, meta, [], target_counts)
    rows = (
        np.setdiff1d(usable, np.array(asked["rows"].explode().to_list()))
        if cfg.cross_hidden == "queries"
        else training_rows(cfg, meta, asked["key"].unique().to_list(), target_counts)
    )
    held = np.setdiff1d(usable, rows)
    truth_of = data.pool_index.cpu().numpy()
    assert (truth_of[rows] >= 0).all() and (truth_of[held] >= 0).all()
    allowed = (
        pool["in_train"].to_numpy()
        if cfg.cross_decoys == "train"
        else np.ones(pool.height, dtype=bool)
    )
    decoys = build_decoys(
        np.unique(truth_of[np.concatenate([rows, held])]),
        pool["mass"].to_numpy(),
        np.load(MORGAN),
        allowed,
        cfg.window_ppm,
        cfg.cross_hard,
        device,
    )
    with_decoys = decoys.slot.cpu().numpy() >= 0
    rows, held = rows[with_decoys[truth_of[rows]]], held[with_decoys[truth_of[held]]]
    rng = np.random.default_rng(cfg.seed)
    check = torch.from_numpy(rng.permutation(held)[:CHECK_SAMPLE]).long().to(device)
    print(
        f"fold {fold}: training spectra {len(rows)}, held-out spectra {len(held)}, decoys from {cfg.cross_decoys} ({int(allowed.sum())} structures)",
        flush=True,
    )
    sampler = make_sampler(rows, np.zeros(len(rows), dtype=np.int64), (1.0,), device)
    sizes = fragment_counts(data.structures, cfg.forward_intact)
    torch.manual_seed(cfg.seed)
    model = CrossModel(cfg).to(device)
    if cfg.cross_warm_start:
        model.base.load_state_dict(
            torch.load(
                find(run, f"forward/fold{fold}/model.pt"),
                map_location=device,
                weights_only=True,
            )
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.cross_learning_rate,
        weight_decay=cfg.forward_weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: learning_rate_factor(step, cfg.forward_warmup, cfg.cross_steps),
    )

    def scored(spectra: Tensor) -> tuple[Tensor, Tensor]:
        truth = data.pool_index[spectra]
        candidates, valid = decoys.draw(truth, cfg.cross_random)
        kept = within_budget(
            sizes[candidates.clamp(min=0)], valid, cfg.forward_batch_fragments
        )
        scores = batch_scores(
            model, data, spectra[:kept], candidates[:kept], valid[:kept]
        )
        return listwise_loss(scores, valid[:kept])

    @torch.no_grad()
    def checked() -> tuple[float, float]:
        model.eval()
        # NOTE: 確かめの候補を毎回同じにし、学習の乱数の続きは変えない
        state = torch.cuda.get_rng_state(device)
        torch.cuda.manual_seed(cfg.seed)
        parts = [
            scored(check[i : i + cfg.cross_batch_size])
            for i in range(0, len(check), cfg.cross_batch_size)
        ]
        torch.cuda.set_rng_state(state, device)
        model.train()
        return (
            float(torch.stack([loss for loss, _ in parts]).mean()),
            float(torch.stack([hit for _, hit in parts]).mean()),
        )

    history = []
    running = torch.zeros(2, device=device)
    model.train()
    for step in range(cfg.cross_steps):
        loss, hit = scored(sampler.draw(cfg.cross_batch_size))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        running += torch.stack([loss.detach(), hit])
        if (step + 1) % LOG_EVERY == 0 or step + 1 == cfg.cross_steps:
            seen = (step % LOG_EVERY) + 1
            check_loss, check_hit = checked()
            entry = {
                "step": step + 1,
                "loss": float(running[0]) / seen,
                "hit": float(running[1]) / seen,
                "check_loss": check_loss,
                "check_hit": check_hit,
                "seconds": time.time() - start,
            }
            history.append(entry)
            print(json.dumps(entry), flush=True)
            running.zero_()
    out = folder / cfg.cross_name / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))


def load_cross(cfg: Config, path: Path, device: str) -> CrossModel:
    model = CrossModel(cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def pair_scores(
    model: CrossModel,
    structures: Structures,
    conditions: Conditions,
    targets: Targets,
    pair_row: np.ndarray,
    pair_candidate: np.ndarray,
    fragments: int,
    device: str,
) -> np.ndarray:
    """組（スペクトル pair_row[i]、構造 pair_candidate[i]）ごとの点。"""
    out = np.zeros(len(pair_row), dtype=np.float32)
    sizes = np.diff(structures.fragment_offsets.cpu().numpy())[pair_candidate]
    for index, (start, end) in enumerate(fragment_batches(sizes, fragments)):
        row = torch.from_numpy(pair_row[start:end]).long().to(device)
        candidate = torch.from_numpy(pair_candidate[start:end]).long().to(device)
        out[start:end] = (
            model(structures, candidate, conditions.take(row), targets.take(row))
            .float()
            .cpu()
            .numpy()
        )
        if index % 500 == 0:
            print(f"{start}/{len(pair_row)}", flush=True)
    return out


def xe_table(
    model: CrossModel,
    conditions: Conditions,
    targets: Targets,
    items: pl.DataFrame,
    sources: Sequence[tuple[int, Structures]],
    fragments: int,
    device: str,
    name: str = "xe",
) -> pl.DataFrame:
    """問いと候補の行ごとの、問いのスペクトルにわたる点の平均と最大（列は name_mean と name_max）。items は問いごとの候補（candidates）とスペクトル（rows）。sources は（候補の番号の始まり、その番号から並ぶ構造）で、始まりの小さい順。"""
    question, candidate, n_rows, n_candidates = [], [], [], []
    pair_row, pair_candidate = [], []
    for asked, candidates, rows in items.select(
        "question", "candidates", "rows"
    ).iter_rows():
        question.append(np.full(len(candidates), asked))
        candidate.append(np.array(candidates, dtype=np.int64))
        n_rows.append(len(rows))
        n_candidates.append(len(candidates))
        pair_row.append(np.repeat(np.array(rows, dtype=np.int64), len(candidates)))
        pair_candidate.append(np.tile(candidate[-1], len(rows)))
    rows_of_pair, structure = np.concatenate(pair_row), np.concatenate(pair_candidate)
    scores = np.zeros(len(structure), dtype=np.float32)
    starts = np.array([start for start, _ in sources])
    source = np.searchsorted(starts, structure, side="right") - 1
    for index, (start, structures) in enumerate(sources):
        chosen = source == index
        scores[chosen] = pair_scores(
            model,
            structures,
            conditions,
            targets,
            rows_of_pair[chosen],
            structure[chosen] - start,
            fragments,
            device,
        )
    mean, top = [], []
    start = 0
    for rows, candidates in zip(n_rows, n_candidates, strict=True):
        block = scores[start : start + rows * candidates].reshape(rows, candidates)
        mean.append(block.mean(0))
        top.append(block.max(0))
        start += rows * candidates
    return pl.DataFrame(
        {
            "question": np.concatenate(question),
            "pool_index": np.concatenate(candidate),
            f"{name}_mean": np.concatenate(mean).astype(np.float64),
            f"{name}_max": np.concatenate(top).astype(np.float64),
        }
    )
