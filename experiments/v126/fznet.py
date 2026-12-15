"""2 つ目の指紋予測。ピークを 1 本ずつトークンにする Transformer で指紋の各ビットの logit を出し、正解と偽候補を f·z（候補で ON のビットの logit の和）で競わせて学ぶ。

fpnet.py の MLP は作る段で PubChem の種を選ぶのに使うので残し、こちらの列は ranker にだけ渡す。
NOTE: 偽候補を候補の表から引くと、正解はいつも train の構造なので、train の構造らしさを覚えるだけで損失が下がる。テストの class2 の正解は train にないので、偽候補も学習のスペクトルがある構造から引く
"""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .fingerprints import SIZES, read_fingerprints
from .forward import (
    Conditions,
    Targets,
    feed_forward,
    learning_rate_factor,
    make_conditions,
    mixed_precision,
    target_peaks,
)
from .fpnet import training_split
from .library import ADDUCT_CODE
from .spectra import Peaks, read_meta, read_peaks

FOURIER_PERIODS = np.geomspace(0.01, 2000.0, 32)
KINDS = ("morgan",)
PREDICT_BATCH = 1024
# 確かめの損失を測る、学習から外した分子のスペクトルの数
CHECK_SAMPLE = 8192


class Batch(NamedTuple):
    """Transformer の入力。mz と share は（スペクトル、枠）で、share が 0 の枠は空き。"""

    mz: Tensor
    share: Tensor
    precursor: Tensor
    condition: Conditions


@dataclass(frozen=True)
class Source:
    """スペクトルの行から Transformer の入力を作る材料。"""

    targets: Targets
    conditions: Conditions
    precursor: Tensor
    peaks: int

    def take(self, rows: Tensor) -> Batch:
        """スペクトル rows の、強度の上位 peaks 本のピーク。"""
        owner, mz, share = self.targets.take(rows)
        order = torch.argsort(share, descending=True, stable=True)
        order = order[torch.argsort(owner[order], stable=True)]
        owner, mz, share = owner[order], mz[order], share[order]
        count = torch.bincount(owner, minlength=len(rows))
        slot = (
            torch.arange(len(owner), device=owner.device)
            - (torch.cumsum(count, 0) - count)[owner]
        )
        keep = slot < self.peaks
        out_mz = torch.zeros(
            len(rows), self.peaks, dtype=torch.float64, device=rows.device
        )
        out_share = torch.zeros(len(rows), self.peaks, device=rows.device)
        out_mz[owner[keep], slot[keep]] = mz[keep]
        out_share[owner[keep], slot[keep]] = share[keep]
        return Batch(
            out_mz, out_share, self.precursor[rows], self.conditions.take(rows)
        )


def make_source(cfg: Config, meta: pl.DataFrame, peaks: Peaks, device: str) -> Source:
    """peaks は target_peaks で precursor の周りを落としたピーク。"""
    return Source(
        Targets(
            torch.from_numpy(peaks.offsets).to(device),
            torch.from_numpy(peaks.mz).to(device),
            torch.from_numpy(peaks.intensity).to(device),
        ),
        make_conditions(meta, device),
        torch.from_numpy(meta["precursor_mz"].to_numpy()).double().to(device),
        cfg.fz_peaks,
    )


class SpectrumTransformer(nn.Module):
    """ピークを 1 本ずつトークンにし、先頭に測定条件のトークンを置いた Transformer。embed で 1 本のスペクトルを埋め込み、decode で指紋の各ビットの logit を出す。

    ピークのトークンは、m/z と precursor からの抜けの重さのフーリエ特徴と、強度の割合の平方根から作る。位置の埋め込みはなく、ピークの並び順によらない。空きの枠は見ない。
    複数のスペクトルをまとめるときは、embed の出力を平均してから decode する。
    """

    frequency: Tensor

    def __init__(self, cfg: Config, n_bits: int) -> None:
        super().__init__()
        dim = cfg.fz_dim
        self.register_buffer(
            "frequency", torch.from_numpy(1 / FOURIER_PERIODS), persistent=False
        )
        self.peak = nn.Sequential(
            nn.Linear(4 * len(FOURIER_PERIODS) + 1, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.adduct = nn.Embedding(len(ADDUCT_CODE) + 1, dim)
        self.negative = nn.Embedding(2, dim)
        self.instrument = nn.Embedding(2, dim)
        self.numeric = nn.Linear(3, dim)
        layer = nn.TransformerEncoderLayer(
            dim,
            cfg.fz_heads,
            4 * dim,
            cfg.fz_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, cfg.fz_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(
            feed_forward(dim, cfg.fz_dropout) for _ in range(cfg.fz_blocks)
        )
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_bits))

    def fourier(self, value: Tensor) -> Tensor:
        """値（Da）の、FOURIER_PERIODS の周期ごとの sin と cos。

        NOTE: 値 × 周波数を float32 のまま角度にすると、m/z が数百のとき短い周期の位相が崩れるので、float64 で周期の余りを取ってから角度にする
        """
        cycles = torch.frac(value.double().unsqueeze(-1) * self.frequency)
        phase = (cycles * (2 * math.pi)).float()
        return torch.cat([phase.sin(), phase.cos()], dim=-1)

    def embed(self, batch: Batch) -> Tensor:
        condition = batch.condition
        tokens = self.peak(
            torch.cat(
                [
                    self.fourier(batch.mz),
                    self.fourier(batch.precursor[:, None] - batch.mz),
                    batch.share.sqrt().unsqueeze(-1),
                ],
                dim=-1,
            )
        )
        first = (
            self.adduct(condition.adduct)
            + self.negative(condition.negative)
            + self.instrument(condition.instrument)
            + self.numeric(condition.numeric)
        )
        x = torch.cat([first.unsqueeze(1), tokens], dim=1)
        empty = torch.cat(
            [torch.zeros_like(batch.share[:, :1], dtype=torch.bool), batch.share <= 0],
            dim=1,
        )
        with mixed_precision():
            h = self.encoder(x, src_key_padding_mask=empty)
        return self.norm(h[:, 0].float())

    def decode(self, h: Tensor) -> Tensor:
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def bits_of(packed: Tensor) -> Tensor:
    """8 個ずつ詰めたビットを 0 と 1 の列に戻す。下の位のビットが先。"""
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    return ((packed.unsqueeze(-1) >> shifts) & 1).flatten(-2).float()


def jitter(cfg: Config, batch: Batch) -> Batch:
    """ピークを落とし、強度と m/z を揺らす。強度 1 位のピークは残す。"""
    share = batch.share
    rate = torch.rand(len(share), 1, device=share.device) * cfg.fz_peak_dropout
    keep = torch.rand_like(share) >= rate
    keep[:, 0] = True
    share = share * keep * torch.exp(torch.randn_like(share) * cfg.fz_intensity_jitter)
    mz = batch.mz * (1 + torch.randn_like(batch.mz) * (cfg.fz_mz_jitter_ppm * 1e-6))
    return batch._replace(mz=mz, share=share)


@dataclass(frozen=True)
class Peers:
    """学習のスペクトルを構造ごとに並べた表。位置は学習のスペクトルの並びの中の位置で、rows はその構造の順の並び。"""

    rows: Tensor
    start: Tensor
    size: Tensor
    offset: Tensor


def make_peers(rows: np.ndarray, structure: np.ndarray, device: str) -> Peers:
    """rows は学習のスペクトルの行、structure はその構造。"""
    order = np.argsort(structure, kind="stable")
    _, group, size = np.unique(
        structure[order], return_inverse=True, return_counts=True
    )
    start = np.cumsum(size) - size
    position = np.empty_like(order)
    position[order] = np.arange(len(order))
    own = group[position]
    return Peers(
        *(
            torch.from_numpy(np.ascontiguousarray(item)).long().to(device)
            for item in (rows[order], start[own], size[own], position - start[own])
        )
    )


def merge_partners(
    peers: Peers, sample: Tensor, prob: float, most: int
) -> tuple[Tensor, Tensor, Tensor]:
    """学習のスペクトル（位置 sample）ごとに、確率 prob で同じ構造の別の学習スペクトルを足して 2〜most 本にする。

    返すのは、足すスペクトルの行、足し先の番号、入力ごとの本数。同じ構造のスペクトルが 1 本しかなければ足さない。自分は引かないが、同じスペクトルを 2 回引くことはある。
    """
    device = sample.device
    size = peers.size[sample]
    merged = (torch.rand(len(sample), device=device) < prob) & (size > 1)
    drawn = torch.randint(2, most + 1, (len(sample),), device=device)
    count = torch.where(merged, torch.minimum(drawn, size), 1)
    owner = torch.repeat_interleave(torch.arange(len(sample), device=device), count - 1)
    ahead = 1 + (torch.rand(len(owner), device=device) * (size[owner] - 1)).long()
    position = (peers.offset[sample][owner] + ahead) % size[owner]
    return peers.rows[peers.start[sample][owner] + position], owner, count


@dataclass(frozen=True)
class Negatives:
    """偽候補を引く構造。質量の順に並べる。"""

    structure: Tensor
    mass: Tensor

    def draw(
        self, mass: Tensor, k: int, span: int, generator: torch.Generator | None = None
    ) -> Tensor:
        """質量 mass[i] の位置の前後 span 個から k 個ずつ、重複ありで引く。"""
        center = torch.searchsorted(self.mass, mass)
        offset = torch.randint(
            -span, span, (len(mass), k), device=mass.device, generator=generator
        )
        return self.structure[
            (center[:, None] + offset).clamp(0, len(self.structure) - 1)
        ]


def make_negatives(structure: np.ndarray, mass: np.ndarray, device: str) -> Negatives:
    """structure は学習のスペクトルの構造（重複あり）、mass は候補の表の構造ごとの質量。"""
    known = np.unique(structure)
    known = known[np.argsort(mass[known], kind="stable")]
    return Negatives(
        torch.from_numpy(known).long().to(device),
        torch.from_numpy(mass[known]).to(device),
    )


def contrast(
    logits: Tensor, packed: Tensor, positive: Tensor, negative: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """正解と偽候補を f·z で競わせる交差エントロピー、正解のビットの BCE（ビットの和の平均）、正解が 1 位だったか。

    packed は構造ごとの詰めたビット、positive は（n）、negative は（n、k）の構造。
    """
    candidates = torch.cat([positive[:, None], negative], dim=1)
    chosen = packed[candidates]
    bits = bits_of(chosen)
    scores = torch.bmm(bits, logits.float().unsqueeze(-1)).squeeze(-1)
    # NOTE: 違う構造でも Morgan のビットが正解と同じなら見分けられないので、偽候補から外す。正解そのものを引いたときもここで外れる
    same = (chosen[:, 1:] == chosen[:, :1]).all(-1)
    scores = scores.masked_fill(
        torch.cat([torch.zeros_like(same[:, :1]), same], dim=1), float("-inf")
    )
    rank = F.cross_entropy(
        scores, torch.zeros(len(scores), dtype=torch.long, device=scores.device)
    )
    bce = (
        F.binary_cross_entropy_with_logits(logits.float(), bits[:, 0], reduction="none")
        .sum(1)
        .mean()
    )
    return rank, bce, scores.argmax(1) == 0


def meta_structures(meta: pl.DataFrame, pool: pl.DataFrame) -> np.ndarray:
    """スペクトルごとの、候補の表の構造の行。表にない構造は −1。"""
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    return (
        meta.select("key")
        .join(index, on="key", how="left", maintain_order="left")["pool_index"]
        .fill_null(-1)
        .to_numpy()
    )


@torch.no_grad()
def check_loss(
    model: SpectrumTransformer,
    source: Source,
    packed: Tensor,
    rows: Tensor,
    positive: Tensor,
    negative: Tensor,
) -> tuple[float, float]:
    """拡張なしの、対照学習の損失の平均と、正解が 1 位だった割合。"""
    model.eval()
    total, hits = 0.0, 0
    for start in range(0, len(rows), PREDICT_BATCH):
        part = slice(start, start + PREDICT_BATCH)
        rank, _, hit = contrast(
            model.decode(model.embed(source.take(rows[part]))),
            packed,
            positive[part],
            negative[part],
        )
        total += rank.item() * len(hit)
        hits += int(hit.sum().item())
    model.train()
    return total / len(rows), hits / len(rows)


def train_fz(
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    fold: int,
    device: str = "cuda",
) -> None:
    """fold の問いの分子のスペクトルを全部外して学ぶ。確かめの損失が一番低かったときの重みを残す。"""
    meta = read_meta()
    structure = meta_structures(meta, pool)
    peaks = target_peaks(
        read_peaks(), meta["precursor_mz"].to_numpy(), cfg.precursor_margin
    )
    source = make_source(cfg, meta, peaks, device)
    questions = table.filter(pl.col("fold") == fold)
    train_rows, check_rows = training_split(cfg, meta, questions, peaks)
    train_rows = train_rows[structure[train_rows] >= 0]
    check_rows = check_rows[structure[check_rows] >= 0]
    print(
        f"fold {fold}: training spectra {len(train_rows)}, check {len(check_rows)}, hidden molecules {questions['key'].n_unique()}",
        flush=True,
    )
    mass = pool["mass"].to_numpy()
    # NOTE: 偽候補は学習のスペクトルの構造だけから引く。fold の問いの分子は training_split で外れているので、CV の正解を下げる向きには学ばない
    negatives = make_negatives(structure[train_rows], mass, device)
    peers = make_peers(train_rows, structure[train_rows], device)
    packed = torch.from_numpy(read_fingerprints(KINDS)).to(device)
    structure_of = torch.from_numpy(structure).long().to(device)
    mass_of = torch.from_numpy(mass).to(device)
    rng = np.random.default_rng(cfg.seed)
    check = (
        torch.from_numpy(check_rows[rng.permutation(len(check_rows))[:CHECK_SAMPLE]])
        .long()
        .to(device)
    )
    check_positive = structure_of[check]
    check_negative = negatives.draw(
        mass_of[check_positive],
        cfg.fz_negatives,
        cfg.fz_negative_span,
        torch.Generator(device=device).manual_seed(cfg.seed),
    )
    torch.manual_seed(cfg.seed)
    model = SpectrumTransformer(cfg, SIZES[KINDS[0]]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.fz_learning_rate, weight_decay=cfg.fz_weight_decay
    )
    pick = torch.from_numpy(train_rows).long().to(device)
    best, best_state = math.inf, model.state_dict()
    history, window = [], []
    out = folder / "fz" / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    for step in range(cfg.fz_steps):
        for group in optimizer.param_groups:
            group["lr"] = cfg.fz_learning_rate * learning_rate_factor(
                step, cfg.fz_warmup, cfg.fz_steps
            )
        sample = torch.randint(len(pick), (cfg.fz_batch_size,), device=device)
        rows = pick[sample]
        extra, owner, count = merge_partners(
            peers, sample, cfg.fz_merge_prob, cfg.fz_merge_max
        )
        h = model.embed(jitter(cfg, source.take(torch.cat([rows, extra]))))
        h = h[: len(rows)].index_add(0, owner, h[len(rows) :]) / count[:, None]
        positive = structure_of[rows]
        rank, bce, _ = contrast(
            model.decode(h),
            packed,
            positive,
            negatives.draw(mass_of[positive], cfg.fz_negatives, cfg.fz_negative_span),
        )
        loss = rank + cfg.fz_bce_weight * bce
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        window.append((rank.item(), bce.item()))
        if (step + 1) % cfg.fz_eval_every == 0 or step + 1 == cfg.fz_steps:
            check_value, check_top = check_loss(
                model, source, packed, check, check_positive, check_negative
            )
            record = {
                "step": step + 1,
                "train_rank": float(np.mean([item[0] for item in window])),
                "train_bce": float(np.mean([item[1] for item in window])),
                "check_rank": check_value,
                "check_top1": check_top,
                "gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
            }
            if check_value < best:
                best = check_value
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
            history.append(record)
            window = []
            print(
                json.dumps(
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in record.items()
                    }
                ),
                flush=True,
            )
    torch.save(best_state, out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))


def load_fz(cfg: Config, path: Path, device: str) -> SpectrumTransformer:
    model = SpectrumTransformer(cfg, SIZES[KINDS[0]]).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(
    model: SpectrumTransformer, source: Source, rows: np.ndarray, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """スペクトル rows の埋め込みと、各ビットの logit。"""
    model.eval()
    embeds, logits = [], []
    for start in range(0, len(rows), PREDICT_BATCH):
        batch = torch.from_numpy(rows[start : start + PREDICT_BATCH]).long().to(device)
        h = model.embed(source.take(batch))
        embeds.append(h.cpu().numpy())
        logits.append(model.decode(h).cpu().numpy())
    return np.concatenate(embeds), np.concatenate(logits)


@torch.no_grad()
def merged_logits(
    model: SpectrumTransformer,
    embeds: np.ndarray,
    groups: list[np.ndarray],
    device: str,
) -> np.ndarray:
    """問いごとに、スペクトルの埋め込みを平均してから出した logit。groups は問いごとの embeds の行。"""
    means = np.stack([embeds[group].mean(0) for group in groups])
    return np.concatenate(
        [
            model.decode(
                torch.from_numpy(means[start : start + PREDICT_BATCH]).to(device)
            )
            .cpu()
            .numpy()
            for start in range(0, len(means), PREDICT_BATCH)
        ]
    )


def merged_reader(
    model: SpectrumTransformer, source: Source, rows: np.ndarray, device: str
) -> Callable[[list[int]], np.ndarray]:
    """問いのスペクトルの行から、f·z の logit（埋め込みを平均してから出したもの）を返す関数。rows は使うスペクトルの行の全部。"""
    known = np.unique(rows)
    embeds, _ = predict(model, source, known, device)

    def merged_of(group: list[int]) -> np.ndarray:
        where = [np.searchsorted(known, group)]
        return merged_logits(model, embeds, where, device)[0].astype(np.float64)

    return merged_of


def fz_columns(
    merged: np.ndarray, per_spectrum: np.ndarray, bits: np.ndarray
) -> dict[str, np.ndarray]:
    """1 問の列。merged は問いのスペクトルをまとめた logit、per_spectrum は（スペクトル、ビット）の logit、bits は（候補、ビット）の 0 と 1。"""
    score = bits @ merged
    by_spectrum = bits @ per_spectrum.T
    return {
        "fz_score": score,
        "fz_score_mean": score / np.maximum(bits.sum(1), 1.0),
        "fz_spec_max": by_spectrum.max(1),
        "fz_spec_min": by_spectrum.min(1),
    }


def fz_table(
    model: SpectrumTransformer,
    source: Source,
    items: pl.DataFrame,
    packed: np.ndarray,
    device: str,
) -> pl.DataFrame:
    """問いごと、候補ごとの列の表。items は question、rows（スペクトルの行）、candidates（packed の行）を持つ。"""
    jobs = list(items.select("question", "rows", "candidates").iter_rows())
    rows = np.unique(np.concatenate([np.array(item[1]) for item in jobs]))
    embeds, per_spectrum = predict(model, source, rows, device)
    groups = [np.searchsorted(rows, item[1]) for item in jobs]
    merged = merged_logits(model, embeds, groups, device)
    parts: dict[str, list[np.ndarray]] = {}
    questions, candidates = [], []
    for (question, _, chosen), group, logit in zip(jobs, groups, merged, strict=True):
        index = np.array(chosen)
        bits = np.unpackbits(packed[index], axis=1, bitorder="little").astype(
            np.float32
        )
        for name, values in fz_columns(logit, per_spectrum[group], bits).items():
            parts.setdefault(name, []).append(values)
        questions.append(np.full(len(index), question))
        candidates.append(index)
    return pl.DataFrame(
        {
            "question": np.concatenate(questions),
            "pool_index": np.concatenate(candidates),
            **{
                name: np.concatenate(values).astype(np.float32)
                for name, values in parts.items()
            },
        }
    ).sort("question", "pool_index")
