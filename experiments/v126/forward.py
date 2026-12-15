"""順方向モデル。候補の構造の断片ごとに、測定条件でのピークの強度を予測する。

質量は断片から計算で決まるので、モデルが当てるのは強度だけ。1 つの断片に、水素のずれ 5 通りと電荷の運び手 2 通りの枠があり、
組（構造、スペクトルの測定条件）ごとに全部の枠の確率の合計を 1 にする。損失は 1 − 重なりで、重なりは平方根の強度の cosine。
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .chem import ADDUCT_SHIFT
from .config import ARTIFACTS, CACHE, Config
from .library import ADDUCT_CODE, adduct_codes
from .spectra import Peaks, read_meta, read_peaks, rows_of
from .structures import (
    ATOM_SIZES,
    BOND_SIZES,
    HYDROGEN_MASS,
    N_KINDS,
    Structures,
    expand_ranges,
    read_structures,
)

PROTON = 1.007276
HYDROGEN_SHIFTS = (-2, -1, 0, 1, 2)
N_CARRIERS = 2
# 組の番号と m/z を 1 つの数にまとめるときの幅。m/z はこれより小さい
PAIR_SPAN = 4096.0
INSTRUMENT_TIMS = "timsTOF"
CEILING = CACHE / "ceiling.npy"
# 断片で説明できるピークを数えるときの水素のずれ（HYDROGEN_SHIFTS の位置）と、誤差の重みの幅（Da）
EXPLAINED_SHIFTS = (1, 2, 3)
EXPLAINED_ERROR = 0.004
# 切らない分子そのものの断片の切り方の番号
INTACT_KIND = N_KINDS
ATTENTION_HEADS = 8
# 断片どうしの注意で 1 回に通す、詰め物を含めた断片の数の上限
# NOTE: T4 は float32 で計算し、注意の点（上限 × 8 頭 × 組の断片の数）をそのまま持つので、v073 の 2^16 では断片 1,000 個の組の束で約 2 GiB になり、14 GiB に収まらなかった
ATTENTION_TOKENS = 1 << 14


class Conditions(NamedTuple):
    adduct: Tensor
    negative: Tensor
    instrument: Tensor
    numeric: Tensor
    carrier: Tensor
    proton: Tensor

    def take(self, index: Tensor) -> "Conditions":
        return Conditions(*(item[index] for item in self))


def make_conditions(frame: pl.DataFrame, device: str | torch.device) -> Conditions:
    """スペクトルごとの測定条件。frame は adduct、mode、family、precursor_mz、ce の列を持つ。"""
    negative = frame["mode"].eq("negative").to_numpy()
    energy = frame["ce"].fill_null(float("nan")).to_numpy()
    numeric = np.stack(
        [
            frame["precursor_mz"].to_numpy() / 1000,
            np.nan_to_num(energy / 100),
            np.isnan(energy),
        ],
        axis=1,
    )
    codes = adduct_codes(frame)
    shifts = np.array([*ADDUCT_SHIFT.values(), 0.0])
    proton = np.where(negative, -PROTON, PROTON)
    carrier = np.where(codes >= 0, shifts[codes], proton)
    return Conditions(
        torch.from_numpy(np.where(codes >= 0, codes, len(ADDUCT_CODE)))
        .long()
        .to(device),
        torch.from_numpy(negative).long().to(device),
        torch.from_numpy(frame["family"].eq(INSTRUMENT_TIMS).to_numpy())
        .long()
        .to(device),
        torch.from_numpy(numeric.astype(np.float32)).to(device),
        torch.from_numpy(carrier).to(device),
        torch.from_numpy(proton).to(device),
    )


@dataclass(frozen=True)
class Targets:
    """学習と比べ方に使う実測のピーク。precursor の周りを落とし、スペクトルごとに強度の合計を 1 にする。"""

    offsets: Tensor
    mz: Tensor
    share: Tensor

    def take(self, index: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """スペクトル index[i] のピークを、（組の番号 i、m/z、割合）の並びで返す。m/z は組の中で昇順。"""
        start = self.offsets[index]
        owner, position = expand_ranges(start, self.offsets[index + 1] - start)
        return owner, self.mz[position].double(), self.share[position]


def target_peaks(peaks: Peaks, precursor: np.ndarray, margin: float) -> Peaks:
    """precursor の周りのピークを落とし、スペクトルごとに強度の合計を 1 にする。"""
    n = len(peaks)
    sid = rows_of(peaks.offsets)
    keep = np.abs(peaks.mz - precursor[sid]) > margin
    sid, mz, intensity = sid[keep], peaks.mz[keep], peaks.intensity[keep]
    share = intensity / np.bincount(sid, weights=intensity, minlength=n)[sid]
    return Peaks(
        np.r_[0, np.cumsum(np.bincount(sid, minlength=n))], mz, share.astype(np.float32)
    )


def mixed_precision() -> torch.autocast:
    """GPU の計算の精度。

    NOTE: Kaggle の T4 は bfloat16 に対応していないので、使えない GPU では float32 のまま計算する
    """
    return torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=torch.cuda.is_bf16_supported(including_emulation=False),
    )


class Embedding(nn.Module):
    """複数の番号の特徴を、それぞれ埋め込んで足す。"""

    def __init__(self, sizes: tuple[int, ...], dim: int) -> None:
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(size, dim) for size in sizes)

    def forward(self, x: Tensor) -> Tensor:
        return sum(table(x[:, i]) for i, table in enumerate(self.tables))  # type: ignore[return-value]


def slot_positions(masses: Tensor, carrier: Tensor, proton: Tensor) -> Tensor:
    """枠の m/z。形は（断片、水素のずれ、運び手）で、引数はどれも断片ごとの値。"""
    hydrogen = (
        torch.tensor(HYDROGEN_SHIFTS, dtype=torch.float64, device=masses.device)
        * HYDROGEN_MASS
    )
    carriers = torch.stack([carrier, proton], 1)
    return masses[:, None, None] + hydrogen[None, :, None] + carriers[:, None, :]


def feed_forward(dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, 2 * dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(2 * dim, dim),
    )


def pair_attention(
    layer: nn.Module,
    h: Tensor,
    sizes: Tensor,
    tokens: int = ATTENTION_TOKENS,
) -> Tensor:
    """組ごとの断片どうしの注意。h は組の順に並んだ断片の行で、sizes は組ごとの断片の数。

    NOTE: 全部の組を一番長い組の長さに詰めると、断片 1,000 個の組が 1 つあるだけで束全体が膨らむので、断片の数の近い組を束ね、束の中だけ詰める
    """
    starts = torch.cumsum(sizes, 0) - sizes
    order = torch.argsort(sizes)
    counts = sizes[order].tolist()
    positions, values = [], []
    begin = int(np.searchsorted(counts, 1))
    while begin < len(counts):
        end = begin + 1
        while end < len(counts) and (end + 1 - begin) * counts[end] <= tokens:
            end += 1
        chosen = order[begin:end]
        offset = torch.arange(counts[end - 1], device=h.device)
        index = starts[chosen][:, None] + offset[None, :]
        valid = offset[None, :] < sizes[chosen][:, None]
        # NOTE: 詰め物の位置はほかの組の行を読むが、鍵から外し、出力も捨てるので結果に入らない
        out = layer(h[index.clamp(max=len(h) - 1)], src_key_padding_mask=~valid)
        positions.append(index[valid])
        values.append(out[valid])
        begin = end
    if not positions:
        return h
    return h.index_copy(0, torch.cat(positions), torch.cat(values).to(h.dtype))


class ForwardModel(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        dim = cfg.forward_dim
        self.atom = Embedding(ATOM_SIZES, dim)
        self.bonds = nn.ModuleList(
            Embedding(BOND_SIZES, dim) for _ in range(cfg.forward_layers)
        )
        self.layers = nn.ModuleList(
            feed_forward(dim, cfg.forward_dropout) for _ in range(cfg.forward_layers)
        )
        self.fragment = nn.Linear(4 * dim + 2, dim)
        self.intact = cfg.forward_intact
        # NOTE: 切らない分子を使わないモデルの行を増やさないので、前の版の重みもそのまま読める
        self.kind = nn.Embedding(N_KINDS + int(cfg.forward_intact), dim)
        self.adduct = nn.Embedding(len(ADDUCT_CODE) + 1, dim)
        self.negative = nn.Embedding(2, dim)
        self.instrument = nn.Embedding(2, dim)
        self.numeric = nn.Linear(3, dim)
        self.blocks = nn.ModuleList(
            feed_forward(dim, cfg.forward_dropout) for _ in range(cfg.forward_blocks)
        )
        self.attention = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim,
                ATTENTION_HEADS,
                2 * dim,
                cfg.forward_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(cfg.forward_attention_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(HYDROGEN_SHIFTS) * N_CARRIERS)

    def embed(
        self, structures: Structures, index: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """構造 index の断片の埋め込みと、断片の質量と、断片の持ち主（index の中の位置）。"""
        batch = structures.batch(index)
        h = self.atom(batch.atoms)
        for bond, layer in zip(self.bonds, self.layers, strict=True):
            message = F.gelu(
                h.index_select(0, batch.source) + bond(batch.bond_features)
            )
            gathered = torch.zeros_like(h).index_add_(0, batch.target, message)
            h = h + layer(h + gathered)
        h = h.float()
        n_fragments = len(batch.fragment_owner)
        # NOTE: 断片の原子を h[原子] で集めると（原子の組の数 × 幅）の行列になり重いので、疎行列の積で足す
        incidence = torch.sparse_coo_tensor(
            torch.stack([batch.member_fragment, batch.member_atom]),
            torch.ones(len(batch.member_atom), device=h.device),
            (n_fragments, len(h)),
        )
        with torch.autocast("cuda", enabled=False):
            inside = torch.sparse.mm(incidence, h)
        size = torch.zeros(n_fragments, device=h.device).index_add_(
            0,
            batch.member_fragment,
            torch.ones(len(batch.member_atom), device=h.device),
        )
        whole = torch.zeros(len(index), h.shape[1], device=h.device).index_add_(
            0, batch.atom_owner, h
        )
        n_atoms = batch.n_atoms.float()
        owner = batch.fragment_owner
        whole_of_fragment = whole.index_select(0, owner)
        padded = F.pad(h, (0, 0, 0, 1))
        cut = (
            padded.index_select(0, batch.cut_atoms.reshape(-1) % len(padded))
            .view(n_fragments, batch.cut_atoms.shape[1], -1)
            .sum(1)
        )
        x = torch.cat(
            [
                inside / size.clamp(min=1)[:, None],
                (whole_of_fragment - inside)
                / (n_atoms[owner] - size).clamp(min=1)[:, None],
                cut,
                whole_of_fragment / n_atoms[owner].clamp(min=1)[:, None],
                (size / n_atoms[owner].clamp(min=1))[:, None],
                (
                    batch.fragment_masses.float()
                    / batch.molecule_mass[owner].clamp(min=1)
                )[:, None],
            ],
            dim=1,
        )
        embedded = self.fragment(x) + self.kind(batch.fragment_kinds)
        masses = batch.fragment_masses
        if self.intact:
            mean = whole / n_atoms.clamp(min=1)[:, None]
            zeros = torch.zeros_like(mean)
            ones = torch.ones(len(index), 1, device=h.device)
            molecules = torch.arange(len(index), device=h.device)
            intact = self.fragment(
                torch.cat([mean, zeros, zeros, mean, ones, ones], dim=1)
            ) + self.kind(torch.full_like(molecules, INTACT_KIND))
            # NOTE: forward は断片が持ち主ごとに続けて並んでいる前提で組に分けるので、足した行も持ち主の順に並べ直す
            owner = torch.cat([owner, molecules])
            order = torch.argsort(owner, stable=True)
            embedded = torch.cat([embedded, intact])[order]
            masses = torch.cat([masses, batch.molecule_mass.double()])[order]
            owner = owner[order]
        return embedded, masses, owner

    def states(
        self, structures: Structures, structure: Tensor, condition: Conditions
    ) -> tuple[Tensor, Tensor, Tensor]:
        """組 i（構造 structure[i]、測定条件 condition[i]）の断片ごとの状態と、断片の質量と、組の番号を返す。同じ構造は 1 度だけ埋め込む。"""
        unique, inverse = torch.unique(structure, return_inverse=True)
        embedded, masses, owner = self.embed(structures, unique)
        count = torch.bincount(owner, minlength=len(unique))
        start = torch.cumsum(count, 0) - count
        pair, fragment = expand_ranges(start[inverse], count[inverse])
        context = (
            self.adduct(condition.adduct)
            + self.negative(condition.negative)
            + self.instrument(condition.instrument)
            + self.numeric(condition.numeric)
        )
        h = embedded.index_select(0, fragment) + context.index_select(0, pair)
        for block in self.blocks:
            h = h + block(h)
        for layer in self.attention:
            h = pair_attention(layer, h, count[inverse])
        return self.norm(h), masses[fragment], pair

    def forward(
        self, structures: Structures, structure: Tensor, condition: Conditions
    ) -> tuple[Tensor, Tensor, Tensor]:
        """組 i の枠の logit と m/z と組の番号を返す。"""
        h, masses, pair = self.states(structures, structure, condition)
        logits = self.head(h).float()
        mz = slot_positions(masses, condition.carrier[pair], condition.proton[pair])
        slot_pair = pair.repeat_interleave(len(HYDROGEN_SHIFTS) * N_CARRIERS)
        # NOTE: 2 つの運び手が同じ質量なら、同じピークに確率を 2 回置かないように 2 つ目を外す
        same = (condition.carrier - condition.proton).abs() < 1e-6
        second = (
            torch.arange(len(HYDROGEN_SHIFTS) * N_CARRIERS, device=h.device)
            % N_CARRIERS
            == 1
        )[None, :].expand(len(pair), -1)
        keep = ~(second & same[pair][:, None]).flatten()
        return logits.flatten()[keep], mz.flatten()[keep], slot_pair[keep]


def slot_probabilities(logits: Tensor, pair: Tensor, n_pairs: int) -> Tensor:
    """組ごとに合計が 1 になる枠の確率。"""
    peak = torch.full(
        (n_pairs,), -torch.inf, device=logits.device, dtype=logits.dtype
    ).scatter_reduce(0, pair, logits, "amax")
    weights = (logits - peak[pair]).exp()
    total = torch.zeros(n_pairs, device=logits.device, dtype=logits.dtype).index_add_(
        0, pair, weights
    )
    return weights / total[pair]


def nearest_peak(
    mz: Tensor, pair: Tensor, target_owner: Tensor, target_mz: Tensor, tolerance: float
) -> tuple[Tensor, Tensor]:
    """枠ごとの、同じ組で一番近い実測のピークの番号と、許容誤差に入ったかどうか。"""
    if len(target_mz) == 0:
        return torch.zeros_like(pair), torch.zeros_like(pair, dtype=torch.bool)
    key = target_owner.double() * PAIR_SPAN + target_mz
    query = pair.double() * PAIR_SPAN + mz
    position = torch.searchsorted(key, query)
    left = (position - 1).clamp(min=0)
    right = position.clamp(max=len(key) - 1)
    nearest = torch.where(
        (key[left] - query).abs() <= (key[right] - query).abs(), left, right
    )
    return nearest, (key[nearest] - query).abs() <= tolerance


def overlap(
    probability: Tensor,
    mz: Tensor,
    pair: Tensor,
    target_owner: Tensor,
    target_mz: Tensor,
    target_share: Tensor,
    n_pairs: int,
    tolerance: float,
) -> Tensor:
    """組ごとの重なり（平方根の強度の cosine）。枠は一番近い実測のピークに対応させ、離れていれば数えない。

    NOTE: 平方根の空間では予測の長さがいつも 1 なので、外れた枠をまとめ直さなくても cosine が 2 つの和で書ける
    """
    nearest, matched = nearest_peak(mz, pair, target_owner, target_mz, tolerance)
    on_peak = torch.zeros(
        len(target_mz), device=mz.device, dtype=probability.dtype
    ).index_add_(0, nearest[matched], probability[matched])
    return torch.zeros(n_pairs, device=mz.device, dtype=probability.dtype).index_add_(
        0, target_owner, (on_peak * target_share + 1e-10).sqrt()
    )


def learning_rate_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


@dataclass(frozen=True)
class Prepared:
    """学習と予測の材料を GPU に載せたもの。"""

    structures: Structures
    conditions: Conditions
    targets: Targets
    pool_index: Tensor


def prepare(
    cfg: Config, meta: pl.DataFrame, peaks: Peaks, pool_index: np.ndarray, device: str
) -> Prepared:
    target = target_peaks(peaks, meta["precursor_mz"].to_numpy(), cfg.precursor_margin)
    return Prepared(
        read_structures(device),
        make_conditions(meta, device),
        Targets(
            torch.from_numpy(target.offsets).to(device),
            torch.from_numpy(target.mz).to(device),
            torch.from_numpy(target.intensity).to(device),
        ),
        torch.from_numpy(pool_index).long().to(device),
    )


def training_rows(
    cfg: Config, meta: pl.DataFrame, hidden_keys: list[str], target_counts: np.ndarray
) -> np.ndarray:
    """学習に使うスペクトル。テストの付加イオンで、問いの分子ではなく、ピークのあるもの。低分解能の装置は m/z が合わないので使わない。"""
    usable = meta.with_columns(peaks_left=pl.Series(target_counts)).filter(
        pl.col("key").is_not_null()
        & pl.col("adduct").is_in(list(ADDUCT_SHIFT))
        & (pl.col("error_ppm").abs() <= cfg.forward_max_error_ppm)
        & (pl.col("peaks_left") >= cfg.forward_min_peaks)
        & (pl.col("family") != "low_res")
        & ~pl.col("key").is_in(hidden_keys)
    )
    return usable["row"].to_numpy()


def training_groups(
    meta: pl.DataFrame, pool: pl.DataFrame, rows: np.ndarray
) -> np.ndarray:
    """スペクトル rows の群。0 は COCONUT に載る分子、1 はそのほかの図鑑、2 は COCONUT に載らない enveda-180。"""
    frame = (
        meta[rows]
        .select("key", "lib")
        .join(
            pool.select("key", "in_coconut"),
            on="key",
            how="left",
            maintain_order="left",
        )
    )
    return np.where(
        frame["in_coconut"].to_numpy(),
        0,
        np.where(frame["lib"].eq("enveda-180").to_numpy(), 2, 1),
    )


@dataclass(frozen=True)
class RowSampler:
    """学習のスペクトルの引き方。群を shares の割合で選び、群の中で一様に引く。"""

    rows: Tensor
    starts: Tensor
    sizes: Tensor
    shares: Tensor

    def draw(self, n: int) -> Tensor:
        group = torch.multinomial(self.shares, n, replacement=True)
        position = torch.randint(1 << 62, (n,), device=group.device) % self.sizes[group]
        return self.rows[self.starts[group] + position]


def make_sampler(
    rows: np.ndarray, group: np.ndarray, shares: tuple[float, ...], device: str
) -> RowSampler:
    order = np.argsort(group, kind="stable")
    sizes = np.bincount(group, minlength=len(shares))
    return RowSampler(
        torch.from_numpy(rows[order]).long().to(device),
        torch.from_numpy(np.cumsum(sizes) - sizes).long().to(device),
        torch.from_numpy(sizes).long().to(device),
        torch.tensor(shares, device=device),
    )


@dataclass(frozen=True)
class Isomers:
    """構造を分子式でまとめた表。members は分子式の順に並べた構造の番号で、ほかは構造の番号で引く。表にない構造の count は 0。"""

    members: Tensor
    position: Tensor
    start: Tensor
    count: Tensor

    def sample(self, structure: Tensor, k: int) -> Tensor:
        """structure[i] と同じ分子式の別の構造を k 個ずつ、重複ありで引く。structure の count は 2 以上であること。"""
        start = self.start[structure][:, None]
        own = self.position[structure][:, None] - start
        draw = torch.randint(1 << 62, (len(structure), k), device=structure.device) % (
            self.count[structure][:, None] - 1
        )
        # NOTE: 自分を除いた数の範囲から引いて自分の位置から先を 1 つずらすと、引き直さずに自分を外せる
        return self.members[start + draw + (draw >= own).long()]


def make_isomers(formula: np.ndarray, mask: np.ndarray, device: str) -> Isomers:
    """formula は構造ごとの分子式、mask は表に入れる構造。"""
    chosen = np.flatnonzero(mask)
    _, inverse, counts = np.unique(
        formula[chosen], return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    members = chosen[order]
    position = np.full(len(formula), -1, dtype=np.int64)
    position[members] = np.arange(len(members))
    start = np.zeros(len(formula), dtype=np.int64)
    start[members] = (np.cumsum(counts) - counts)[inverse[order]]
    count = np.zeros(len(formula), dtype=np.int64)
    count[members] = counts[inverse[order]]
    return Isomers(
        *(
            torch.from_numpy(item).long().to(device)
            for item in (members, position, start, count)
        )
    )


def contrast_loss(positive: Tensor, negative: Tensor, temperature: float) -> Tensor:
    """正解の構造の重なりが、同じスペクトルでの異性体の重なりより高くなるようにする。positive は（n）、negative は（n、k）。"""
    values = torch.cat([positive[:, None], negative], dim=1) / temperature
    return F.cross_entropy(
        values, torch.zeros(len(values), dtype=torch.long, device=values.device)
    )


@torch.no_grad()
def answer_overlap(
    model: ForwardModel,
    data: Prepared,
    rows: np.ndarray,
    cfg: Config,
    device: str,
    chunk: int = 1024,
) -> np.ndarray:
    """スペクトル rows について、正解の構造の予測と実測の重なり。"""
    model.eval()
    out = []
    for start in range(0, len(rows), chunk):
        batch = torch.from_numpy(rows[start : start + chunk]).long().to(device)
        with mixed_precision():
            logits, mz, pair = model(
                data.structures, data.pool_index[batch], data.conditions.take(batch)
            )
        probability = slot_probabilities(logits.float(), pair, len(batch))
        owner, target_mz, share = data.targets.take(batch)
        out.append(
            overlap(
                probability,
                mz,
                pair,
                owner,
                target_mz,
                share,
                len(batch),
                cfg.tolerance,
            )
            .cpu()
            .numpy()
        )
    model.train()
    return np.concatenate(out)


@torch.no_grad()
def peak_ceiling(
    data: Prepared, rows: np.ndarray, tolerance: float, device: str, chunk: int = 4096
) -> np.ndarray:
    """スペクトル rows の重なりの天井。

    枠の当たるピークの強度の割合の平方根で、確率を当たるピークだけに最適に置いたときの重なりにあたる。
    """
    out = []
    offsets = data.structures.fragment_offsets
    for start in range(0, len(rows), chunk):
        batch = torch.from_numpy(rows[start : start + chunk]).long().to(device)
        structure = data.pool_index[batch]
        first = offsets[structure]
        pair, position = expand_ranges(first, offsets[structure + 1] - first)
        condition = data.conditions.take(batch)
        mz = slot_positions(
            data.structures.fragment_masses[position].double(),
            condition.carrier[pair],
            condition.proton[pair],
        )
        owner, target_mz, share = data.targets.take(batch)
        nearest, matched = nearest_peak(
            mz.flatten(),
            pair.repeat_interleave(len(HYDROGEN_SHIFTS) * N_CARRIERS),
            owner,
            target_mz,
            tolerance,
        )
        hit = torch.zeros(len(owner), device=device, dtype=share.dtype)
        hit[nearest[matched]] = 1
        out.append(
            torch.zeros(len(batch), device=device, dtype=share.dtype)
            .index_add_(0, owner, hit * share)
            .sqrt()
            .cpu()
            .numpy()
        )
    return np.concatenate(out)


def load_training(
    cfg: Config, pool: pl.DataFrame, device: str
) -> tuple[pl.DataFrame, Prepared]:
    meta = read_meta()
    index = (
        pool.select("key")
        .with_row_index("pool_index")
        .with_columns(pl.col("pool_index").cast(pl.Int64))
    )
    pool_index = (
        meta.select("key")
        .join(index, on="key", how="left", maintain_order="left")["pool_index"]
        .fill_null(-1)
        .to_numpy()
    )
    return meta, prepare(cfg, meta, read_peaks(), pool_index, device)


def build_ceiling(cfg: Config, pool: pl.DataFrame, device: str = "cuda") -> None:
    """全部のスペクトルの重なりの天井を書く。fold によらない。"""
    meta, data = load_training(cfg, pool, device)
    np.save(CEILING, peak_ceiling(data, meta["row"].to_numpy(), cfg.tolerance, device))


def train_forward(
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    fold: int,
    device: str = "cuda",
) -> None:
    """fold の問いの分子のスペクトルを全部外して学ぶ。fold の問いで予測と実測の重なりを見る。"""
    meta, data = load_training(cfg, pool, device)
    questions = table.filter(pl.col("fold") == fold)
    target_counts = (data.targets.offsets[1:] - data.targets.offsets[:-1]).cpu().numpy()
    rows = training_rows(cfg, meta, questions["key"].unique().to_list(), target_counts)
    print(
        f"fold {fold}: training spectra {len(rows)} of {meta.height}, hidden molecules {questions['key'].n_unique()}",
        flush=True,
    )
    if cfg.forward_min_ceiling > 0:
        kept = rows[np.load(CEILING)[rows] >= cfg.forward_min_ceiling]
        print(
            f"ceiling {cfg.forward_min_ceiling}: groups {np.bincount(training_groups(meta, pool, rows)).tolist()} -> {np.bincount(training_groups(meta, pool, kept)).tolist()}",
            flush=True,
        )
        rows = kept
    if cfg.forward_group_shares:
        group = training_groups(meta, pool, rows)
        print(
            f"groups {np.bincount(group).tolist()} shares {cfg.forward_group_shares}",
            flush=True,
        )
        sampler = make_sampler(rows, group, cfg.forward_group_shares, device)
    else:
        sampler = make_sampler(
            rows, np.zeros(len(rows), dtype=np.int64), (1.0,), device
        )
    isomers = None
    if cfg.forward_contrast_weight > 0:
        mask = np.ones(pool.height, dtype=bool)
        if cfg.forward_contrast_source == "train":
            mask = np.zeros(pool.height, dtype=bool)
            mask[data.pool_index[torch.from_numpy(rows).to(device)].cpu().numpy()] = (
                True
            )
        isomers = make_isomers(pool["formula"].to_numpy(), mask, device)
        print(
            f"isomer table {len(isomers.members)} from {cfg.forward_contrast_source}",
            flush=True,
        )
    check = questions.filter(pl.col("mode") == "class2")
    check_rows = np.array(check["rows"].explode().to_list())
    check_boxes = (
        check.select("box", pl.col("rows").list.len().alias("n"))
        .with_columns(pl.col("box").repeat_by("n"))
        .explode("box")["box"]
        .to_numpy()
    )
    rng = np.random.default_rng(cfg.seed)
    sample = rng.permutation(len(check_rows))[:3000]

    torch.manual_seed(cfg.seed)
    model = ForwardModel(cfg).to(device)
    if cfg.forward_init:
        model.load_state_dict(
            torch.load(
                ARTIFACTS / cfg.forward_init / "forward" / f"fold{fold}" / "model.pt",
                map_location=device,
                weights_only=True,
            )
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.forward_learning_rate,
        weight_decay=cfg.forward_weight_decay,
    )
    history = []
    window: list[float] = []
    contrast_window: list[float] = []
    out = folder / "forward" / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    for step in range(cfg.forward_steps):
        for group in optimizer.param_groups:
            group["lr"] = cfg.forward_learning_rate * learning_rate_factor(
                step, cfg.forward_warmup, cfg.forward_steps
            )
        batch = sampler.draw(cfg.forward_batch_size)
        structure = data.pool_index[batch]
        pair_rows = batch
        chosen = None
        if isomers is not None:
            # NOTE: 群を引くときに順は混ざっているので、先頭から取っても無作為に選ぶのと同じ
            chosen = (
                (isomers.count[structure] >= 2)
                .nonzero()
                .flatten()[: cfg.forward_contrast_batch]
            )
            structure = torch.cat(
                [
                    structure,
                    isomers.sample(structure[chosen], cfg.forward_contrast_k).flatten(),
                ]
            )
            pair_rows = torch.cat(
                [batch, batch[chosen].repeat_interleave(cfg.forward_contrast_k)]
            )
        with mixed_precision():
            logits, mz, pair = model(
                data.structures, structure, data.conditions.take(pair_rows)
            )
        probability = slot_probabilities(logits.float(), pair, len(pair_rows))
        owner, target_mz, share = data.targets.take(pair_rows)
        values = overlap(
            probability,
            mz,
            pair,
            owner,
            target_mz,
            share,
            len(pair_rows),
            cfg.tolerance,
        )
        positive = values[: len(batch)]
        loss = 1 - positive.mean()
        if chosen is not None:
            contrast = contrast_loss(
                positive[chosen],
                values[len(batch) :].view(len(chosen), cfg.forward_contrast_k),
                cfg.forward_contrast_temperature,
            )
            loss = loss + cfg.forward_contrast_weight * contrast
            contrast_window.append(contrast.item())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        window.append(positive.mean().item())
        if (step + 1) % 1000 == 0 or step + 1 == cfg.forward_steps:
            value = answer_overlap(model, data, check_rows[sample], cfg, device)
            record = {
                "step": step + 1,
                "train_overlap": float(np.mean(window)),
                "contrast": float(np.mean(contrast_window)) if contrast_window else 0.0,
                "gpu_gb": torch.cuda.max_memory_allocated() / 2**30,
                "hidden_overlap": float(value.mean()),
                **{
                    f"hidden_{box}": float(value[check_boxes[sample] == box].mean())
                    for box in np.unique(check_boxes[sample])
                },
            }
            history.append(record)
            window = []
            contrast_window = []
            print(
                json.dumps(
                    {
                        k: round(v, 4) if isinstance(v, float) else v
                        for k, v in record.items()
                    }
                ),
                flush=True,
            )
    torch.save(model.state_dict(), out / "model.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1))


def load_forward(cfg: Config, path: Path, device: str) -> ForwardModel:
    model = ForwardModel(cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def fragment_batches(
    sizes: np.ndarray, limit: int, max_pairs: int = 1024
) -> list[tuple[int, int]]:
    """組を順に束ねる。断片の数の合計が limit を、組の数が max_pairs を超えない範囲。

    NOTE: 組の数だけで束ねると、大きい分子ばかりの束（1,024 組 × 断片 1,000 個）で GPU のメモリからあふれ、本体のメモリにはみ出して極端に遅くなる
    """
    out = []
    start = 0
    total = 0
    for i, size in enumerate(sizes.tolist()):
        if i > start and (total + size > limit or i - start >= max_pairs):
            out.append((start, i))
            start, total = i, 0
        total += size
    out.append((start, len(sizes)))
    return out


@torch.no_grad()
def mean_overlaps(
    model: ForwardModel,
    data: Prepared,
    rows: np.ndarray,
    tolerance: float,
    fragments: int,
    device: str,
) -> np.ndarray:
    """data.structures の全部の構造の、スペクトル rows との重なりの平均。"""
    offsets = data.structures.fragment_offsets.cpu().numpy()
    n = len(offsets) - 1
    pair_candidate = np.tile(np.arange(n), len(rows))
    pair_row = np.repeat(rows, n)
    total = np.zeros(n)
    for start, end in fragment_batches(np.diff(offsets)[pair_candidate], fragments):
        row = torch.from_numpy(pair_row[start:end]).long().to(device)
        local = pair_candidate[start:end]
        with mixed_precision():
            logits, mz, pair = model(
                data.structures,
                torch.from_numpy(local).long().to(device),
                data.conditions.take(row),
            )
        probability = slot_probabilities(logits.float(), pair, len(row))
        owner, target_mz, share = data.targets.take(row)
        values = overlap(
            probability, mz, pair, owner, target_mz, share, len(row), tolerance
        )
        np.add.at(total, local, values.float().cpu().numpy())
    return total / len(rows)


def question_pairs(questions: pl.DataFrame) -> tuple[np.ndarray, ...]:
    """候補のある問いの、スペクトルと候補の全部の組（問い、スペクトル、候補）。問いごとにスペクトルの順に候補を並べる。"""
    pair_question, pair_row, pair_candidate = [], [], []
    for question, rows, lo, hi in questions.select(
        "question", "rows", "lo", "hi"
    ).iter_rows():
        pair_candidate.append(np.tile(np.arange(lo, hi), len(rows)))
        pair_row.append(np.repeat(np.array(rows), hi - lo))
        pair_question.append(np.full(len(rows) * (hi - lo), question))
    return (
        np.concatenate(pair_question),
        np.concatenate(pair_row),
        np.concatenate(pair_candidate),
    )


@torch.no_grad()
def predict_pairs(
    model: ForwardModel,
    data: Prepared,
    pair_row: np.ndarray,
    pair_candidate: np.ndarray,
    top_k: int,
    device: str,
    fragments: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """組ごとに予測の強い枠 top_k 個を選び、組の区切りと、枠の m/z と確率を返す。"""
    counts, mz_parts, probability_parts = [], [], []
    sizes = np.diff(data.structures.fragment_offsets.cpu().numpy())[pair_candidate]
    for index, (start, end) in enumerate(fragment_batches(sizes, fragments)):
        row = torch.from_numpy(pair_row[start:end]).long().to(device)
        candidate = torch.from_numpy(pair_candidate[start:end]).long().to(device)
        with mixed_precision():
            logits, mz, pair = model(
                data.structures, candidate, data.conditions.take(row)
            )
        probability = slot_probabilities(logits.float(), pair, len(row)).double()
        order = torch.argsort(pair.double() - probability)
        sorted_pair = pair[order]
        count = torch.bincount(sorted_pair, minlength=len(row))
        first = torch.cumsum(count, 0) - count
        rank = torch.arange(len(order), device=device) - first[sorted_pair]
        chosen = order[rank < top_k]
        counts.append(count.clamp(max=top_k).cpu().numpy())
        mz_parts.append(mz[chosen].float().cpu().numpy())
        probability_parts.append(probability[chosen].float().cpu().numpy())
        if index % 500 == 0:
            print(f"{start}/{len(pair_row)}", flush=True)
    return (
        np.r_[0, np.cumsum(np.concatenate(counts))],
        np.concatenate(mz_parts),
        np.concatenate(probability_parts),
    )


def predict_questions(
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    fold: int,
    device: str = "cuda",
) -> None:
    """fold の問いのスペクトルと候補の全部の組について、予測の強い枠 forward_top_k 個を保存する。"""
    _, data = load_training(cfg, pool, device)
    out = folder / "forward" / f"fold{fold}"
    model = load_forward(cfg, out / "model.pt", device)
    pair_question, pair_row, pair_candidate = question_pairs(
        table.filter(pl.col("fold") == fold).filter(pl.col("hi") > pl.col("lo"))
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
    np.save(out / "pair_question.npy", pair_question)
    np.save(out / "pair_row.npy", pair_row)
    np.save(out / "pair_candidate.npy", pair_candidate)
    np.save(out / "pair_offsets.npy", offsets)
    np.save(out / "predicted_mz.npy", mz)
    np.save(out / "predicted_probability.npy", probability)


@torch.no_grad()
def fragment_explained(
    data: Prepared,
    pair_row: np.ndarray,
    pair_candidate: np.ndarray,
    tolerance: float,
    fragments: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """組ごとの、候補の断片の枠で説明できるピークの強度の割合と本数の割合。ピークのないスペクトルは欠損。

    学習した強度は使わない。枠とピークの誤差で一致を重み付けする。
    NOTE: 水素のずれを ±2 まで許すと偶然の一致が増え、誤差で重み付けすると異性体の見分けが良くなる（旧版の v011）
    """
    offsets = data.structures.fragment_offsets
    explained, counted = [], []
    sizes = np.diff(offsets.cpu().numpy())[pair_candidate]
    for start, end in fragment_batches(sizes, fragments):
        row = torch.from_numpy(pair_row[start:end]).long().to(device)
        structure = torch.from_numpy(pair_candidate[start:end]).long().to(device)
        first = offsets[structure]
        pair, position = expand_ranges(first, offsets[structure + 1] - first)
        condition = data.conditions.take(row)
        mz = slot_positions(
            data.structures.fragment_masses[position].double(),
            condition.carrier[pair],
            condition.proton[pair],
        )[:, EXPLAINED_SHIFTS]
        owner, target_mz, share = data.targets.take(row)
        flat = mz.flatten()
        nearest, matched = nearest_peak(
            flat,
            pair.repeat_interleave(mz.shape[1] * mz.shape[2]),
            owner,
            target_mz,
            tolerance,
        )
        error = target_mz[nearest[matched]] - flat[matched]
        hit = torch.zeros(len(owner), device=device, dtype=torch.float64)
        hit.scatter_reduce_(
            0, nearest[matched], (-((error / EXPLAINED_ERROR) ** 2)).exp(), "amax"
        )
        total = torch.zeros(len(row), device=device, dtype=torch.float64)
        peaks = torch.bincount(owner, minlength=len(row))
        missing = (peaks == 0).cpu().numpy()
        strength = total.clone().index_add_(0, owner, hit * share.double())
        count = total.clone().index_add_(0, owner, hit) / peaks.clamp(min=1)
        explained.append(np.where(missing, np.nan, strength.cpu().numpy()))
        counted.append(np.where(missing, np.nan, count.cpu().numpy()))
    return np.concatenate(explained), np.concatenate(counted)


def build_fragment_features(
    cfg: Config,
    table: pl.DataFrame,
    pool: pl.DataFrame,
    folder: Path,
    device: str = "cuda",
) -> pl.DataFrame:
    """fold の問いの、候補ごとの断片で説明できる割合の表。スペクトルの間の平均と最大の列。"""
    _, data = load_training(cfg, pool, device)
    pair_question, pair_row, pair_candidate = question_pairs(
        table.filter(
            pl.col("fold").is_in(list(cfg.folds)) & (pl.col("hi") > pl.col("lo"))
        )
    )
    print(f"pairs {len(pair_row)}", flush=True)
    explained, counted = fragment_explained(
        data,
        pair_row,
        pair_candidate,
        cfg.tolerance,
        cfg.forward_batch_fragments,
        device,
    )
    rows = (
        pl.DataFrame(
            {
                "question": pair_question,
                "pool_index": pair_candidate,
                "frag_explained": explained,
                "frag_count": counted,
            }
        )
        .with_columns(pl.col("frag_explained", "frag_count").fill_nan(None))
        .group_by("question", "pool_index")
        .agg(
            pl.col("frag_explained").mean().alias("frag_explained_mean"),
            pl.col("frag_explained").max().alias("frag_explained_max"),
            pl.col("frag_count").mean().alias("frag_count_mean"),
            pl.col("frag_count").max().alias("frag_count_max"),
        )
        .sort("question", "pool_index")
    )
    (folder / "features").mkdir(parents=True, exist_ok=True)
    rows.write_parquet(folder / "features" / "fragments.parquet")
    return rows
