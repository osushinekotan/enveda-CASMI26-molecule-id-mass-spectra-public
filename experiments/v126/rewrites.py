"""既知の構造を書き換えて新しい構造を作るための、書き換えの一覧。

反応 SMARTS は、np-examples の正解と一番似た既知の構造の分子式の差の数え上げから選んだもの（旧版の v023、v030、v044）。
群は 2 つ。core はいつも使い、addition（天然物の基を付ける向き）は作る構造がとても多いので別枠で数を絞る。
"""

from collections.abc import Iterator
from functools import cache
from typing import NamedTuple

from rdkit import Chem
from rdkit.Chem import rdChemReactions

_C = 12.0
_H = 1.00782503207
_O = 15.99491461956
_S = 31.9720711744


class Edit(NamedTuple):
    # 書き換えの名前と、作った構造 − 種 の分子式の差と精密質量の差
    name: str
    delta: str
    mass: float
    # 種 >> 作った構造 の反応 SMARTS。どれも、当てられる位置ごとに 1 つの構造を作る
    smarts: tuple[str, ...]


_CH2 = _C + 2 * _H
_HEXOSE = 6 * _C + 10 * _H + 5 * _O
_ACETYL = 2 * _C + 2 * _H + _O
_H2 = 2 * _H
_ORIGINAL = (
    Edit("hydroxylation", "+O", _O, ("[cH:1]>>[c:1]O", "[CX4;!H0:1]>>[C:1]O")),
    Edit(
        "dehydroxylation", "-O", -_O, ("[c:1][OX2H1]>>[c:1]", "[CX4:1][OX2H1]>>[C:1]")
    ),
    Edit(
        "methylation",
        "+CH2",
        _CH2,
        (
            "[OX2H1:1]>>[O:1]C",
            "[N;!H0;!$(N=*):1]>>[N:1]C",
            "[nH:1]>>[n:1]C",
            "[cH:1]>>[c:1]C",
        ),
    ),
    Edit(
        "demethylation",
        "-CH2",
        -_CH2,
        (
            "[O:1][CH3]>>[O:1]",
            "[N:1][CH3]>>[N:1]",
            "[n:1][CH3]>>[n:1]",
            "[c:1][CH3]>>[c:1]",
        ),
    ),
    # NOTE: 分子式の差が ±CH2 の仲間には、メチル基の付け外しのほかに、鎖の長さだけ違う同族体（脂肪酸など）がある
    Edit("homologation", "+CH2", _CH2, ("[CX4;!R:1]-[CX4;!R:2]>>[C:1]C[C:2]",)),
    Edit(
        "dehomologation", "-CH2", -_CH2, ("[CX4;!R:1]-[CH2;!R]-[CX4;!R:2]>>[C:1][C:2]",)
    ),
    Edit("methoxylation", "+CH2O", _CH2 + _O, ("[cH:1]>>[c:1]OC",)),
    Edit("demethoxylation", "-CH2O", -(_CH2 + _O), ("[c:1][OX2][CH3]>>[c:1]",)),
    # NOTE: 採点キーは立体を除くので、六炭糖（グルコース、ガラクトースなど）はピラノースの 2D の形 1 つで足りる
    Edit("hexosylation", "+C6H10O5", _HEXOSE, ("[OX2H1:1]>>[O:1]C1OC(CO)C(O)C(O)C1O",)),
    Edit(
        "dehexosylation",
        "-C6H10O5",
        -_HEXOSE,
        ("[OX2:1][CH1]1O[CH1]([CH2][OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",),
    ),
    Edit("acetylation", "+C2H2O", _ACETYL, ("[OX2H1:1]>>[O:1]C(C)=O",)),
    Edit("deacetylation", "-C2H2O", -_ACETYL, ("[OX2:1]C(=O)[CH3]>>[O:1]",)),
    # NOTE: 水素 1 組の付け外しは、鎖の二重結合の有無とケトン・アルコールの違いをまとめて扱う。足す候補 12 種類の中で、クラス 3 役の上限を一番上げた（v030 の下見）
    Edit(
        "hydrogenation",
        "+H2",
        _H2,
        ("[C:1]=[C:2]>>[C:1][C:2]", "[#6:2][CX3:1](=O)[#6:3]>>[#6:2][C:1](O)[#6:3]"),
    ),
    Edit(
        "dehydrogenation",
        "-H2",
        -_H2,
        (
            "[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]",
            "[#6:2][CX4;H1:1]([OH1])[#6:3]>>[#6:2][C:1](=O)[#6:3]",
        ),
    ),
)


_DEOXYHEXOSE = 6 * _C + 10 * _H + 4 * _O
_PENTOSE = 5 * _C + 8 * _H + 4 * _O
_GLUCURONIC = 6 * _C + 8 * _H + 6 * _O
_RUTINOSE = _HEXOSE + _DEOXYHEXOSE
_SO3 = _S + 3 * _O
_PRENYL = 5 * _C + 8 * _H
_COUMAROYL = 9 * _C + 6 * _H + 2 * _O
_CAFFEOYL = 9 * _C + 6 * _H + 3 * _O
_FERULOYL = 10 * _C + 8 * _H + 3 * _O
_GALLOYL = 7 * _C + 4 * _H + 4 * _O
_MALONYL = 3 * _C + 2 * _H + 3 * _O
# 植物の天然物でよくある糖・硫酸・プレニル基・アシル基の付け外しで、EDITS にないもの（v044）。並べ替えの losses 群の抜け（デオキシ糖・五炭糖・グルクロン酸・硫酸）と合わせた。
# NOTE: 外す向きは、付けた基がそのまま残っている形（糖の水酸基や芳香環に別の置換がない）だけを外し、別の書き換えを混ぜない
_NATURAL = (
    Edit(
        "rhamnosylation",
        "+C6H10O4",
        _DEOXYHEXOSE,
        ("[OX2H1:1]>>[O:1]C1OC(C)C(O)C(O)C1O",),
    ),
    Edit(
        "derhamnosylation",
        "-C6H10O4",
        -_DEOXYHEXOSE,
        ("[OX2:1][CH1]1O[CH1]([CH3])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",),
    ),
    # 五炭糖はピラノース（キシロースなど）とフラノース（アラビノフラノースなど）の両方
    Edit(
        "pentosylation",
        "+C5H8O4",
        _PENTOSE,
        ("[OX2H1:1]>>[O:1]C1OCC(O)C(O)C1O", "[OX2H1:1]>>[O:1]C1OC(CO)C(O)C1O"),
    ),
    Edit(
        "depentosylation",
        "-C5H8O4",
        -_PENTOSE,
        (
            "[OX2:1][CH1]1O[CH2][CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
            "[OX2:1][CH1]1O[CH1]([CH2][OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
        ),
    ),
    Edit(
        "glucuronidation",
        "+C6H8O6",
        _GLUCURONIC,
        ("[OX2H1:1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O",),
    ),
    Edit(
        "deglucuronidation",
        "-C6H8O6",
        -_GLUCURONIC,
        ("[OX2:1][CH1]1O[CH1](C(=O)[OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",),
    ),
    # ルチノシド（ラムノースが 6 位に付いたグルコース）は、六炭糖とデオキシ糖の 2 回分を 1 回で付け外す
    Edit(
        "rutinosylation",
        "+C12H20O9",
        _RUTINOSE,
        ("[OX2H1:1]>>[O:1]C1OC(COC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O",),
    ),
    Edit(
        "derutinosylation",
        "-C12H20O9",
        -_RUTINOSE,
        (
            "[OX2:1][CH1]1O[CH1]([CH2]O[CH1]2O[CH1]([CH3])[CH1]([OH1])[CH1]([OH1])[CH1]2[OH1])[CH1]([OH1])[CH1]([OH1])[CH1]1[OH1]>>[O:1]",
        ),
    ),
    Edit("sulfation", "+SO3", _SO3, ("[OX2H1:1]>>[O:1]S(=O)(=O)O",)),
    Edit("desulfation", "-SO3", -_SO3, ("[OX2:1]S(=O)(=O)[OX2H1]>>[O:1]",)),
    Edit(
        "prenylation",
        "+C5H8",
        _PRENYL,
        ("[cH:1]>>[c:1]CC=C(C)C", "[OX2H1:1]>>[O:1]CC=C(C)C"),
    ),
    Edit(
        "deprenylation",
        "-C5H8",
        -_PRENYL,
        (
            "[c:1][CH2][CH1]=[CX3]([CH3])[CH3]>>[c:1]",
            "[OX2:1][CH2][CH1]=[CX3]([CH3])[CH3]>>[O:1]",
        ),
    ),
    Edit(
        "coumaroylation",
        "+C9H6O2",
        _COUMAROYL,
        ("[OX2H1:1]>>[O:1]C(=O)C=Cc1ccc(O)cc1",),
    ),
    Edit(
        "decoumaroylation",
        "-C9H6O2",
        -_COUMAROYL,
        ("[OX2:1]C(=O)[CH1]=[CH1]c1[cH1][cH1]c([OH1])[cH1][cH1]1>>[O:1]",),
    ),
    Edit(
        "caffeoylation",
        "+C9H6O3",
        _CAFFEOYL,
        ("[OX2H1:1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1",),
    ),
    Edit(
        "decaffeoylation",
        "-C9H6O3",
        -_CAFFEOYL,
        ("[OX2:1]C(=O)[CH1]=[CH1]c1[cH1][cH1]c([OH1])c([OH1])[cH1]1>>[O:1]",),
    ),
    Edit(
        "feruloylation",
        "+C10H8O3",
        _FERULOYL,
        ("[OX2H1:1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1",),
    ),
    Edit(
        "deferuloylation",
        "-C10H8O3",
        -_FERULOYL,
        ("[OX2:1]C(=O)[CH1]=[CH1]c1[cH1][cH1]c([OH1])c(O[CH3])[cH1]1>>[O:1]",),
    ),
    Edit(
        "galloylation",
        "+C7H4O4",
        _GALLOYL,
        ("[OX2H1:1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1",),
    ),
    Edit(
        "degalloylation",
        "-C7H4O4",
        -_GALLOYL,
        ("[OX2:1]C(=O)c1[cH1]c([OH1])c([OH1])c([OH1])[cH1]1>>[O:1]",),
    ),
    Edit("malonylation", "+C3H2O3", _MALONYL, ("[OX2H1:1]>>[O:1]C(=O)CC(=O)O",)),
    Edit(
        "demalonylation",
        "-C3H2O3",
        -_MALONYL,
        ("[OX2:1]C(=O)[CH2]C(=O)[OH1]>>[O:1]",),
    ),
)
# NOTE: 当たりあたりの構造が多い 2 種類は外した（methoxylation は構造 26 万個で当たり 15、dehydrogenation は 27 万個で当たり 7。下見の gen_gate.py）
_DROPPED = ("methoxylation", "dehydrogenation")
CORE = (
    *(edit for edit in _ORIGINAL if edit.name not in _DROPPED),
    *(edit for edit in _NATURAL if edit.name.startswith("de")),
)
ADDITIONS = tuple(edit for edit in _NATURAL if not edit.name.startswith("de"))
GROUPS = {"core": CORE, "addition": ADDITIONS}


@cache
def reactions(smarts: tuple[str, ...]) -> tuple[rdChemReactions.ChemicalReaction, ...]:
    return tuple(rdChemReactions.ReactionFromSmarts(item) for item in smarts)


def apply_edit(mol: Chem.Mol, edit: Edit) -> Iterator[str]:
    """立体を除いた種 mol に edit を当てた構造の SMILES（重複を含む）。化学的に無効になった構造は捨てる。"""
    for reaction in reactions(edit.smarts):
        for outcome in reaction.RunReactants((mol,)):
            product = outcome[0]
            try:
                Chem.SanitizeMol(product)
            except (ValueError, RuntimeError):
                continue
            yield Chem.MolToSmiles(product)
