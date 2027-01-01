"""Genshin Impact deterministic damage calculation engine (Miao-Plugin compatible formulas).

Implements the full Genshin Impact 1.0 - 7.x damage multiplier pipeline:
  Direct / Amplifying / Quicken:
    (BaseStat * SkillMult + Additive) * (1 + DmgBonus) * ReactionMult * CritMult * DefMult * ResMult
  Transformative (Hyperbloom, Swirl, Electro-Charged, Superconduct, etc.):
    LevelMult * ReactionCoeff * (1 + 16*EM/(EM+2000) + ReactionBonus) * ResMult
  Lunar Reactions (6.x Nod-Krai: 月感电 / 月绽放 / 月结晶):
    Ignores DEF and standard elemental DMG bonus; scales with 6*EM/(EM+2000) + LunarBonus,
    supports Crit (CR/CD) and Elevation multiplier.
  Stellar Reactions (7.x Snezhnaya: 星超导 / 星扩散):
    Dynamic domain stack multiplier (0.05*stacks + 1.4, max 2.0 at 12 stacks),
    scales with 6*EM/(EM+2000) + StellarBonus, supports Crit (CR/CD) and Elevation multiplier.
Default target: Lv.103 Ruin Guard (10% base elemental resistance), matching Miao-Plugin convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .damage_specs import CHARACTER_DAMAGE_SPECS, CharDamageSpec, SkillSpec

# Skill level scaling curve relative to Lv.10 (matches Genshin standard talent growth Lv.1..15)
_TALENT_SCALE: dict[int, float] = {
    1: 0.556,
    2: 0.597,
    3: 0.639,
    4: 0.694,
    5: 0.736,
    6: 0.778,
    7: 0.833,
    8: 0.889,
    9: 0.944,
    10: 1.000,
    11: 1.056,
    12: 1.111,
    13: 1.181,
    14: 1.250,
    15: 1.319,
}

# Transformative / Quicken base level multiplier (Lv.70..100)
_LEVEL_MULTIPLIER: dict[int, float] = {
    70: 765.64,
    80: 1077.44,
    85: 1253.84,
    90: 1446.85,
    95: 1715.10,
    100: 2030.07,
}


def _level_mult(level: int) -> float:
    lv = max(1, min(100, int(level or 90)))
    if lv in _LEVEL_MULTIPLIER:
        return _LEVEL_MULTIPLIER[lv]
    if lv < 70:
        return 765.64 * (lv / 70.0) ** 1.5
    keys = sorted(_LEVEL_MULTIPLIER.keys())
    for i in range(len(keys) - 1):
        lo, hi = keys[i], keys[i + 1]
        if lo <= lv <= hi:
            ratio = (lv - lo) / (hi - lo)
            return _LEVEL_MULTIPLIER[lo] + ratio * (_LEVEL_MULTIPLIER[hi] - _LEVEL_MULTIPLIER[lo])
    return 1446.85


def _talent_mult(lv10_pct: float, level: int) -> float:
    lv = max(1, min(15, int(level or 10)))
    return lv10_pct * _TALENT_SCALE.get(lv, 1.0)


def _def_multiplier(
    char_lv: int,
    enemy_lv: int = 103,
    def_shred: float = 0.0,
    def_ignore: float = 0.0,
) -> float:
    c = char_lv + 100.0
    e = (enemy_lv + 100.0) * max(0.0, 1.0 - def_shred) * max(0.0, 1.0 - def_ignore)
    return c / (c + e)


def _res_multiplier(base_res: float = 0.10, res_shred: float = 0.0) -> float:
    res = base_res - res_shred
    if res < 0.0:
        return 1.0 - res / 2.0
    if res < 0.75:
        return 1.0 - res
    return 1.0 / (1.0 + 4.0 * res)


def _amp_multiplier(base_coeff: float, em: float, reaction_bonus: float = 0.0) -> float:
    em_bonus = (2.78 * em) / (em + 1400.0) if em > 0 else 0.0
    return base_coeff * (1.0 + em_bonus + reaction_bonus)


def _quicken_additive(char_lv: int, coeff: float, em: float, reaction_bonus: float = 0.0) -> float:
    em_bonus = (5.0 * em) / (em + 1200.0) if em > 0 else 0.0
    return _level_mult(char_lv) * coeff * (1.0 + em_bonus + reaction_bonus)


def _lunar_em_bonus(em: float) -> float:
    """Lunar / Stellar EM scaling curve: 6 * EM / (EM + 2000)."""
    return (6.0 * em) / (em + 2000.0) if em > 0 else 0.0


def _stellar_stack_coeff(stacks: int = 12) -> float:
    """Stellar domain (极星辉域) dynamic base reaction coefficient: 0.05 * stacks + 1.4 (1..12 stacks)."""
    s = max(0, min(12, int(stacks)))
    if s <= 0:
        return 1.0
    return 0.05 * s + 1.4


@dataclass(slots=True)
class DamageRow:
    title: str
    crit_dmg: int
    avg_dmg: int
    is_non_crit: bool = False


@dataclass(slots=True)
class CalcContext:
    char_lv: int
    cons: int
    element: str
    hp: float
    atk: float
    base_atk: float
    def_val: float
    em: float
    er: float  # percentage e.g. 274.2
    crit_rate: float  # decimal e.g. 0.781
    crit_dmg: float  # decimal e.g. 1.640
    dmg_bonus: float  # decimal e.g. 0.696
    talents: tuple[int, int, int]  # (A, E, Q)
    set_counts: dict[str, int]
    weapon_name: str
    weapon_refine: int
    heal_bonus: float = 0.0  # decimal e.g. 0.359 from Healing Bonus circlet
    enemy_lv: int = 103

    def has_4pc(self, keyword: str) -> bool:
        return any(keyword in k and v >= 4 for k, v in self.set_counts.items())

    def compute_direct(
        self,
        *,
        base_damage: float,
        dmg_type: str = "skill",  # normal | charged | skill | burst | generic
        extra_dmg_bonus: float = 0.0,
        extra_crit_rate: float = 0.0,
        extra_crit_dmg: float = 0.0,
        def_shred: float = 0.0,
        def_ignore: float = 0.0,
        res_shred: float = 0.0,
        amp_coeff: float = 0.0,  # 1.5 or 2.0
        quicken_coeff: float = 0.0,  # 1.15 (Aggravate) or 1.25 (Spread)
        reaction_bonus: float = 0.0,
        extra_em: float = 0.0,
        additive: float = 0.0,
    ) -> tuple[int, int]:
        em = self.em + extra_em
        dmg_bonus = self.dmg_bonus + extra_dmg_bonus
        cr = self.crit_rate + extra_crit_rate
        cd = self.crit_dmg + extra_crit_dmg
        r_bonus = reaction_bonus

        # Automatic 4-piece artifact set bonuses (1.0 - 7.x)
        if self.has_4pc("绝缘") and dmg_type == "burst":
            dmg_bonus += min(0.75, (self.er / 100.0) * 0.25)
        if self.has_4pc("黄金剧团") and dmg_type == "skill":
            dmg_bonus += 0.70
        if self.has_4pc("逐影猎人"):
            cr += 0.36
            if dmg_type in ("normal", "charged"):
                dmg_bonus += 0.15
        if self.has_4pc("黑曜秘典"):
            cr += 0.40
            dmg_bonus += 0.15
        if self.has_4pc("烬城勇者绘卷"):
            dmg_bonus += 0.40
        if self.has_4pc("长夜之誓") and dmg_type == "plunge":
            dmg_bonus += 0.75
        if self.has_4pc("炽烈的炎之魔女"):
            r_bonus += 0.15
            dmg_bonus += 0.075
        if self.has_4pc("深林的记忆") and self.element == "Dendro":
            res_shred += 0.30
        if self.has_4pc("翠绿之影"):
            res_shred += 0.40
        if self.has_4pc("谐律异想断章"):
            dmg_bonus += 0.54
        if self.has_4pc("深廊终曲") and dmg_type in ("normal", "burst"):
            dmg_bonus += 0.60
        if self.has_4pc("追忆之注连") and dmg_type in ("normal", "charged", "plunge"):
            dmg_bonus += 0.50
        if self.has_4pc("冰风迷途"):
            cr += 0.20
        if self.has_4pc("饰金之梦"):
            em += 150.0
        if self.has_4pc("角斗士") and dmg_type == "normal":
            dmg_bonus += 0.35
        if self.has_4pc("流浪大地的乐团") and dmg_type == "charged":
            dmg_bonus += 0.35
        if self.has_4pc("回声之林夜话"):
            dmg_bonus += 0.50
        if self.has_4pc("苍白之火"):
            dmg_bonus += 0.25
        if self.has_4pc("华馆梦醒形骸记") and self.element == "Geo":
            dmg_bonus += 0.24
        if self.has_4pc("沉沦之心") and dmg_type in ("normal", "charged"):
            dmg_bonus += 0.30
        if self.has_4pc("水仙之梦") and self.element == "Hydro":
            dmg_bonus += 0.15
        if self.has_4pc("沙上楼阁史话") and dmg_type in ("normal", "charged", "plunge"):
            dmg_bonus += 0.40
        if self.has_4pc("如雷的盛怒"):
            r_bonus += 0.20
        if self.has_4pc("花海甘露之光") and dmg_type in ("skill", "burst"):
            dmg_bonus += 0.40
        if self.has_4pc("未竟的遐思"):
            dmg_bonus += 0.50
        if self.has_4pc("穹境示现之夜"):
            cr += 0.30
        if self.has_4pc("纺月的夜歌"):
            em += 120.0

        # Common weapon passive effects (R1..R5 scaled linearly)
        r = max(1, min(5, self.weapon_refine))
        r_scale = 1.0 + 0.25 * (r - 1)
        w = self.weapon_name
        if "渔获" in w and dmg_type == "burst":
            dmg_bonus += 0.16 * r_scale
            cr += 0.06 * r_scale
        elif "静水流涌" in w and dmg_type == "skill":
            dmg_bonus += 0.24 * r_scale
        elif "万世流涌" in w and dmg_type == "charged":
            dmg_bonus += 0.42 * r_scale
        elif "若水" in w:
            dmg_bonus += 0.20 * r_scale
        elif "赤月之形" in w:
            dmg_bonus += 0.36 * r_scale
        elif "焚曜千阳" in w:
            cd += 0.20 * r_scale
        elif "雾切" in w:
            dmg_bonus += 0.28 * r_scale
        elif "匣里灭辰" in w:
            dmg_bonus += 0.20 * r_scale
        elif "神乐之真意" in w and dmg_type == "skill":
            dmg_bonus += 0.36 * r_scale
        elif "飞雷" in w and dmg_type == "normal":
            dmg_bonus += 0.40 * r_scale
        elif "冬极白星" in w and dmg_type in ("skill", "burst"):
            dmg_bonus += 0.12 * r_scale
        elif "波乱月白" in w and dmg_type == "normal":
            dmg_bonus += 0.40 * r_scale
        elif "图莱杜拉" in w and dmg_type == "normal":
            dmg_bonus += 0.48 * r_scale
        elif "最初的大魔术" in w and dmg_type == "charged":
            dmg_bonus += 0.16 * r_scale
        elif "金流监督" in w and dmg_type in ("normal", "charged"):
            dmg_bonus += 0.42 * r_scale
        elif "裁断" in w and dmg_type == "skill":
            dmg_bonus += 0.36 * r_scale
        elif ("有乐御簾切" in w and dmg_type in ("normal", "skill")) or "赦罪" in w:
            dmg_bonus += 0.48 * r_scale
        elif "柔灯挽歌" in w:
            dmg_bonus += 0.36 * r_scale
        elif "山王长牙" in w and dmg_type in ("skill", "burst"):
            dmg_bonus += 0.60 * r_scale
        elif ("冲浪时光" in w and dmg_type == "normal") or (
            "星鹫赤羽" in w and dmg_type in ("charged", "burst")
        ):
            dmg_bonus += 0.48 * r_scale
        elif "鹤鸣余音" in w and dmg_type == "plunge":
            dmg_bonus += 0.28 * r_scale
        elif "溢彩心念" in w and dmg_type == "plunge":
            cd += 0.68 * r_scale
        elif "苍耀" in w:
            cd += 0.40 * r_scale
        elif "秘星典谕" in w:
            cd += 0.24 * r_scale
            em += 48.0 * r_scale

        add_total = additive
        if quicken_coeff > 0:
            add_total += _quicken_additive(self.char_lv, quicken_coeff, em, r_bonus)

        raw = (base_damage + add_total) * (1.0 + dmg_bonus)
        if amp_coeff > 0:
            raw *= _amp_multiplier(amp_coeff, em, r_bonus)

        raw *= _def_multiplier(self.char_lv, self.enemy_lv, def_shred, def_ignore)
        raw *= _res_multiplier(0.10, res_shred)

        cr_clamped = max(0.0, min(1.0, cr))
        crit_val = int(round(raw * (1.0 + cd)))
        avg_val = int(round(raw * (1.0 + cr_clamped * cd)))
        return crit_val, avg_val

    def compute_transformative(
        self,
        coeff: float,
        *,
        res_shred: float = 0.0,
        reaction_bonus: float = 0.0,
        extra_em: float = 0.0,
    ) -> int:
        em = self.em + extra_em
        r_bonus = reaction_bonus
        if self.has_4pc("乐园遗落之花"):
            r_bonus += 0.80
        if self.has_4pc("翠绿之影"):
            r_bonus += 0.60
            res_shred += 0.40
        em_bonus = (16.0 * em) / (em + 2000.0) if em > 0 else 0.0
        val = _level_mult(self.char_lv) * coeff * (1.0 + em_bonus + r_bonus)
        val *= _res_multiplier(0.10, res_shred)
        return int(round(val))

    def compute_lunar(
        self,
        *,
        base_damage: float = 0.0,
        reaction_coeff: float = 1.8,
        base_mult_bonus: float = 0.0,
        lunar_bonus: float = 0.0,
        extra_em: float = 0.0,
        extra_crit_rate: float = 0.0,
        extra_crit_dmg: float = 0.0,
        res_shred: float = 0.0,
        elevation: float = 0.0,
        additive: float = 0.0,
        is_direct: bool = True,
    ) -> tuple[int, int]:
        """Compute Lunar Reaction damage (月感电 / 月绽放 / 月结晶).

        Lunar reactions ignore DEF and standard elemental DMG bonus, use the
        6*EM/(EM+2000) EM curve, and CAN CRIT with full CR/CD scaling.
        """
        em = self.em + extra_em
        cr = self.crit_rate + extra_crit_rate
        cd = self.crit_dmg + extra_crit_dmg
        l_bonus = lunar_bonus

        if self.has_4pc("穹境示现之夜"):
            cr += 0.30
            l_bonus += 0.10
        if self.has_4pc("纺月的夜歌"):
            em += 120.0
            l_bonus += 0.10
        if self.has_4pc("饰金之梦"):
            em += 150.0
        if self.has_4pc("深林的记忆") and self.element == "Dendro":
            res_shred += 0.30

        if is_direct and base_damage > 0:
            core = base_damage * (1.0 + base_mult_bonus) * reaction_coeff
        else:
            core = _level_mult(self.char_lv) * reaction_coeff * (1.0 + base_mult_bonus)

        raw = (core * (1.0 + _lunar_em_bonus(em) + l_bonus) + additive)
        raw *= _res_multiplier(0.10, res_shred)
        raw *= (1.0 + elevation)

        cr_clamped = max(0.0, min(1.0, cr))
        crit_val = int(round(raw * (1.0 + cd)))
        avg_val = int(round(raw * (1.0 + cr_clamped * cd)))
        return crit_val, avg_val

    def compute_stellar(
        self,
        *,
        base_damage: float = 0.0,
        stacks: int = 12,
        base_mult_bonus: float = 0.0,
        skill_mult_bonus: float = 0.0,
        stellar_bonus: float = 0.0,
        extra_em: float = 0.0,
        extra_crit_rate: float = 0.0,
        extra_crit_dmg: float = 0.0,
        res_shred: float = 0.0,
        elevation: float = 0.0,
        additive: float = 0.0,
    ) -> tuple[int, int]:
        """Compute Stellar Reaction damage (星超导 / 星扩散).

        Uses dynamic domain stack coefficient (0.05*stacks + 1.4, max 2.0 at 12 stacks),
        6*EM/(EM+2000) EM curve, Crit multiplier, and Elevation multiplier;
        ignores standard elemental DMG bonus and DEF.
        """
        em = self.em + extra_em
        cr = self.crit_rate + extra_crit_rate
        cd = self.crit_dmg + extra_crit_dmg
        s_bonus = stellar_bonus

        if self.has_4pc("饰金之梦"):
            em += 150.0
        if "秘星典谕" in self.weapon_name:
            r = max(1, min(5, self.weapon_refine))
            r_scale = 1.0 + 0.25 * (r - 1)
            cd += 0.24 * r_scale
            em += 48.0 * r_scale

        coeff = _stellar_stack_coeff(stacks)
        base_core = base_damage if base_damage > 0 else _level_mult(self.char_lv)
        raw = (
            base_core
            * (1.0 + base_mult_bonus)
            * (1.0 + skill_mult_bonus)
            * coeff
            * (1.0 + _lunar_em_bonus(em) + s_bonus)
            + additive
        )
        raw *= _res_multiplier(0.10, res_shred)
        raw *= (1.0 + elevation)

        cr_clamped = max(0.0, min(1.0, cr))
        crit_val = int(round(raw * (1.0 + cd)))
        avg_val = int(round(raw * (1.0 + cr_clamped * cd)))
        return crit_val, avg_val

    def compute_heal(self, base_heal: float, *, extra_hb: float = 0.0) -> int:
        hb = self.heal_bonus + extra_hb
        if self.has_4pc("被怜爱的少女") or self.has_4pc("海染砗磲") or self.has_4pc("昔时之歌"):
            hb += 0.15
        return int(round(base_heal * (1.0 + hb)))

    def compute_shield(self, base_shield: float, *, absorb_mult: float = 1.0) -> int:
        bonus = 0.30 if self.has_4pc("千岩牢固") else 0.0
        return int(round(base_shield * absorb_mult * (1.0 + bonus)))


def _calc_raiden(ctx: CalcContext) -> list[DamageRow]:
    _, e_lv, q_lv = ctx.talents
    # Passive: 0.4% Electro DMG per 1% ER above 100% (Enka already includes this in Electro DMG)
    # E buff: 0.30% burst DMG per burst energy (90 -> 27% burst DMG at Lv.9+)
    e_burst_buff = min(0.27, 0.003 * 90 * _talent_mult(1.0, e_lv))
    def_ign = 0.60 if ctx.cons >= 2 else 0.0

    # Q initial slash (full 60 resolve stacks): Lv.10 = 721.44% + 60 * 7.00% = 1141.44%
    q_init_mult = _talent_mult(7.2144 + 60 * 0.0700, q_lv)
    q_init_c, q_init_a = ctx.compute_direct(
        base_damage=ctx.atk * q_init_mult,
        dmg_type="burst",
        extra_dmg_bonus=e_burst_buff,
        def_ignore=def_ign,
    )
    # Q zero-resolve initial slash
    q_zero_mult = _talent_mult(7.2144, q_lv)
    q_zero_c, q_zero_a = ctx.compute_direct(
        base_damage=ctx.atk * q_zero_mult,
        dmg_type="burst",
        extra_dmg_bonus=e_burst_buff,
        def_ignore=def_ign,
    )
    # Q charged attack (full resolve): Lv.10 = (109.9%+132.7%) + 60*1.31%*2 ≈ 399.8%
    q_ca_mult = _talent_mult(2.426 + 60 * 0.0262, q_lv)
    q_ca_c, q_ca_a = ctx.compute_direct(
        base_damage=ctx.atk * q_ca_mult,
        dmg_type="burst",
        extra_dmg_bonus=e_burst_buff,
        def_ignore=def_ign,
    )
    # E coordinated attack: Lv.10 = 75.6%
    e_coord_c, e_coord_a = ctx.compute_direct(
        base_damage=ctx.atk * _talent_mult(0.756, e_lv),
        dmg_type="skill",
    )
    # Q initial slash Aggravate (full resolve)
    q_agg_c, q_agg_a = ctx.compute_direct(
        base_damage=ctx.atk * q_init_mult,
        dmg_type="burst",
        extra_dmg_bonus=e_burst_buff,
        def_ignore=def_ign,
        quicken_coeff=1.15,
    )
    return [
        DamageRow("满愿力·梦想一刀（Q首刀）", q_init_c, q_init_a),
        DamageRow("无愿力·梦想一刀", q_zero_c, q_zero_a),
        DamageRow("满愿力·Q期间重击总伤", q_ca_c, q_ca_a),
        DamageRow("E协同攻击单次伤害", e_coord_c, e_coord_a),
        DamageRow("满愿力·超激化梦想一刀", q_agg_c, q_agg_a),
    ]


def _calc_furina(ctx: CalcContext) -> list[DamageRow]:
    _, e_lv, q_lv = ctx.talents
    # Passive A4: 0.7% Salon dmg per 1000 HP, max 28%
    a4_bonus = min(0.28, (ctx.hp / 1000.0) * 0.007)
    # Assume 4 teammates drained -> 140% multiplier on Salon Members
    salon_team_mult = 1.40
    # Q max fanfare (300 base, 400 at C1): 0.25% per stack at Lv.10 -> 75% (C0) / 100% (C1+)
    fanfare_dmg = (1.00 if ctx.cons >= 1 else 0.75) * _talent_mult(1.0, q_lv)

    # Crabaletta (海薇玛夫人): Lv.10 = 14.92% HP
    crab_mult = _talent_mult(0.1492, e_lv) * salon_team_mult
    crab_c, crab_a = ctx.compute_direct(
        base_damage=ctx.hp * crab_mult,
        dmg_type="skill",
        extra_dmg_bonus=a4_bonus,
    )
    crab_q_c, crab_q_a = ctx.compute_direct(
        base_damage=ctx.hp * crab_mult,
        dmg_type="skill",
        extra_dmg_bonus=a4_bonus + fanfare_dmg,
    )
    crab_vap_c, crab_vap_a = ctx.compute_direct(
        base_damage=ctx.hp * crab_mult,
        dmg_type="skill",
        extra_dmg_bonus=a4_bonus + fanfare_dmg,
        amp_coeff=2.0,
    )
    # Surintendante Chevalmarin (乌瑟勋爵): Lv.10 = 10.73% HP
    oct_c, oct_a = ctx.compute_direct(
        base_damage=ctx.hp * _talent_mult(0.1073, e_lv) * salon_team_mult,
        dmg_type="skill",
        extra_dmg_bonus=a4_bonus + fanfare_dmg,
    )
    # Q burst hit: Lv.10 = 20.54% HP
    q_c, q_a = ctx.compute_direct(
        base_damage=ctx.hp * _talent_mult(0.2054, q_lv),
        dmg_type="burst",
    )
    return [
        DamageRow("海薇玛夫人单次伤害（无Q）", crab_c, crab_a),
        DamageRow("满气氛·海薇玛夫人伤害", crab_q_c, crab_q_a),
        DamageRow("满气氛·海薇玛夫人蒸发", crab_vap_c, crab_vap_a),
        DamageRow("满气氛·乌瑟勋爵伤害", oct_c, oct_a),
        DamageRow("Q元素爆发展开伤害", q_c, q_a),
    ]


def _calc_neuvillette(ctx: CalcContext) -> list[DamageRow]:
    a_lv, e_lv, q_lv = ctx.talents
    # Passive A1: 3 stacks -> 160% multiplicative (1.6x); A4: 0.6% Hydro DMG per 1% HP > 30% (max 30%)
    a4_dmg = 0.30
    c2_cd = 0.42 if ctx.cons >= 2 else 0.0
    ca_mult = _talent_mult(0.1447, a_lv)

    ca1_c, ca1_a = ctx.compute_direct(
        base_damage=ctx.hp * ca_mult * 1.10,
        dmg_type="charged",
        extra_dmg_bonus=a4_dmg,
        extra_crit_dmg=c2_cd,
    )
    ca3_c, ca3_a = ctx.compute_direct(
        base_damage=ctx.hp * ca_mult * 1.60,
        dmg_type="charged",
        extra_dmg_bonus=a4_dmg,
        extra_crit_dmg=c2_cd,
    )
    ca3_vap_c, ca3_vap_a = ctx.compute_direct(
        base_damage=ctx.hp * ca_mult * 1.60,
        dmg_type="charged",
        extra_dmg_bonus=a4_dmg,
        extra_crit_dmg=c2_cd,
        amp_coeff=2.0,
    )
    e_c, e_a = ctx.compute_direct(
        base_damage=ctx.hp * _talent_mult(0.2316, e_lv),
        dmg_type="skill",
        extra_dmg_bonus=a4_dmg,
    )
    q_c, q_a = ctx.compute_direct(
        base_damage=ctx.hp * _talent_mult(0.4006, q_lv),
        dmg_type="burst",
        extra_dmg_bonus=a4_dmg,
    )
    return [
        DamageRow("3层天赋·重击单跳伤害", ca3_c, ca3_a),
        DamageRow("3层天赋·重击单轮(8跳)总伤", ca3_c * 8, ca3_a * 8),
        DamageRow("1层天赋·重击单跳伤害", ca1_c, ca1_a),
        DamageRow("3层天赋·重击单跳蒸发", ca3_vap_c, ca3_vap_a),
        DamageRow("Q潮水啊我已归来·首段", q_c, q_a),
    ]


def _calc_hutao(ctx: CalcContext) -> list[DamageRow]:
    a_lv, e_lv, q_lv = ctx.talents
    # E converts HP to ATK: Lv.10 = 6.26% HP (capped at 400% base_atk)
    e_atk_bonus = min(ctx.base_atk * 4.0, ctx.hp * _talent_mult(0.0626, e_lv))
    atk_e = ctx.atk + e_atk_bonus
    # Passive A4: <=50% HP -> +33% Pyro DMG
    low_hp_dmg = 0.33

    ca_mult = _talent_mult(2.4257, a_lv)
    ca_c, ca_a = ctx.compute_direct(
        base_damage=atk_e * ca_mult, dmg_type="charged", extra_dmg_bonus=low_hp_dmg
    )
    ca_vap_c, ca_vap_a = ctx.compute_direct(
        base_damage=atk_e * ca_mult, dmg_type="charged", extra_dmg_bonus=low_hp_dmg, amp_coeff=1.5
    )
    ca_melt_c, ca_melt_a = ctx.compute_direct(
        base_damage=atk_e * ca_mult, dmg_type="charged", extra_dmg_bonus=low_hp_dmg, amp_coeff=2.0
    )
    q_low_mult = _talent_mult(6.1744, q_lv)
    q_c, q_a = ctx.compute_direct(
        base_damage=atk_e * q_low_mult, dmg_type="burst", extra_dmg_bonus=low_hp_dmg
    )
    q_vap_c, q_vap_a = ctx.compute_direct(
        base_damage=atk_e * q_low_mult, dmg_type="burst", extra_dmg_bonus=low_hp_dmg, amp_coeff=1.5
    )
    return [
        DamageRow("半血开E·重击直伤", ca_c, ca_a),
        DamageRow("半血开E·重击蒸发", ca_vap_c, ca_vap_a),
        DamageRow("半血开E·重击融化", ca_melt_c, ca_melt_a),
        DamageRow("半血开E·Q爆发直伤", q_c, q_a),
        DamageRow("半血开E·Q爆发蒸发", q_vap_c, q_vap_a),
    ]


def _calc_mavuika(ctx: CalcContext) -> list[DamageRow]:
    _, e_lv, q_lv = ctx.talents
    # Passive: +30% ATK after Nightsoul Burst; Q 200 Fighting Spirit bonus +40% DMG
    atk_buffed = ctx.atk + ctx.base_atk * 0.30
    q_dmg_bonus = 0.40
    def_shred = 0.20 if ctx.cons >= 2 else 0.0

    # Q initial slash at 200 Fighting Spirit: Lv.10 = 800.64% + 200 * 2.88% = 1376.64%
    q_mult = _talent_mult(8.0064 + 200 * 0.0288, q_lv)
    q_c, q_a = ctx.compute_direct(
        base_damage=atk_buffed * q_mult, dmg_type="burst", extra_dmg_bonus=q_dmg_bonus, def_shred=def_shred
    )
    q_melt_c, q_melt_a = ctx.compute_direct(
        base_damage=atk_buffed * q_mult, dmg_type="burst", extra_dmg_bonus=q_dmg_bonus, def_shred=def_shred, amp_coeff=2.0
    )
    q_vap_c, q_vap_a = ctx.compute_direct(
        base_damage=atk_buffed * q_mult, dmg_type="burst", extra_dmg_bonus=q_dmg_bonus, def_shred=def_shred, amp_coeff=1.5
    )
    # Motorcycle Charged Attack cyclic hit: Lv.10 = 195.5% + 200*1.02% ≈ 399.5%
    ca_mult = _talent_mult(1.955 + 200 * 0.0102, e_lv)
    ca_c, ca_a = ctx.compute_direct(
        base_damage=atk_buffed * ca_mult, dmg_type="charged", extra_dmg_bonus=q_dmg_bonus, def_shred=def_shred
    )
    ca_melt_c, ca_melt_a = ctx.compute_direct(
        base_damage=atk_buffed * ca_mult, dmg_type="charged", extra_dmg_bonus=q_dmg_bonus, def_shred=def_shred, amp_coeff=2.0
    )
    return [
        DamageRow("满战意·Q坠日斩直伤", q_c, q_a),
        DamageRow("满战意·Q坠日斩融化", q_melt_c, q_melt_a),
        DamageRow("满战意·Q坠日斩蒸发", q_vap_c, q_vap_a),
        DamageRow("驰轮车·重击转圈单段", ca_c, ca_a),
        DamageRow("驰轮车·重击转圈融化", ca_melt_c, ca_melt_a),
    ]


def _calc_yelan(ctx: CalcContext) -> list[DamageRow]:
    _, e_lv, q_lv = ctx.talents
    # A4 average 25% DMG bonus
    e_c, e_a = ctx.compute_direct(base_damage=ctx.hp * _talent_mult(0.407, e_lv), dmg_type="skill")
    e_vap_c, e_vap_a = ctx.compute_direct(
        base_damage=ctx.hp * _talent_mult(0.407, e_lv), dmg_type="skill", amp_coeff=2.0
    )
    q_hit_mult = _talent_mult(0.0877, q_lv)
    q1_c, q1_a = ctx.compute_direct(base_damage=ctx.hp * q_hit_mult, dmg_type="burst", extra_dmg_bonus=0.25)
    return [
        DamageRow("E萦络纵命索直伤", e_c, e_a),
        DamageRow("E萦络纵命索蒸发", e_vap_c, e_vap_a),
        DamageRow("Q玄掷玲珑·单枚水箭", q1_c, q1_a),
        DamageRow("Q玄掷玲珑·一轮(3枚)水箭", q1_c * 3, q1_a * 3),
    ]


def _calc_nahida(ctx: CalcContext) -> list[DamageRow]:
    _, e_lv, _ = ctx.talents
    # Passive A4: above 200 EM -> 0.1% E DMG (max 80%) & 0.03% E CR (max 24%)
    eff_em = max(0.0, ctx.em - 200.0)
    a4_dmg = min(0.80, eff_em * 0.001)
    a4_cr = min(0.24, eff_em * 0.0003)
    def_shred = 0.30 if ctx.cons >= 2 else 0.0

    # Tri-Karma Purification (灭净三业): Lv.10 = 185.76% ATK + 371.52% EM
    base_e = ctx.atk * _talent_mult(1.8576, e_lv) + ctx.em * _talent_mult(3.7152, e_lv)
    e_c, e_a = ctx.compute_direct(
        base_damage=base_e, dmg_type="skill", extra_dmg_bonus=a4_dmg, extra_crit_rate=a4_cr, def_shred=def_shred
    )
    e_sp_c, e_sp_a = ctx.compute_direct(
        base_damage=base_e,
        dmg_type="skill",
        extra_dmg_bonus=a4_dmg,
        extra_crit_rate=a4_cr,
        def_shred=def_shred,
        quicken_coeff=1.25,
    )
    bloom = ctx.compute_transformative(2.0, res_shred=0.30 if ctx.has_4pc("深林") else 0.0)
    return [
        DamageRow("E灭净三业·直伤", e_c, e_a),
        DamageRow("E灭净三业·蔓激化", e_sp_c, e_sp_a),
        DamageRow("绽放草原核伤害（参考）", bloom, bloom, is_non_crit=True),
    ]


def _calc_arlecchino(ctx: CalcContext) -> list[DamageRow]:
    a_lv, _, q_lv = ctx.talents
    # Masque of the Red Death (130% BoL): Lv.10 A1 = 93.9% + 1.3 * 238.0% = 403.3%
    a1_mult = _talent_mult(0.939 + 1.30 * 2.380, a_lv)
    a1_c, a1_a = ctx.compute_direct(base_damage=ctx.atk * a1_mult, dmg_type="normal", extra_dmg_bonus=0.40)
    a1_vap_c, a1_vap_a = ctx.compute_direct(
        base_damage=ctx.atk * a1_mult, dmg_type="normal", extra_dmg_bonus=0.40, amp_coeff=1.5
    )
    a1_melt_c, a1_melt_a = ctx.compute_direct(
        base_damage=ctx.atk * a1_mult, dmg_type="normal", extra_dmg_bonus=0.40, amp_coeff=2.0
    )
    q_c, q_a = ctx.compute_direct(
        base_damage=ctx.atk * _talent_mult(6.667, q_lv), dmg_type="burst", extra_dmg_bonus=0.40
    )
    return [
        DamageRow("红死之宴(130%契)·普攻首段", a1_c, a1_a),
        DamageRow("红死之宴·普攻首段蒸发", a1_vap_c, a1_vap_a),
        DamageRow("红死之宴·普攻首段融化", a1_melt_c, a1_melt_a),
        DamageRow("Q厄月将升爆发伤害", q_c, q_a),
    ]


def _calc_zhongli(ctx: CalcContext) -> list[DamageRow]:
    _, e_lv, q_lv = ctx.talents
    # Shield absorption: Lv.10 = 23.04% HP + 2712, * 1.5 Geo absorption
    shield = int(round((ctx.hp * _talent_mult(0.2304, e_lv) + 2712 * _talent_mult(1.0, e_lv)) * 1.5))
    # Q Tianxing: Lv.10 = 899.7% ATK + 33% HP, with -20% universal res shred from shield
    q_c, q_a = ctx.compute_direct(
        base_damage=ctx.atk * _talent_mult(8.997, q_lv) + ctx.hp * 0.33,
        dmg_type="burst",
        res_shred=0.20,
    )
    e_c, e_a = ctx.compute_direct(
        base_damage=ctx.atk * _talent_mult(0.576, e_lv) + ctx.hp * 0.019,
        dmg_type="skill",
        res_shred=0.20,
    )
    return [
        DamageRow("玉璋护盾全属性吸收量", shield, shield, is_non_crit=True),
        DamageRow("Q天星砸落伤害（带盾减抗）", q_c, q_a),
        DamageRow("E岩脊共鸣单跳伤害", e_c, e_a),
    ]


def _stat_base(ctx: CalcContext, spec: SkillSpec) -> float:
    t_lv = ctx.talents[min(2, max(0, spec.talent_idx))]
    m1 = _talent_mult(spec.mult, t_lv) if spec.mult > 0 else 0.0
    m2 = _talent_mult(spec.mult2, t_lv) if spec.mult2 > 0 else 0.0
    s = spec.stat
    if s == "hp":
        return ctx.hp * m1
    if s == "def":
        return ctx.def_val * m1
    if s == "em":
        return ctx.em * m1
    if s == "base_atk":
        return ctx.base_atk * m1
    if s == "atk_em":
        return ctx.atk * m1 + ctx.em * m2
    if s == "hp_em":
        return ctx.hp * m1 + ctx.em * m2
    if s == "def_em":
        return ctx.def_val * m1 + ctx.em * m2
    if s == "atk_def":
        return ctx.atk * m1 + ctx.def_val * m2
    if s == "atk_hp":
        return ctx.atk * m1 + ctx.hp * m2
    return ctx.atk * m1


def _eval_char_spec(ctx: CalcContext, char_spec: CharDamageSpec) -> list[DamageRow]:
    rows: list[DamageRow] = []
    for sk in char_spec.skills:
        t_lv = ctx.talents[min(2, max(0, sk.talent_idx))]
        if sk.kind == "direct":
            c, a = ctx.compute_direct(
                base_damage=_stat_base(ctx, sk),
                dmg_type=sk.dmg_type,
                extra_dmg_bonus=sk.extra_dmg,
                extra_crit_rate=sk.extra_cr,
                extra_crit_dmg=sk.extra_cd,
                def_shred=sk.def_shred,
                def_ignore=sk.def_ignore,
                res_shred=sk.res_shred,
                amp_coeff=sk.amp_coeff,
                quicken_coeff=sk.quicken_coeff,
                reaction_bonus=sk.reaction_bonus,
                extra_em=sk.extra_em,
            )
            rows.append(DamageRow(sk.title, c, a))
        elif sk.kind == "lunar":
            c, a = ctx.compute_lunar(
                base_damage=_stat_base(ctx, sk) if sk.lunar_direct else 0.0,
                reaction_coeff=sk.reaction_coeff or 1.8,
                lunar_bonus=sk.reaction_bonus,
                extra_em=sk.extra_em,
                extra_crit_rate=sk.extra_cr,
                extra_crit_dmg=sk.extra_cd,
                res_shred=sk.res_shred,
                elevation=sk.elevation,
                is_direct=sk.lunar_direct,
            )
            rows.append(DamageRow(sk.title, c, a))
        elif sk.kind == "stellar":
            c, a = ctx.compute_stellar(
                base_damage=_stat_base(ctx, sk) if sk.mult > 0 else 0.0,
                stacks=sk.stellar_stacks,
                stellar_bonus=sk.reaction_bonus,
                extra_em=sk.extra_em,
                extra_crit_rate=sk.extra_cr,
                extra_crit_dmg=sk.extra_cd,
                res_shred=sk.res_shred,
                elevation=sk.elevation,
            )
            rows.append(DamageRow(sk.title, c, a))
        elif sk.kind == "transformative":
            val = ctx.compute_transformative(
                sk.reaction_coeff or 1.2,
                res_shred=sk.res_shred,
                reaction_bonus=sk.reaction_bonus,
                extra_em=sk.extra_em,
            )
            rows.append(DamageRow(sk.title, val, val, is_non_crit=True))
        elif sk.kind == "heal":
            base = _stat_base(ctx, sk) + sk.flat * _talent_mult(1.0, t_lv)
            val = ctx.compute_heal(base)
            rows.append(DamageRow(sk.title, val, val, is_non_crit=True))
        elif sk.kind == "shield":
            base = _stat_base(ctx, sk) + sk.flat * _talent_mult(1.0, t_lv)
            val = ctx.compute_shield(base, absorb_mult=sk.absorb_mult)
            rows.append(DamageRow(sk.title, val, val, is_non_crit=True))
        elif sk.kind == "buff":
            val = int(round(_stat_base(ctx, sk) + sk.flat * _talent_mult(1.0, t_lv)))
            rows.append(DamageRow(sk.title, val, val, is_non_crit=True))
    return rows


def _calc_generic(ctx: CalcContext) -> list[DamageRow]:
    a_lv, e_lv, q_lv = ctx.talents
    # Determine primary scaling stat heuristically
    if ctx.hp >= 28000 and ctx.atk < 1600:
        stat_val, scale_a, scale_e, scale_q = ctx.hp, 0.12, 0.28, 0.45
    elif ctx.def_val >= 1800 and ctx.atk < 1600:
        stat_val, scale_a, scale_e, scale_q = ctx.def_val, 1.4, 3.2, 5.0
    else:
        stat_val, scale_a, scale_e, scale_q = ctx.atk, 1.65, 3.80, 7.20

    rows: list[DamageRow] = []
    a_c, a_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_a, a_lv), dmg_type="normal")
    e_c, e_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_e, e_lv), dmg_type="skill")
    q_c, q_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_q, q_lv), dmg_type="burst")
    rows.append(DamageRow("普攻/重击单段参考伤害", a_c, a_a))
    rows.append(DamageRow("E元素战技参考伤害", e_c, e_a))
    rows.append(DamageRow("Q元素爆发参考伤害", q_c, q_a))

    if ctx.element == "Pyro":
        qv_c, qv_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_q, q_lv), dmg_type="burst", amp_coeff=1.5)
        rows.append(DamageRow("Q元素爆发蒸发伤害", qv_c, qv_a))
    elif ctx.element == "Hydro":
        qv_c, qv_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_q, q_lv), dmg_type="burst", amp_coeff=2.0)
        rows.append(DamageRow("Q元素爆发蒸发伤害", qv_c, qv_a))
    elif ctx.element == "Cryo":
        qm_c, qm_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_q, q_lv), dmg_type="burst", amp_coeff=1.5)
        rows.append(DamageRow("Q元素爆发融化伤害", qm_c, qm_a))
    elif ctx.element == "Electro":
        qa_c, qa_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_q, q_lv), dmg_type="burst", quicken_coeff=1.15)
        rows.append(DamageRow("Q元素爆发超激化伤害", qa_c, qa_a))
    elif ctx.element == "Dendro":
        qs_c, qs_a = ctx.compute_direct(base_damage=stat_val * _talent_mult(scale_q, q_lv), dmg_type="burst", quicken_coeff=1.25)
        rows.append(DamageRow("Q元素爆发蔓激化伤害", qs_c, qs_a))
    elif ctx.element == "Anemo":
        swirl = ctx.compute_transformative(0.6, res_shred=0.40 if ctx.has_4pc("翠绿") else 0.0, reaction_bonus=0.60 if ctx.has_4pc("翠绿") else 0.0)
        rows.append(DamageRow("扩散反应单次伤害", swirl, swirl, is_non_crit=True))

    if ctx.has_4pc("穹境示现之夜") or ctx.has_4pc("纺月的夜歌"):
        lc, la = ctx.compute_lunar(base_damage=stat_val * _talent_mult(scale_e, e_lv), reaction_coeff=1.8, is_direct=True)
        rows.append(DamageRow("月曜反应参考直伤", lc, la))
    return rows


_CHARACTER_CALCULATORS = {
    "雷电将军": _calc_raiden,
    "芙宁娜": _calc_furina,
    "那维莱特": _calc_neuvillette,
    "胡桃": _calc_hutao,
    "玛薇卡": _calc_mavuika,
    "夜兰": _calc_yelan,
    "纳西妲": _calc_nahida,
    "阿蕾奇诺": _calc_arlecchino,
    "钟离": _calc_zhongli,
}


_NAME_ALIAS_MAP: dict[str, str] = {
    "哥伦比娅": "少女",
    "木偶": "桑多涅",
    "冰神": "安娜丝塔夏",
    "空": "旅行者(空)",
    "荧": "旅行者(荧)",
    "旅行者": "旅行者(空)",
    "雷神": "雷电将军",
    "影": "雷电将军",
    "芙芙": "芙宁娜",
    "龙王": "那维莱特",
    "水龙王": "那维莱特",
    "草神": "纳西妲",
    "火神": "玛薇卡",
    "岩王帝君": "钟离",
    "仆人": "阿蕾奇诺",
    "公子": "达达利亚",
    "散兵": "流浪者",
    "阿帽": "流浪者",
    "神子": "八重神子",
    "万叶": "枫原万叶",
    "心海": "珊瑚宫心海",
    "一斗": "荒泷一斗",
    "绫华": "神里绫华",
    "绫人": "神里绫人",
    "瑞希": "梦见月瑞希",
}


def _canonical_char_name(name: str) -> str:
    n = name.strip()
    return _NAME_ALIAS_MAP.get(n, n)


def calculate_character_damage(
    char: dict[str, Any],
    *,
    enemy_lv: int = 103,
) -> dict[str, Any]:
    """Compute damage calculation rows for a Genshin character panel."""
    name = _canonical_char_name(str(char.get("name") or ""))
    talents_raw = char.get("talents") or []
    t_levels = [int(t.get("level") or 9) for t in talents_raw[:3]]
    while len(t_levels) < 3:
        t_levels.append(9)

    set_counts: dict[str, int] = {}
    for art in char.get("artifacts") or []:
        sname = str(art.get("set_name") or "")
        if sname:
            set_counts[sname] = set_counts.get(sname, 0) + 1
    for sb in char.get("set_bonuses_detail") or []:
        sname = str(sb.get("name") or "")
        cnt = int(sb.get("count") or 0)
        if sname and cnt > set_counts.get(sname, 0):
            set_counts[sname] = cnt

    weapon = char.get("weapon") or {}
    ctx = CalcContext(
        char_lv=int(char.get("level") or 90),
        cons=int(char.get("constellation") or 0),
        element=str(char.get("element") or "Default"),
        hp=float(char.get("hp") or 0.0),
        atk=float(char.get("atk") or 0.0),
        base_atk=float(char.get("base_atk") or (float(char.get("atk") or 0.0) * 0.45)),
        def_val=float(char.get("def") or 0.0),
        em=float(char.get("em") or 0.0),
        er=float(char.get("er") or 100.0),
        crit_rate=float(char.get("crit_rate") or 5.0) / 100.0,
        crit_dmg=float(char.get("crit_dmg") or 50.0) / 100.0,
        dmg_bonus=float(char.get("dmg_bonus") or 0.0) / 100.0,
        talents=(t_levels[0], t_levels[1], t_levels[2]),
        set_counts=set_counts,
        weapon_name=str(weapon.get("name") or ""),
        weapon_refine=int(weapon.get("refinement") or 1),
        heal_bonus=float(char.get("heal_bonus") or 0.0) / 100.0,
        enemy_lv=enemy_lv,
    )

    calc_fn = _CHARACTER_CALCULATORS.get(name)
    char_spec = CHARACTER_DAMAGE_SPECS.get(name) if calc_fn is None else None
    is_dedicated = (calc_fn is not None) or (char_spec is not None)
    if calc_fn is not None:
        rows = calc_fn(ctx)
        rule_label = f"{name}专属精准模型"
    elif char_spec is not None:
        rows = _eval_char_spec(ctx, char_spec)
        rule_label = f"{name}专属模型 · {char_spec.role}"
    else:
        rows = _calc_generic(ctx)
        rule_label = "通用乘区估算模型"

    return {
        "enemy_lv": enemy_lv,
        "rule_label": rule_label,
        "is_dedicated": is_dedicated,
        "rows": [
            {
                "title": r.title,
                "crit_dmg": f"{r.crit_dmg:,}",
                "avg_dmg": f"{r.avg_dmg:,}",
                "is_non_crit": r.is_non_crit,
            }
            for r in rows
        ],
    }
