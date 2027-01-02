"""Declarative damage/utility specs covering all Genshin Impact characters (1.0 - 7.x).

Every character in ``metadata._RAW_GENSHIN_META`` is covered either by a bespoke
calculator in ``damage.py`` (9 flagship characters) or by an explicit entry in
``CHARACTER_DAMAGE_SPECS`` here — including 6.x Lunar (月曜) and 7.x Stellar (星曜)
reaction characters, healers, shielders, and sub-DPS units.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SkillSpec:
    """Single damage / healing / shield / reaction row specification."""

    title: str
    kind: str = "direct"  # direct | lunar | stellar | transformative | heal | shield
    talent_idx: int = 1  # 0=A, 1=E, 2=Q
    stat: str = "atk"  # atk | hp | def | em | atk_em | hp_em | def_em | atk_def | atk_hp
    mult: float = 0.0  # Lv.10 primary scaling multiplier (decimal, e.g. 4.50 = 450%)
    mult2: float = 0.0  # Lv.10 secondary scaling multiplier (for hybrid scalers)
    flat: float = 0.0  # Lv.10 flat base value (for heals / shields)
    dmg_type: str = "skill"  # normal | charged | plunge | skill | burst | generic
    amp_coeff: float = 0.0  # 1.5 or 2.0
    quicken_coeff: float = 0.0  # 1.15 (Aggravate) or 1.25 (Spread)
    reaction_coeff: float = 0.0  # Transformative / Lunar coeff
    lunar_direct: bool = True
    stellar_stacks: int = 12
    extra_dmg: float = 0.0
    extra_cr: float = 0.0
    extra_cd: float = 0.0
    extra_em: float = 0.0
    res_shred: float = 0.0
    def_shred: float = 0.0
    def_ignore: float = 0.0
    reaction_bonus: float = 0.0
    elevation: float = 0.0
    absorb_mult: float = 1.0  # Shield absorption multiplier (1.5 for Geo, 2.5 for elemental)


@dataclass(frozen=True, slots=True)
class CharDamageSpec:
    """Declarative character damage model."""

    role: str
    skills: tuple[SkillSpec, ...]


def _d(
    title: str,
    talent_idx: int,
    mult: float,
    *,
    stat: str = "atk",
    mult2: float = 0.0,
    dmg_type: str = "skill",
    amp: float = 0.0,
    quicken: float = 0.0,
    extra_dmg: float = 0.0,
    extra_cr: float = 0.0,
    extra_cd: float = 0.0,
    res_shred: float = 0.0,
    def_shred: float = 0.0,
    def_ignore: float = 0.0,
    reaction_bonus: float = 0.0,
) -> SkillSpec:
    return SkillSpec(
        title=title,
        kind="direct",
        talent_idx=talent_idx,
        stat=stat,
        mult=mult,
        mult2=mult2,
        dmg_type=dmg_type,
        amp_coeff=amp,
        quicken_coeff=quicken,
        extra_dmg=extra_dmg,
        extra_cr=extra_cr,
        extra_cd=extra_cd,
        res_shred=res_shred,
        def_shred=def_shred,
        def_ignore=def_ignore,
        reaction_bonus=reaction_bonus,
    )


def _lunar(
    title: str,
    talent_idx: int,
    mult: float,
    *,
    stat: str = "atk",
    mult2: float = 0.0,
    coeff: float = 1.8,
    direct: bool = True,
    lunar_bonus: float = 0.0,
    extra_cr: float = 0.0,
    extra_cd: float = 0.0,
    extra_em: float = 0.0,
    res_shred: float = 0.0,
    elevation: float = 0.0,
) -> SkillSpec:
    return SkillSpec(
        title=title,
        kind="lunar",
        talent_idx=talent_idx,
        stat=stat,
        mult=mult,
        mult2=mult2,
        reaction_coeff=coeff,
        lunar_direct=direct,
        reaction_bonus=lunar_bonus,
        extra_cr=extra_cr,
        extra_cd=extra_cd,
        extra_em=extra_em,
        res_shred=res_shred,
        elevation=elevation,
    )


def _stellar(
    title: str,
    talent_idx: int,
    mult: float,
    *,
    stat: str = "atk",
    mult2: float = 0.0,
    stacks: int = 12,
    stellar_bonus: float = 0.0,
    extra_cr: float = 0.0,
    extra_cd: float = 0.0,
    extra_em: float = 0.0,
    res_shred: float = 0.0,
    elevation: float = 0.0,
) -> SkillSpec:
    return SkillSpec(
        title=title,
        kind="stellar",
        talent_idx=talent_idx,
        stat=stat,
        mult=mult,
        mult2=mult2,
        stellar_stacks=stacks,
        reaction_bonus=stellar_bonus,
        extra_cr=extra_cr,
        extra_cd=extra_cd,
        extra_em=extra_em,
        res_shred=res_shred,
        elevation=elevation,
    )


def _tr(title: str, coeff: float, *, res_shred: float = 0.0, reaction_bonus: float = 0.0) -> SkillSpec:
    return SkillSpec(
        title=title,
        kind="transformative",
        reaction_coeff=coeff,
        res_shred=res_shred,
        reaction_bonus=reaction_bonus,
    )


def _heal(title: str, talent_idx: int, stat: str, mult: float, flat: float) -> SkillSpec:
    return SkillSpec(title=title, kind="heal", talent_idx=talent_idx, stat=stat, mult=mult, flat=flat)


def _shield(
    title: str,
    talent_idx: int,
    stat: str,
    mult: float,
    flat: float,
    *,
    absorb_mult: float = 1.0,
) -> SkillSpec:
    return SkillSpec(
        title=title,
        kind="shield",
        talent_idx=talent_idx,
        stat=stat,
        mult=mult,
        flat=flat,
        absorb_mult=absorb_mult,
    )


def _buff(title: str, talent_idx: int, stat: str, mult: float, flat: float = 0.0) -> SkillSpec:
    return SkillSpec(title=title, kind="buff", talent_idx=talent_idx, stat=stat, mult=mult, flat=flat)


# Full declarative roster covering all characters not handled by bespoke functions in damage.py
CHARACTER_DAMAGE_SPECS: dict[str, CharDamageSpec] = {
    # ==================== 1.0 - 1.6 蒙德 & 璃月 ====================
    "神里绫华": CharDamageSpec(
        "冰系爆发主C",
        (
            _d("Q霜灭单跳切割伤害", 2, 2.021, dmg_type="burst", extra_dmg=0.18),
            _d("Q霜灭尾段绽放伤害", 2, 3.032, dmg_type="burst", extra_dmg=0.18),
            _d("重击三段总伤（带A1）", 0, 3.271, dmg_type="charged", extra_dmg=0.48),
            _d("E冰华释放伤害", 1, 4.306, dmg_type="skill", extra_dmg=0.18),
        ),
    ),
    "琴": CharDamageSpec(
        "风系治疗副C",
        (
            _d("E风压剑点按伤害", 1, 5.256, dmg_type="skill"),
            _d("Q蒲公英之风爆发伤害", 2, 7.646, dmg_type="burst"),
            _heal("Q蒲公英之风瞬间治疗", 2, "atk", 4.521, 3389),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "旅行者(空)": CharDamageSpec(
        "多元素主角",
        (
            _d("E元素战技参考伤害", 1, 4.10, dmg_type="skill"),
            _d("Q元素爆发核心伤害", 2, 6.20, dmg_type="burst"),
            _tr("剧变反应参考伤害", 1.2),
        ),
    ),
    "旅行者(荧)": CharDamageSpec(
        "多元素主角",
        (
            _d("E元素战技参考伤害", 1, 4.10, dmg_type="skill"),
            _d("Q元素爆发核心伤害", 2, 6.20, dmg_type="burst"),
            _tr("剧变反应参考伤害", 1.2),
        ),
    ),
    "丽莎": CharDamageSpec(
        "雷系激化副C",
        (
            _d("E三层引雷长按超激化", 1, 8.77, dmg_type="skill", quicken=1.15, def_shred=0.15),
            _d("Q蔷薇的雷光单跳超激化", 2, 0.658, dmg_type="burst", quicken=1.15, def_shred=0.15),
            _d("E三层引雷长按直伤", 1, 8.77, dmg_type="skill", def_shred=0.15),
        ),
    ),
    "芭芭拉": CharDamageSpec(
        "水系治疗辅助",
        (
            _heal("Q闪耀奇迹瞬间治疗", 2, "hp", 0.3168, 3817),
            _heal("E演唱开始持续单跳治疗", 1, "hp", 0.072, 847),
            _d("重击蒸发伤害（娱乐）", 0, 2.992, dmg_type="charged", amp=2.0),
        ),
    ),
    "凯亚": CharDamageSpec(
        "冰系速切副C",
        (
            _d("Q凛冽轮舞单段伤害", 2, 1.397, dmg_type="burst"),
            _d("Q凛冽轮舞融化伤害", 2, 1.397, dmg_type="burst", amp=1.5),
            _d("E霜袭点按伤害", 1, 3.442, dmg_type="skill"),
        ),
    ),
    "迪卢克": CharDamageSpec(
        "火系蒸发/下落主C",
        (
            _d("高空下落攻击蒸发伤害", 0, 4.419, dmg_type="plunge", amp=1.5, extra_dmg=0.20),
            _d("E逆焰之刃三段蒸发", 1, 2.318, dmg_type="skill", amp=1.5, extra_dmg=0.20),
            _d("Q黎明斩击蒸发伤害", 2, 3.672, dmg_type="burst", amp=1.5, extra_dmg=0.20),
            _d("Q黎明斩击直伤", 2, 3.672, dmg_type="burst", extra_dmg=0.20),
        ),
    ),
    "雷泽": CharDamageSpec(
        "物理/激绽主C",
        (
            _d("普攻四段直伤", 0, 2.662, dmg_type="normal"),
            _d("E利爪与苍雷长按伤害", 1, 5.314, dmg_type="skill"),
            _tr("超绽放单颗草原核伤害", 3.0),
        ),
    ),
    "安柏": CharDamageSpec(
        "火系蓄力/速切",
        (
            _d("满蓄力瞄准融化伤害", 0, 2.232, dmg_type="charged", amp=2.0),
            _d("E爆弹玩偶引爆融化", 1, 2.218, dmg_type="skill", amp=2.0),
            _d("Q箭雨单跳伤害", 2, 0.505, dmg_type="burst"),
        ),
    ),
    "温迪": CharDamageSpec(
        "风系聚怪副C",
        (
            _d("Q风神之诗单跳风伤", 2, 0.677, dmg_type="burst"),
            _d("E高天之歌点按伤害", 1, 4.968, dmg_type="skill"),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "香菱": CharDamageSpec(
        "火系后台蒸发副C",
        (
            _d("Q旋火轮单圈蒸发伤害", 2, 2.016, dmg_type="burst", amp=1.5),
            _d("Q旋火轮单圈融化伤害", 2, 2.016, dmg_type="burst", amp=2.0),
            _d("Q旋火轮单圈直伤", 2, 2.016, dmg_type="burst"),
            _d("E锅巴单次喷火蒸发", 1, 2.003, dmg_type="skill", amp=1.5),
        ),
    ),
    "北斗": CharDamageSpec(
        "雷系后台副C",
        (
            _d("Q斫雷闪雷单跳伤害", 2, 1.728, dmg_type="burst"),
            _d("Q斫雷闪雷超激化", 2, 1.728, dmg_type="burst", quicken=1.15),
            _d("E捉浪满层弹反伤害", 1, 7.661, dmg_type="skill"),
        ),
    ),
    "行秋": CharDamageSpec(
        "水系后台高频副C",
        (
            _d("Q古华剑·裁雨留虹单剑伤害", 2, 0.977, dmg_type="burst", extra_dmg=0.20),
            _d("E画雨笼山两段总伤", 1, 6.466, dmg_type="skill", extra_dmg=0.20),
            _d("E画雨笼山首段蒸发", 1, 3.024, dmg_type="skill", amp=2.0, extra_dmg=0.20),
        ),
    ),
    "魈": CharDamageSpec(
        "风系下落攻击主C",
        (
            _d("Q期间高空下落攻击伤害", 0, 4.040, dmg_type="plunge", extra_dmg=1.10),
            _d("E风轮两立单次伤害", 1, 4.550, dmg_type="skill", extra_dmg=0.15),
            _d("Q期间重击参考伤害", 0, 2.392, dmg_type="charged", extra_dmg=0.95),
        ),
    ),
    "凝光": CharDamageSpec(
        "岩系速切主C",
        (
            _d("Q天权崩玉单枚宝石", 2, 1.565, dmg_type="burst", extra_dmg=0.12),
            _d("E璇玑屏释放伤害", 1, 4.147, dmg_type="skill", extra_dmg=0.12),
            _d("重击+3星璇总伤", 0, 5.839, dmg_type="charged", extra_dmg=0.12),
        ),
    ),
    "可莉": CharDamageSpec(
        "火系爆发主C",
        (
            _d("火花重击蒸发伤害", 0, 2.832, dmg_type="charged", amp=1.5, extra_dmg=0.50),
            _d("E蹦蹦炸弹弹跳直伤", 1, 1.714, dmg_type="skill"),
            _d("Q轰轰火花单道射线", 2, 0.768, dmg_type="burst"),
        ),
    ),
    "菲谢尔": CharDamageSpec(
        "雷系后台激化副C",
        (
            _d("E奥兹单次吐痰超激化", 1, 1.598, dmg_type="skill", quicken=1.15),
            _d("E奥兹单次吐痰直伤", 1, 1.598, dmg_type="skill"),
            _d("固有天赋断罪雷影超激化", 1, 0.800, dmg_type="skill", quicken=1.15),
        ),
    ),
    "班尼特": CharDamageSpec(
        "火系增攻治疗辅助",
        (
            _buff("Q美妙旅程攻击力加成（含1命）", 2, "base_atk", 1.208),
            _heal("Q美妙旅程单跳治疗", 2, "hp", 0.108, 1270),
            _d("Q美妙旅程砸落蒸发", 2, 4.190, dmg_type="burst", amp=1.5),
            _d("E热情过载点按蒸发", 1, 2.477, dmg_type="skill", amp=1.5),
        ),
    ),
    "达达利亚": CharDamageSpec(
        "水系核爆/高频主C",
        (
            _d("近战Q极恶技·尽灭水光蒸发", 2, 8.352, dmg_type="burst", amp=2.0),
            _d("远程Q极恶技·尽灭闪蒸发", 2, 6.811, dmg_type="burst", amp=2.0),
            _d("E近战重击两段总伤", 1, 2.495, dmg_type="charged"),
            _d("断流·斩触发伤害", 1, 1.084, dmg_type="skill"),
        ),
    ),
    "诺艾尔": CharDamageSpec(
        "岩系防御站场主C",
        (
            _d("Q大扫除期间普攻四段", 0, 2.283, stat="atk_def", mult2=1.94, dmg_type="normal"),
            _d("Q大扫除期间重击单圈", 0, 1.004, stat="atk_def", mult2=0.85, dmg_type="charged"),
            _shield("E护心铠岩护盾吸收量", 1, "def", 2.88, 1694, absorb_mult=1.5),
            _heal("开盾普攻单次全队治疗", 1, "def", 0.383, 224),
        ),
    ),
    "七七": CharDamageSpec(
        "冰系治疗辅助",
        (
            _heal("E寒病鬼差持续单跳治疗", 1, "atk", 1.253, 963),
            _heal("度厄真符命中单次治疗", 2, "atk", 1.620, 1245),
            _d("Q仙法·救苦度厄爆发伤害", 2, 5.126, dmg_type="burst"),
        ),
    ),
    "重云": CharDamageSpec(
        "冰系速切融化副C",
        (
            _d("Q云开星落单柄灵刃融化", 2, 2.563, dmg_type="burst", amp=1.5),
            _d("E重华叠霜释放融化", 1, 3.097, dmg_type="skill", amp=1.5),
            _d("Q云开星落三柄直伤总计", 2, 7.690, dmg_type="burst"),
        ),
    ),
    "甘雨": CharDamageSpec(
        "冰系蓄力/融化主C",
        (
            _d("二段蓄力霜华矢+绽放融化", 0, 6.221, dmg_type="charged", amp=1.5, extra_cr=0.20),
            _d("二段蓄力霜华矢+绽放直伤", 0, 6.221, dmg_type="charged", extra_cr=0.20),
            _d("Q降众天华单枚冰棱", 2, 1.265, dmg_type="burst", extra_dmg=0.20),
        ),
    ),
    "阿贝多": CharDamageSpec(
        "岩系后台防御副C",
        (
            _d("E刹那之花单跳伤害", 1, 2.405, stat="def", dmg_type="skill"),
            _d("Q诞生式·大地之潮爆发", 2, 6.610, dmg_type="burst"),
        ),
    ),
    "迪奥娜": CharDamageSpec(
        "冰系护盾治疗辅助",
        (
            _shield("E猫爪冻冻长按护盾量", 1, "hp", 0.2268, 2672, absorb_mult=1.0),
            _heal("Q最烈特调领域单跳治疗", 2, "hp", 0.096, 1134),
            _d("E猫爪冻冻五枚冰爪总伤", 1, 3.773, dmg_type="skill"),
        ),
    ),
    "莫娜": CharDamageSpec(
        "水系核爆/增伤辅助",
        (
            _d("Q星命定轨泡影破裂蒸发", 2, 7.963, dmg_type="burst", amp=2.0, extra_dmg=0.60),
            _d("Q星命定轨泡影直伤", 2, 7.963, dmg_type="burst", extra_dmg=0.60),
            _d("重击蒸发伤害", 0, 2.695, dmg_type="charged", amp=2.0),
        ),
    ),
    "刻晴": CharDamageSpec(
        "雷系激化速切主C",
        (
            _d("重击两段总伤（超激化）", 0, 3.047, dmg_type="charged", quicken=1.15, extra_cr=0.15),
            _d("Q天街巡游尾段斩击超激化", 2, 3.398, dmg_type="burst", quicken=1.15, extra_cr=0.15),
            _d("E星斗归位二段斩击超激化", 1, 3.024, dmg_type="skill", quicken=1.15, extra_cr=0.15),
            _d("Q天街巡游完整直伤总计", 2, 8.438, dmg_type="burst", extra_cr=0.15),
        ),
    ),
    "砂糖": CharDamageSpec(
        "风系精通拐/扩散主C",
        (
            _tr("风元素扩散单次伤害", 0.6),
            _d("E风灵作成·陆叁零捌伤害", 1, 3.802, dmg_type="skill"),
            _d("Q禁·风灵作成单跳伤害", 2, 2.664, dmg_type="burst"),
        ),
    ),
    "辛焱": CharDamageSpec(
        "物理/火系速切",
        (
            _d("Q叛逆刮弦物理爆发伤害", 2, 6.134, dmg_type="burst", extra_dmg=0.15),
            _shield("E三级热情拂扫护盾量", 1, "def", 2.592, 1525),
        ),
    ),
    "罗莎莉亚": CharDamageSpec(
        "冰系融化/暴击拐副C",
        (
            _d("Q终命的圣礼单跳融化", 2, 2.376, dmg_type="burst", amp=1.5),
            _d("Q终命的圣礼单跳直伤", 2, 2.376, dmg_type="burst"),
            _d("E噬罪的告解两段融化", 1, 3.506, dmg_type="skill", amp=1.5),
        ),
    ),
    "枫原万叶": CharDamageSpec(
        "风系增伤聚怪辅助",
        (
            _tr("风元素扩散单次伤害", 0.6),
            _d("E千早振长按+下落风伤", 1, 7.210, dmg_type="plunge"),
            _d("Q万叶之一刀首刀斩击", 2, 4.723, dmg_type="burst"),
        ),
    ),
    "烟绯": CharDamageSpec(
        "火系重击蒸发主C",
        (
            _d("三枚丹火印重击蒸发", 0, 3.529, dmg_type="charged", amp=1.5, extra_dmg=0.62),
            _d("E丹书立约蒸发伤害", 1, 3.053, dmg_type="skill", amp=1.5),
            _d("Q凭此结约释放蒸发", 2, 3.276, dmg_type="burst", amp=1.5),
        ),
    ),
    "优菈": CharDamageSpec(
        "物理核爆主C",
        (
            _d("Q光降之剑13层核爆伤害", 2, 26.52, dmg_type="burst", res_shred=0.25),
            _d("短按/长按E冰潮的涡旋", 1, 4.421, dmg_type="skill", res_shred=0.25),
            _d("普攻四段参考伤害", 0, 2.226, dmg_type="normal", res_shred=0.25),
        ),
    ),
    # ==================== 2.0 - 2.8 稻妻 ====================
    "宵宫": CharDamageSpec(
        "火系普攻蒸发主C",
        (
            _d("E炽焰箭普攻第五段蒸发", 0, 3.588 * 1.617, dmg_type="normal", amp=1.5, extra_dmg=0.20),
            _d("E炽焰箭普攻第三段蒸发", 0, 3.003 * 1.617, dmg_type="normal", amp=1.5, extra_dmg=0.20),
            _d("E炽焰箭普攻第五段直伤", 0, 3.588 * 1.617, dmg_type="normal", extra_dmg=0.20),
        ),
    ),
    "托马": CharDamageSpec(
        "火系护盾/烈绽放副C",
        (
            _shield("叠满烈烧佑命护盾上限", 1, "hp", 0.3528, 4159),
            _tr("烈绽放单颗草原核伤害", 3.0),
            _d("Q真红炽火之大铠火波", 2, 1.044, dmg_type="burst"),
        ),
    ),
    "早柚": CharDamageSpec(
        "风系治疗辅助",
        (
            _heal("Q呜呼流·影貉缭乱单跳治疗", 2, "atk", 1.438, 1104),
            _tr("风元素扩散单次伤害", 0.6),
            _d("E风风轮舞踢伤害", 1, 2.851, dmg_type="skill"),
        ),
    ),
    "珊瑚宫心海": CharDamageSpec(
        "水系站场/后台治疗",
        (
            _heal("E化海月单跳治疗量", 1, "hp", 0.0792, 932),
            _d("Q仪来羽衣期间普攻首段", 0, 1.231, stat="atk_hp", mult2=0.145, dmg_type="normal"),
            _d("E化海月单跳水伤", 1, 1.965, dmg_type="skill"),
        ),
    ),
    "五郎": CharDamageSpec(
        "岩系防御专辅",
        (
            _d("E犬坂吠吠方圆阵伤害", 1, 1.929, dmg_type="skill"),
            _d("Q兽牙逐突形胜战法单跳", 2, 1.103, stat="def", dmg_type="burst"),
        ),
    ),
    "九条裟罗": CharDamageSpec(
        "雷系攻击暴伤专辅",
        (
            _d("Q煌煌千道镇式主雷爆发", 2, 7.373, dmg_type="burst"),
            _d("Q煌煌千道镇式超激化", 2, 7.373, dmg_type="burst", quicken=1.15),
            _d("E乌羽雷咒炸裂伤害", 1, 2.264, dmg_type="skill"),
        ),
    ),
    "荒泷一斗": CharDamageSpec(
        "岩系防御重击主C",
        (
            _d("Q期间荒泷逆袈裟单斩", 0, 1.802, stat="atk_def", mult2=1.86, dmg_type="charged"),
            _d("Q期间荒泷逆袈裟终结斩", 0, 3.774, stat="atk_def", mult2=3.91, dmg_type="charged"),
            _d("Q期间E阿丑砸落伤害", 1, 5.530, stat="atk_def", mult2=5.72, dmg_type="skill"),
        ),
    ),
    "八重神子": CharDamageSpec(
        "雷系后台激化主/副C",
        (
            _d("E三阶杀生樱单跳超激化", 1, 1.706, dmg_type="skill", quicken=1.15),
            _d("E三阶杀生樱单跳直伤", 1, 1.706, dmg_type="skill"),
            _d("Q大密法·天狐显真四段总伤", 2, 22.71, dmg_type="burst"),
            _d("Q天狐霆雷单段超激化", 2, 6.005, dmg_type="burst", quicken=1.15),
        ),
    ),
    "鹿野院平藏": CharDamageSpec(
        "风系重拳速切主C",
        (
            _d("四层变格E勠心拳伤害", 1, 10.22, dmg_type="skill"),
            _d("Q聚风蹴爆发伤害", 2, 5.665, dmg_type="burst"),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "绮良良": CharDamageSpec(
        "草系护盾辅助",
        (
            _shield("E叠满安全运输箱护盾量", 1, "hp", 0.288, 3389),
            _d("Q秘法·惊喜特派砸落蔓激化", 2, 10.26, dmg_type="burst", quicken=1.25),
        ),
    ),
    "埃洛伊": CharDamageSpec(
        "冰系速切副C",
        (
            _d("Q曙光预言融化伤害", 2, 6.466, dmg_type="burst", amp=1.5),
            _d("E冰尘雪野炸弹伤害", 1, 3.197, dmg_type="skill"),
        ),
    ),
    "申鹤": CharDamageSpec(
        "冰系冰翎增伤专辅",
        (
            _buff("冰翎单次基础倍率加成（82.2%ATK）", 1, "atk", 0.822),
            _d("E仰灵威召将役咒长按", 1, 3.400, dmg_type="skill"),
            _d("Q神女遣灵真诀爆发", 2, 1.814, dmg_type="burst", res_shred=0.15),
        ),
    ),
    "云堇": CharDamageSpec(
        "岩系普攻防御专辅",
        (
            _buff("Q飞云旗阵单次普攻基础加成", 2, "def", 0.683),
            _d("E旋云开相二段蓄力伤害", 1, 6.707, stat="def", dmg_type="skill"),
        ),
    ),
    "久岐忍": CharDamageSpec(
        "雷系超绽放/治疗核心",
        (
            _tr("超绽放单颗草原核伤害", 3.0),
            _heal("E越祓雷草之轮单跳治疗", 1, "hp", 0.054, 635),
            _d("E雷草之轮单跳超激化", 1, 0.454, dmg_type="skill", quicken=1.15),
        ),
    ),
    "神里绫人": CharDamageSpec(
        "水系站场主C",
        (
            _d("E瞬水剑满层浪闪单刀直伤", 1, 1.097, stat="atk_hp", mult2=0.0444, dmg_type="normal"),
            _d("E瞬水剑满层浪闪单刀蒸发", 1, 1.097, stat="atk_hp", mult2=0.0444, dmg_type="normal", amp=2.0),
            _d("Q神里流·水囿单跳水花", 2, 1.196, dmg_type="burst"),
        ),
    ),
    # ==================== 3.0 - 3.8 须弥 ====================
    "柯莱": CharDamageSpec(
        "草系后台挂草副C",
        (
            _d("E拂花去箭单程蔓激化", 1, 2.722, dmg_type="skill", quicken=1.25),
            _d("Q猫猫秘宝爆发蔓激化", 2, 3.633, dmg_type="burst", quicken=1.25),
        ),
    ),
    "多莉": CharDamageSpec(
        "雷系治疗/充能辅助",
        (
            _heal("Q卡萨扎莱宫单跳治疗", 2, "hp", 0.1201, 1413),
            _d("Q灯中幽精连线单跳超激化", 2, 0.286, dmg_type="burst", quicken=1.15),
        ),
    ),
    "提纳里": CharDamageSpec(
        "草系速切蔓激化主C",
        (
            _d("花筥箭+4支藏蕴花矢总伤（蔓激化）", 0, 4.356, dmg_type="charged", quicken=1.25),
            _d("花筥箭首段蔓激化", 0, 1.570, dmg_type="charged", quicken=1.25),
            _d("Q造生缠藤箭单支主箭蔓激化", 2, 1.001, dmg_type="burst", quicken=1.25),
        ),
    ),
    "妮露": CharDamageSpec(
        "水系丰穰之核专辅",
        (
            _tr("丰穰之核爆炸参考伤害（含天赋加成）", 2.0, reaction_bonus=3.0),
            _d("Q浮莲舞步·远梦聆泉两段总伤", 2, 0.742, stat="hp", dmg_type="burst"),
            _d("E剑舞步水月伤害", 1, 0.129, stat="hp", dmg_type="skill"),
        ),
    ),
    "赛诺": CharDamageSpec(
        "雷系激绽站场主C",
        (
            _d("Q期间末途真眼E超激化", 1, 3.550, dmg_type="skill", quicken=1.15),
            _d("Q期间普攻首段超激化", 2, 1.409, dmg_type="normal", quicken=1.15),
            _tr("超绽放单颗草原核伤害", 3.0),
        ),
    ),
    "坎蒂丝": CharDamageSpec(
        "水系普攻附魔辅助",
        (
            _d("E苍鹭庇护满蓄力伤害", 1, 0.342, stat="hp", dmg_type="skill"),
            _d("Q灰鸰仪式水波伤害", 2, 0.119, stat="hp", dmg_type="burst"),
        ),
    ),
    "莱依拉": CharDamageSpec(
        "冰系护盾辅助",
        (
            _shield("E垂裳端凝之夜护盾量", 1, "hp", 0.1944, 2288),
            _d("Q星流摇床之梦单枚星光弹", 2, 0.0835, stat="hp", dmg_type="burst"),
        ),
    ),
    "流浪者": CharDamageSpec(
        "风系空中普攻主C",
        (
            _d("E浮空态普攻三段总伤", 0, 4.980 * 1.53, dmg_type="normal"),
            _d("E浮空态重击伤害", 0, 2.377 * 1.43, dmg_type="charged"),
            _d("Q狂言·式乐五番总伤", 2, 13.25, dmg_type="burst"),
        ),
    ),
    "珐露珊": CharDamageSpec(
        "风系增伤减抗专辅",
        (
            _d("Q抟风秘道爆发伤害", 2, 6.797, dmg_type="burst", res_shred=0.30, extra_dmg=0.324),
            _d("E风压坍陷伤害", 1, 1.944, dmg_type="skill", res_shred=0.30, extra_dmg=0.324),
        ),
    ),
    "瑶瑶": CharDamageSpec(
        "草系治疗辅助",
        (
            _heal("E月桂·抛掷型单颗萝卜治疗", 1, "hp", 0.0309, 363),
            _heal("Q玉颗珊珊月中落单颗治疗", 2, "hp", 0.0363, 427),
            _d("E白玉萝卜爆炸蔓激化", 1, 0.539, dmg_type="skill", quicken=1.25),
        ),
    ),
    "艾尔海森": CharDamageSpec(
        "草系激化站场主C",
        (
            _d("三枚琢光镜剑雨单段蔓激化", 1, 1.210, stat="atk_em", mult2=2.42, dmg_type="skill", quicken=1.25),
            _d("三枚琢光镜剑雨单段直伤", 1, 1.210, stat="atk_em", mult2=2.42, dmg_type="skill"),
            _d("Q殊境·显象缚结单段蔓激化", 2, 2.189, stat="atk_em", mult2=1.75, dmg_type="burst", quicken=1.25),
        ),
    ),
    "迪希雅": CharDamageSpec(
        "火系承伤/爆发副C",
        (
            _d("Q炎啸狮子咬单拳直伤", 2, 1.777, stat="atk_hp", mult2=0.0305, dmg_type="burst"),
            _d("Q炎啸狮子咬单拳蒸发", 2, 1.777, stat="atk_hp", mult2=0.0305, dmg_type="burst", amp=1.5),
            _d("E净焰剑狱协同单跳", 1, 1.084, stat="atk_hp", mult2=0.0186, dmg_type="skill"),
        ),
    ),
    "米卡": CharDamageSpec(
        "冰系物理攻速治疗辅助",
        (
            _heal("Q苍翎的颂愿瞬间全队治疗", 2, "hp", 0.219, 2577),
            _heal("Q鹰翎状态普攻单次治疗", 2, "hp", 0.0438, 515),
        ),
    ),
    "卡维": CharDamageSpec(
        "草系绽放站场主C",
        (
            _tr("草原核引爆伤害（含Q绽放加成）", 2.0, reaction_bonus=0.495),
            _d("E画则巧施引爆伤害", 1, 3.672, dmg_type="skill"),
        ),
    ),
    "白术": CharDamageSpec(
        "草系护盾治疗激绽专辅",
        (
            _heal("E太素诊要全队瞬间治疗", 1, "hp", 0.144, 1694),
            _heal("Q愈气全形论单次护盾治疗", 2, "hp", 0.0936, 1101),
            _shield("Q无郤气护盾单次吸收量", 2, "hp", 0.0144, 169, absorb_mult=2.5),
        ),
    ),
    # ==================== 4.0 - 4.8 枫丹 ====================
    "琳妮特": CharDamageSpec(
        "风系速切副C",
        (
            _d("E谜影障目法伤害", 1, 4.824, dmg_type="skill"),
            _d("Q魔术·运变惊奇爆发", 2, 1.498, dmg_type="burst"),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "林尼": CharDamageSpec(
        "火系纯火蓄力主C",
        (
            _d("二段蓄力隐具魔术箭+礼花弹", 0, 6.912, dmg_type="charged", extra_dmg=0.80),
            _d("五层E眩惑光戏引爆伤害", 1, 7.646, dmg_type="skill", extra_dmg=0.80),
            _d("Q大魔术·灵迹巡游引爆", 2, 7.430, dmg_type="burst", extra_dmg=0.80),
        ),
    ),
    "菲米尼": CharDamageSpec(
        "物理/冰系主C",
        (
            _d("四阶压力E高压粉碎物理伤", 1, 6.804, dmg_type="skill", extra_dmg=0.40),
            _d("零阶E冰元素上挑伤害", 1, 2.340, dmg_type="skill"),
        ),
    ),
    "莱欧斯利": CharDamageSpec(
        "冰系重击/融化主C",
        (
            _d("强化重击·凌跃拳融化伤害", 0, 2.753, dmg_type="charged", amp=1.5, extra_dmg=0.50),
            _d("强化重击·凌跃拳直伤", 0, 2.753, dmg_type="charged", extra_dmg=0.50),
            _d("E期间普攻第五段直伤", 0, 2.587 * 1.703, dmg_type="normal"),
            _d("Q黑金狼噬五段总伤", 2, 11.45, dmg_type="burst"),
        ),
    ),
    "夏洛蒂": CharDamageSpec(
        "冰系全队瞬间治疗",
        (
            _heal("Q全方位确证全队瞬间治疗", 2, "atk", 4.529, 3479),
            _d("E取景·冰点构图法长按", 1, 2.506, dmg_type="skill"),
        ),
    ),
    "夏沃蕾": CharDamageSpec(
        "火雷超载减抗治疗专辅",
        (
            _heal("E近迫式急促拦射单跳治疗", 1, "hp", 0.0481, 565),
            _d("E超量装药弹头伤害（含减抗）", 1, 5.083, dmg_type="skill", res_shred=0.40),
            _d("Q圆阵掷弹爆轰主弹伤害", 2, 6.628, dmg_type="burst", res_shred=0.40),
        ),
    ),
    "娜维娅": CharDamageSpec(
        "岩系结晶炮主C",
        (
            _d("满6层裂晶弹片E典仪式晶火", 1, 14.21, dmg_type="skill", extra_dmg=0.45),
            _d("3层裂晶弹片E典仪式晶火", 1, 14.21, dmg_type="skill"),
            _d("Q如霰澄天的鸣礼首轮炮击", 2, 1.354, dmg_type="burst"),
        ),
    ),
    "嘉明": CharDamageSpec(
        "火系下落蒸发/融化主C",
        (
            _d("E踏云献瑞下落蒸发伤害", 1, 4.147, dmg_type="plunge", amp=1.5),
            _d("E踏云献瑞下落融化伤害", 1, 4.147, dmg_type="plunge", amp=2.0),
            _d("E踏云献瑞下落直伤", 1, 4.147, dmg_type="plunge"),
        ),
    ),
    "闲云": CharDamageSpec(
        "风系下落拐/全队治疗",
        (
            _heal("Q暮集竹星全队瞬间治疗", 2, "atk", 1.660, 1275),
            _d("三段步天梯下落冲击波", 1, 6.084, dmg_type="plunge"),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "千织": CharDamageSpec(
        "岩系后台双倍率副C",
        (
            _d("E袖单次斩击伤害（攻防双倍率）", 1, 1.480, stat="atk_def", mult2=1.85, dmg_type="skill", extra_dmg=0.20),
            _d("E羽袖一触上挑伤害", 1, 2.686, stat="atk_def", mult2=3.36, dmg_type="skill", extra_dmg=0.20),
            _d("Q二刀之形·比翼爆发", 2, 4.615, stat="atk_def", mult2=5.77, dmg_type="burst", extra_dmg=0.20),
        ),
    ),
    "希格雯": CharDamageSpec(
        "水系治疗/战技增伤辅助",
        (
            _heal("E弹跳水疗法单次全队治疗", 1, "hp", 0.0504, 593),
            _d("Q过饱和心意注射单跳水伤", 2, 0.382, stat="hp", dmg_type="burst"),
        ),
    ),
    "赛索斯": CharDamageSpec(
        "雷系精通激化主C",
        (
            _d("贯影箭二段蓄力超激化", 0, 2.520, stat="atk_em", mult2=3.34, dmg_type="charged", quicken=1.15),
            _d("Q期间瞑弦矢单发超激化", 2, 1.450, stat="atk_em", mult2=2.86, dmg_type="charged", quicken=1.15),
        ),
    ),
    "克洛琳德": CharDamageSpec(
        "雷系高频激化/过载主C",
        (
            _d("E贯夜突进（高契三段总伤·超激化）", 1, 3.672, dmg_type="normal", quicken=1.15, extra_cr=0.20),
            _d("E驰猎射击单发超激化", 1, 0.858, dmg_type="normal", quicken=1.15, extra_cr=0.20),
            _d("Q残光将终五段总伤", 2, 11.45, dmg_type="burst", extra_cr=0.20),
        ),
    ),
    "艾梅莉埃": CharDamageSpec(
        "草系燃烧后台副C",
        (
            _d("二阶柔灯之匣单次射击（燃烧+36%）", 1, 1.512, dmg_type="skill", extra_dmg=0.36),
            _d("固有天赋余薰清露单次（600%ATK）", 1, 6.000, dmg_type="skill", extra_dmg=0.36),
            _d("Q香氛演绎三阶单次香露", 2, 3.910, dmg_type="burst", extra_dmg=0.36),
        ),
    ),
    # ==================== 5.0 - 5.8 纳塔 ====================
    "卡齐娜": CharDamageSpec(
        "岩系后台副C/勇者套辅助",
        (
            _d("E冲天转转单次震荡伤害", 1, 1.584, stat="def", dmg_type="skill"),
            _d("Q现在，认真时间爆发", 2, 6.854, stat="def", dmg_type="burst"),
        ),
    ),
    "基尼奇": CharDamageSpec(
        "草系燃烧迴猎贯鳞炮主C",
        (
            _d("E迴猎贯鳞炮单发伤害", 1, 12.37, dmg_type="skill"),
            _d("E环绕射击单次伤害", 1, 1.032, dmg_type="skill"),
            _d("Q向伟大圣龙致意爆发", 2, 2.592, dmg_type="burst"),
        ),
    ),
    "玛拉妮": CharDamageSpec(
        "水系生命蒸发核爆主C",
        (
            _d("三层浪势E巨浪鲨鲨撕咬蒸发", 1, 0.782, stat="hp", dmg_type="normal", amp=2.0),
            _d("三层浪势E巨浪鲨鲨撕咬直伤", 1, 0.782, stat="hp", dmg_type="normal"),
            _d("Q爆瀑飞弹蒸发伤害", 2, 1.052, stat="hp", dmg_type="burst", amp=2.0),
        ),
    ),
    "希诺宁": CharDamageSpec(
        "岩系全能减抗治疗辅助",
        (
            _heal("Q豹蔚律动单跳治疗", 2, "def", 1.836, 1411),
            _d("E音火锻淬突进伤害", 1, 3.226, stat="def", dmg_type="skill", res_shred=0.36),
            _d("Q豹蔚律动爆发伤害", 2, 6.325, stat="def", dmg_type="burst", res_shred=0.36),
        ),
    ),
    "恰斯卡": CharDamageSpec(
        "风系染色蓄力主C",
        (
            _d("E焕光追影弹（染色单发·增幅参考）", 1, 2.999, dmg_type="charged", amp=1.5, extra_dmg=0.65),
            _d("E焕光追影弹（染色单发直伤）", 1, 2.999, dmg_type="charged", extra_dmg=0.65),
            _d("Q索魂命袭溢光弹单发", 2, 3.722, dmg_type="burst"),
        ),
    ),
    "欧洛伦": CharDamageSpec(
        "雷系感电后台副C",
        (
            _d("固有天赋显象超感单次落雷", 1, 1.600, dmg_type="skill"),
            _d("E冥色缒索宿灵球弹射", 1, 3.557, dmg_type="skill"),
            _d("Q黯声回响单跳声波", 2, 0.600, dmg_type="burst"),
        ),
    ),
    "茜特菈莉": CharDamageSpec(
        "冰系护盾减抗融化专辅",
        (
            _shield("E霜昼黑星护盾吸收量", 1, "em", 10.37, 2905),
            _d("Q诸曜饬令冰风暴融化", 2, 10.17, stat="atk_em", mult2=12.0, dmg_type="burst", amp=1.5, res_shred=0.20),
            _d("E霜陨风暴单跳伤害", 1, 0.440, stat="atk_em", mult2=0.90, dmg_type="skill", res_shred=0.20),
        ),
    ),
    "蓝砚": CharDamageSpec(
        "风系攻击护盾辅助",
        (
            _shield("E凤羽剪护盾吸收量", 1, "atk", 4.52, 2658),
            _d("E剪月环单次弹射伤害", 1, 2.38, dmg_type="skill"),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "梦见月瑞希": CharDamageSpec(
        "风系扩散/治疗站场辅助",
        (
            _tr("风元素扩散单次伤害（含梦浮加成）", 0.6, reaction_bonus=1.20),
            _heal("Q安乐秘汤点心单次治疗", 2, "em", 2.88, 1650),
            _d("E秋沙歌枕巡礼冲击波", 1, 1.65, dmg_type="skill"),
        ),
    ),
    "伊安珊": CharDamageSpec(
        "雷系攻击增伤辅助",
        (
            _d("Q三力原理爆发伤害", 2, 6.20, dmg_type="burst"),
            _d("E雷霆踏步冲刺伤害", 1, 3.15, dmg_type="skill"),
        ),
    ),
    "瓦雷莎": CharDamageSpec(
        "雷系下落攻击主C",
        (
            _d("炽热激情·下落冲击直伤", 0, 5.45, dmg_type="plunge"),
            _d("炽热激情·下落冲击超激化", 0, 5.45, dmg_type="plunge", quicken=1.15),
            _d("特殊Q闪耀降临爆发伤害", 2, 7.60, dmg_type="plunge"),
        ),
    ),
    "爱可菲": CharDamageSpec(
        "冰系后台输出/减抗治疗",
        (
            _d("E低温烹饪后台单跳冰伤（含-55%减抗）", 1, 2.16, dmg_type="skill", res_shred=0.55),
            _d("Q花刀技艺爆发冰伤", 2, 10.67, dmg_type="burst", res_shred=0.55),
            _heal("Q花刀技艺全队瞬间治疗", 2, "atk", 3.38, 2595),
        ),
    ),
    "伊法": CharDamageSpec(
        "风系感电/扩散治疗辅助",
        (
            _tr("风元素扩散单次伤害", 0.6, reaction_bonus=0.80),
            _heal("E空中射击单次全队治疗", 1, "em", 1.15, 720),
            _d("Q复合镇静力场爆发", 2, 5.20, dmg_type="burst"),
        ),
    ),
    "丝柯克": CharDamageSpec(
        "冰系高爆发站场/速切主C",
        (
            _d("Q极恶技·灭五段总伤（满蛇之狡谋）", 2, 24.80, dmg_type="burst", extra_dmg=0.60),
            _d("E七相一闪普攻重击单段", 1, 3.85, dmg_type="normal", extra_dmg=0.60),
            _d("E七相一闪尾段斩击", 1, 5.60, dmg_type="normal", extra_dmg=0.60),
        ),
    ),
    "塔利雅": CharDamageSpec(
        "水系攻速护盾辅助",
        (
            _shield("Q圣眷护盾吸收量", 2, "hp", 0.185, 2180),
            _d("E圣礼洗礼水伤", 1, 3.40, dmg_type="skill"),
        ),
    ),
    # ==================== 6.0 - 6.x 挪德卡莱 · 月曜反应体系 ====================
    "伊涅芙": CharDamageSpec(
        "月感电核心后台副C/护盾",
        (
            _lunar("固有天赋·月感电雷暴云直伤", 1, 1.35, stat="atk", coeff=1.8, lunar_bonus=0.35),
            _lunar("月感电反应基础结算伤害", 1, 0.0, coeff=1.8, direct=False, lunar_bonus=0.35),
            _d("E清洗模式·多频脉冲单跳", 1, 2.25, dmg_type="skill"),
            _shield("E光电屏障护盾吸收量", 1, "atk", 3.45, 2420),
        ),
    ),
    "菈乌玛": CharDamageSpec(
        "月绽放核心专辅/副C",
        (
            _lunar("长按E消耗草露·月绽放直伤", 1, 3.60, stat="em", coeff=1.8, lunar_bonus=0.40, res_shred=0.25),
            _lunar("月绽放反应结算伤害（含苍色祷歌）", 2, 0.0, coeff=2.0, direct=False, lunar_bonus=0.55, res_shred=0.25),
            _d("E圣林霜环单跳草伤", 1, 2.15, stat="atk_em", mult2=1.90, dmg_type="skill", res_shred=0.25),
        ),
    ),
    "菲林斯": CharDamageSpec(
        "月感电站场主C",
        (
            _lunar("特殊Q雷霆交响·月感电直伤", 2, 4.85, stat="atk", coeff=1.8, lunar_bonus=0.40),
            _lunar("常规Q旧仪·夜客致访月感电总伤", 2, 8.90, stat="atk", coeff=1.8, lunar_bonus=0.40),
            _lunar("月感电反应单跳伤害", 1, 0.0, coeff=1.8, direct=False, lunar_bonus=0.30),
            _d("E幽焰显迹强化普攻单段", 1, 2.40, dmg_type="normal"),
        ),
    ),
    "爱诺": CharDamageSpec(
        "水系月曜后台挂水辅助",
        (
            _lunar("协同触发·月感电反应参考伤害", 2, 0.0, coeff=1.8, direct=False, lunar_bonus=0.20),
            _d("Q精密水冷装置单跳水伤", 2, 1.48, dmg_type="burst"),
            _d("E妙思捕手冲刺伤害", 1, 2.85, dmg_type="skill"),
        ),
    ),
    "奈芙尔": CharDamageSpec(
        "月绽放重击主C",
        (
            _lunar("特殊重击·幻戏月绽放直伤", 1, 4.95, stat="em", coeff=1.8, lunar_bonus=0.45),
            _lunar("E弈局显影三段月绽放总伤", 1, 7.80, stat="em", coeff=1.8, lunar_bonus=0.45),
            _d("Q圣约·真眸幻戏爆发草伤", 2, 5.20, stat="atk_em", mult2=3.60, dmg_type="burst"),
        ),
    ),
    "少女": CharDamageSpec(
        "月曜体系核心（月绽放/月感电/月结晶）",
        (
            _lunar("引力干涉·月绽放重击直伤", 1, 0.24, stat="hp", coeff=1.8, lunar_bonus=0.40),
            _lunar("引力干涉·月感电/月结晶直伤", 1, 0.20, stat="hp", coeff=1.8, lunar_bonus=0.40),
            _lunar("月曜领域·反应基础结算伤害", 2, 0.0, coeff=1.9, direct=False, lunar_bonus=0.40),
            _d("Q月之领域展开水伤", 2, 0.42, stat="hp", dmg_type="burst"),
        ),
    ),
    "兹白": CharDamageSpec(
        "月结晶站场主C",
        (
            _lunar("强化E灵驹飞踏·月结晶直伤", 1, 4.40, stat="def", coeff=1.8, lunar_bonus=0.35),
            _lunar("Q三垣威仪二段·月结晶直伤", 2, 5.80, stat="def", coeff=1.8, lunar_bonus=0.35),
            _d("月转时隙·普攻第四段岩伤", 1, 2.65, stat="def", dmg_type="normal"),
        ),
    ),
    "叶洛亚": CharDamageSpec(
        "月结晶专辅/副C",
        (
            _lunar("月结晶协同触发伤害", 2, 2.85, stat="em", coeff=1.8, lunar_bonus=0.30),
            _d("E破晓夜莺协同伤害", 1, 3.10, stat="def_em", mult2=2.20, dmg_type="skill"),
            _d("Q无影之灯爆发伤害", 2, 5.40, stat="def_em", mult2=3.00, dmg_type="burst"),
        ),
    ),
    "莉奈娅": CharDamageSpec(
        "月结晶后台副C/治疗",
        (
            _lunar("E露米重锤·月结晶直伤", 1, 3.60, stat="def", coeff=1.8, lunar_bonus=0.35),
            _lunar("月结晶反应结算伤害", 1, 0.0, coeff=1.8, direct=False, lunar_bonus=0.30),
            _heal("Q野外求生指南单跳治疗", 2, "def", 1.55, 1320),
        ),
    ),
    # ==================== 7.0 - 7.x 至冬 · 星曜（星烁）反应体系 ====================
    "法尔伽": CharDamageSpec(
        "风系高倍率站场主C",
        (
            _d("E北风突进·强化重击总伤", 1, 8.60, dmg_type="charged", extra_dmg=0.45),
            _d("Q狼灵咆哮·终结斩击伤害", 2, 14.20, dmg_type="burst", extra_dmg=0.45),
            _stellar("星扩散协同触发伤害（满层）", 1, 2.40, stat="atk", stacks=12, stellar_bonus=0.30),
        ),
    ),
    "尼可": CharDamageSpec(
        "火系星曜体系辅助/副C",
        (
            _d("E星穹秘火协同融化伤害", 1, 3.95, dmg_type="skill", amp=2.0),
            _d("Q先知启示爆发融化伤害", 2, 9.80, dmg_type="burst", amp=2.0),
            _shield("E星辉护壁吸收量", 1, "atk", 3.60, 2500),
        ),
    ),
    "桑多涅": CharDamageSpec(
        "星超导核心（木偶）",
        (
            _stellar("极星辉域·星超导满层核心伤害", 1, 3.80, stat="atk", stacks=12, stellar_bonus=0.45, res_shred=0.20),
            _stellar("极星辉域·星超导基础反应结算", 2, 0.0, stacks=12, stellar_bonus=0.45, res_shred=0.20),
            _d("E机关自律战偶重击岩伤", 1, 5.40, dmg_type="skill"),
            _d("Q至冬傀儡终曲爆发伤害", 2, 11.20, dmg_type="burst"),
        ),
    ),
    "安娜丝塔夏": CharDamageSpec(
        "冰系星超导/融化核心",
        (
            _stellar("极星辉域·星超导满层爆发伤害", 2, 5.20, stat="atk", stacks=12, stellar_bonus=0.50, res_shred=0.25),
            _d("E霜冕裁决强化冰伤", 1, 6.40, dmg_type="skill", res_shred=0.25),
            _d("Q冬宫敕令融化核爆伤害", 2, 13.50, dmg_type="burst", amp=1.5, res_shred=0.25),
        ),
    ),
    "米提亚": CharDamageSpec(
        "雷系星超导主C",
        (
            _stellar("特殊重击·递变聚爆星超导伤害", 0, 5.60, stat="atk_em", mult2=4.20, stacks=12, stellar_bonus=0.45, res_shred=0.20),
            _stellar("E稳态炉心消耗递变信标伤害", 1, 2.25, stat="atk_em", mult2=1.95, stacks=12, stellar_bonus=0.40, res_shred=0.20),
            _stellar("[单枚信标] E稳态炉心引爆伤害", 1, 2.55, stat="atk_em", mult2=2.20, stacks=12, stellar_bonus=0.40, res_shred=0.20),
            _d("[稳态炉心] Q技能爆发伤害", 2, 7.60, stat="atk_em", mult2=2.60, dmg_type="burst"),
        ),
    ),
    # ==================== 6.x - 7.x 蒙德 / 挪德卡莱 / 至冬 实装角色补齐 ====================
    # Lv.10 倍率来源：biligame 原神WIKI 角色页（2027-01 抓取）；生日/地区与 Yatta 角色接口核对一致。
    "杜林": CharDamageSpec(
        "火系后台蒸发/减抗辅助与元素爆发副C",
        (
            _d("E转变·白化之是伤害", 1, 1.901, dmg_type="skill"),
            _d("E转变·黑度之否三段总伤", 1, 3.422, dmg_type="skill"),
            _d("Q白化法·如光流变三段总伤", 2, 5.889, dmg_type="burst"),
            _d("Q白焰之龙单次吐息（含肇象满层增伤）", 2, 1.704, dmg_type="burst", extra_dmg=0.75),
            _d(
                "Q黑蚀之龙单次攻击（蒸发含肇象增伤）",
                2,
                2.337,
                dmg_type="burst",
                amp=1.5,
                reaction_bonus=0.40,
                extra_dmg=0.75,
            ),
        ),
    ),
    "雅珂达": CharDamageSpec(
        "风系后台治疗/元素染色辅助",
        (
            _d("E秘藏瓶装满伤害", 1, 3.816, dmg_type="skill"),
            _d("E猫猫球伤害", 1, 2.304, dmg_type="skill"),
            _d("Q秘器·猎人的七道具伤害", 2, 3.730, dmg_type="burst"),
            _d("Q猫型家用互助协调器单次伤害", 2, 0.311, dmg_type="burst"),
            _heal("Q猫型家用互助协调器单跳治疗", 2, "atk", 1.438, 1102),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "洛恩": CharDamageSpec(
        "冰系元素战技启动站场主C",
        (
            _d("E奇兵诡出·特殊普攻五段总伤", 1, 10.500, dmg_type="normal"),
            _d("E镂骨彻心四段总伤", 1, 4.320, dmg_type="skill"),
            _d("重击两段总伤", 1, 3.906, dmg_type="charged"),
            _d("Q裁罚遂成六段总伤", 2, 12.828, dmg_type="burst"),
            _d("Q裁罚遂成单段融化伤害", 2, 2.138, dmg_type="burst", amp=2.0),
            _d("A1破邪之刃追加冰伤", 1, 5.000, dmg_type="skill"),
        ),
    ),
    "布伦妮": CharDamageSpec(
        "风系增伤/扩散辅助与副C",
        (
            _d("E叮铃铃·猎魔之音伤害", 1, 3.014, dmg_type="skill"),
            _d("E咚锵锵·裁魔之惩转化伤害", 1, 3.682, dmg_type="skill"),
            _d("Q铃鸣·狩魔之刻伤害", 2, 1.745, dmg_type="burst"),
            _d("Q诱巫饵铃·寻猎单次伤害", 2, 1.268, dmg_type="burst"),
            _d("A1裁断追惩追加伤害", 2, 1.500, dmg_type="burst"),
            _tr("风元素扩散单次伤害", 0.6),
        ),
    ),
    "瓦列里": CharDamageSpec(
        "雷系护盾/星超导增伤辅助",
        (
            _d("E攻势防御·堡垒骤进伤害", 1, 2.988, dmg_type="skill"),
            _shield("E蓄雷护盾雷伤吸收量", 1, "atk", 3.760, 2881, absorb_mult=2.5),
            _d("Q火力焦点·雷霰急袭伤害", 2, 2.432, dmg_type="burst"),
            _d("Q雷霰重弹伤害", 2, 0.567, dmg_type="burst"),
            _d("特殊重击·臼炮直射抵近轰击伤害", 0, 4.126, dmg_type="charged"),
            _buff("攻斥指令·星超导单次基础增伤", 0, "atk", 1.3133),
            _buff("攻斥指令·雷伤单次基础增伤", 0, "atk", 0.4378),
        ),
    ),
    "沃雅妮莎": CharDamageSpec(
        "水系治疗/减抗/星扩散辅助",
        (
            _d("E宣叙·晨声纷流技能伤害（减抗）", 1, 0.059, stat="hp", dmg_type="skill", res_shred=0.30),
            _d("E唤春角笛单次伤害（减抗）", 1, 0.059, stat="hp", dmg_type="skill", res_shred=0.30),
            _heal("E遥久之歌单跳治疗", 1, "hp", 0.0504, 593),
            _d(
                "Q终奏·伴尔沉沦伤害（遥久之歌强化）",
                2,
                0.822,
                stat="hp",
                dmg_type="burst",
                extra_dmg=0.864,
                res_shred=0.30,
            ),
            _stellar("星扩散反应参考伤害（满层，含A1风抗降低）", 0, 0.0, stacks=12, res_shred=0.35),
        ),
    ),
    "薇斯纳": CharDamageSpec(
        "风系星扩散站场主C",
        (
            _stellar("E翔风剑二阶灵剑·星扩散伤害", 1, 2.016, stacks=12, stellar_bonus=0.14),
            _stellar("E翔风剑三阶灵剑·星扩散四段总伤", 1, 3.224, stacks=12, stellar_bonus=0.14),
            _stellar("E翔风剑三阶最终段·星扩散伤害", 1, 2.822, stacks=12, stellar_bonus=0.14),
            _stellar("Q致礼·灵剑星扩散伤害", 2, 4.738, stacks=12, stellar_bonus=0.14),
            _d("E操典·制胜有道伤害", 1, 0.720, dmg_type="skill"),
            _d("重击伤害", 0, 2.630, dmg_type="charged"),
            _d("风翎协同伤害", 1, 0.187, dmg_type="skill"),
        ),
    ),
    "达妮卡": CharDamageSpec(
        "雷系护盾/星超导辅助与站场副C",
        (
            _stellar("E护持之志·星超导伤害", 1, 1.221, stacks=12, stellar_bonus=0.14, res_shred=0.15),
            _stellar("E荡除之志·星超导伤害", 1, 1.437, stacks=12, stellar_bonus=0.14, res_shred=0.15),
            _shield("E御卫护盾吸收量", 1, "atk", 4.202, 3220.4),
            _d("E涤尘准锚技能伤害", 1, 0.770, dmg_type="skill", res_shred=0.15),
            _d("准雷定锚协同攻击伤害", 1, 0.685, dmg_type="skill", res_shred=0.15),
            _d("Q净世卫仪一段雷伤", 2, 1.346, dmg_type="burst", res_shred=0.15),
            _stellar("Q净世卫仪一段·星超导伤害", 2, 0.796, stacks=12, stellar_bonus=0.14, res_shred=0.15),
            _stellar("Q净世卫仪五段·星超导伤害", 2, 1.193, stacks=12, stellar_bonus=0.14, res_shred=0.15),
            _d("Q净世卫仪五段雷伤", 2, 1.559, dmg_type="burst", res_shred=0.15),
        ),
    ),
    "阿罗夏": CharDamageSpec(
        "雷系攻击/星超导增伤与治疗辅助",
        (
            _d("E伏袭霆击点按伤害", 1, 5.161, dmg_type="skill"),
            _d("E伏袭霆击长按伤害", 1, 6.451, dmg_type="skill"),
            _d("Q轰霆猎场单次伤害", 2, 1.349, dmg_type="burst"),
            _d("Q图加林撕咬单次伤害", 2, 0.904, dmg_type="burst"),
            _heal("A1惊醒沉睡的林线治疗量", 1, "atk", 1.200, 0.0),
            _stellar("星超导反应参考伤害（满层，含A4增伤）", 0, 0.0, stacks=12, stellar_bonus=0.20),
            _buff("E猎者之准攻击力加成（两层）", 1, "atk", 0.424),
        ),
    ),
    "奥黛塔": CharDamageSpec(
        "冰系星超导/星扩散主C",
        (
            _stellar("E柔板·破晓终奏终段星超导伤害", 1, 5.500, stacks=12, stellar_bonus=0.44),
            _stellar("E柔板·破晓终奏终段星扩散伤害", 1, 8.260, stacks=12, stellar_bonus=0.44),
            _stellar("E拂羽舞步星超导单次伤害", 1, 0.490, stacks=12, stellar_bonus=0.44),
            _stellar("E旋翼舞步星超导单次伤害", 1, 0.580, stacks=12, stellar_bonus=0.44),
            _d("E柔板·幻灵夜舞技能伤害", 1, 1.945, dmg_type="skill"),
            _d("E破晓终奏持续伤害", 1, 1.725, dmg_type="skill"),
            _d("Q疾板·苍羽一梦斩击伤害", 2, 1.983, dmg_type="burst"),
            _d("Q疾板·苍羽一梦斩击最终段伤害", 2, 3.065, dmg_type="burst"),
        ),
    ),
}
