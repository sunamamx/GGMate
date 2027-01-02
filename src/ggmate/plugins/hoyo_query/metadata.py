"""Genshin Impact & HSR static + syncable metadata (characters, props, aliases, birthdays, talent books)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_BUNDLED_EQUIP_BASELINE = (
    Path(__file__).resolve().parent / "data" / "genshin_equip_baseline.json"
)

_WEAPON_TYPE_PREFIX_CN: dict[str, str] = {
    "Sword_": "单手剑",
    "Claymore_": "双手剑",
    "Pole_": "长柄武器",
    "Bow_": "弓",
    "Catalyst_": "法器",
}
_GENERIC_WEAPON_NAMES: frozenset[str] = frozenset(
    {"", "武器", *_WEAPON_TYPE_PREFIX_CN.values()}
)


def is_unresolved_weapon_name(name: str | None) -> bool:
    """Return True if a weapon name is empty, an internal Enka stem, or a generic type fallback."""
    txt = str(name or "").strip()
    if txt in _GENERIC_WEAPON_NAMES:
        return True
    return txt.startswith(tuple(_WEAPON_TYPE_PREFIX_CN.keys()))


def _weapon_type_fallback(stem: str) -> str:
    for prefix, cn_type in _WEAPON_TYPE_PREFIX_CN.items():
        if stem.startswith(prefix):
            return cn_type
    return "武器"

# Enka appendPropId / mainPropId -> (short_cn_label, is_percent, score_key)
PROP_META: dict[str, tuple[str, bool, str]] = {
    "FIGHT_PROP_HP": ("小生命", False, "hp_flat"),
    "FIGHT_PROP_HP_PERCENT": ("大生命", True, "hp_pct"),
    "FIGHT_PROP_ATTACK": ("小攻击", False, "atk_flat"),
    "FIGHT_PROP_ATTACK_PERCENT": ("大攻击", True, "atk_pct"),
    "FIGHT_PROP_DEFENSE": ("小防御", False, "def_flat"),
    "FIGHT_PROP_DEFENSE_PERCENT": ("大防御", True, "def_pct"),
    "FIGHT_PROP_CRITICAL": ("暴击率", True, "crit_rate"),
    "FIGHT_PROP_CRITICAL_HURT": ("暴击伤害", True, "crit_dmg"),
    "FIGHT_PROP_CHARGE_EFFICIENCY": ("充能效率", True, "er"),
    "FIGHT_PROP_ELEMENT_MASTERY": ("元素精通", False, "em"),
    "FIGHT_PROP_HEAL_ADD": ("治疗加成", True, "heal"),
    "FIGHT_PROP_PHYSICAL_ADD_HURT": ("物理伤害", True, "dmg_phys"),
    "FIGHT_PROP_FIRE_ADD_HURT": ("火伤加成", True, "dmg_pyro"),
    "FIGHT_PROP_ELEC_ADD_HURT": ("雷伤加成", True, "dmg_electro"),
    "FIGHT_PROP_WATER_ADD_HURT": ("水伤加成", True, "dmg_hydro"),
    "FIGHT_PROP_GRASS_ADD_HURT": ("草伤加成", True, "dmg_dendro"),
    "FIGHT_PROP_WIND_ADD_HURT": ("风伤加成", True, "dmg_anemo"),
    "FIGHT_PROP_ROCK_ADD_HURT": ("岩伤加成", True, "dmg_geo"),
    "FIGHT_PROP_ICE_ADD_HURT": ("冰伤加成", True, "dmg_cryo"),
}

EQUIP_SLOT_ORDER: dict[str, tuple[int, str]] = {
    "EQUIP_BRACER": (0, "生之花"),
    "EQUIP_NECKLACE": (1, "死之羽"),
    "EQUIP_SHOES": (2, "时之沙"),
    "EQUIP_RING": (3, "空之杯"),
    "EQUIP_DRESS": (4, "理之冠"),
}

ELEMENT_CN: dict[str, str] = {
    "Pyro": "火",
    "Hydro": "水",
    "Anemo": "风",
    "Electro": "雷",
    "Dendro": "草",
    "Cryo": "冰",
    "Geo": "岩",
    "Fire": "火",
    "Ice": "冰",
    "Lightning": "雷",
    "Wind": "风",
    "Quantum": "量子",
    "Imaginary": "虚数",
    "Physical": "物理",
}

# Enka fightPropMap element damage keys -> element name
DMG_PROP_TO_ELEMENT: dict[str, str] = {
    "40": "Pyro",
    "41": "Electro",
    "42": "Hydro",
    "43": "Dendro",
    "44": "Anemo",
    "45": "Geo",
    "46": "Cryo",
}

# Talent book rotation: weekday_group 1=(Mon/Thu), 2=(Tue/Fri), 3=(Wed/Sat), Sunday=all
TALENT_BOOKS: dict[str, dict[int, str]] = {
    "蒙德": {1: "自由", 2: "抗争", 3: "诗文"},
    "璃月": {1: "繁荣", 2: "勤劳", 3: "黄金"},
    "稻妻": {1: "浮世", 2: "风雅", 3: "天光"},
    "须弥": {1: "诤言", 2: "巧思", 3: "笃行"},
    "枫丹": {1: "公平", 2: "正义", 3: "秩序"},
    "纳塔": {1: "角逐", 2: "焚燔", 3: "纷争"},
    "挪德卡莱": {1: "月光", 2: "乐园", 3: "浪迹"},
    "至冬": {1: "慈爱", 2: "坚忍", 3: "荣光"},
}


@dataclass(slots=True)
class CharacterMeta:
    id: str
    name: str
    element: str = "Default"
    rarity: int = 5
    icon: str = ""
    splash: str = ""
    region: str = ""
    talent_day: int = 0  # 1=Mon/Thu, 2=Tue/Fri, 3=Wed/Sat
    birthday: str = ""  # MM-DD
    aliases: list[str] = field(default_factory=list)
    const_icons: list[str] = field(default_factory=list)
    skill_icons: list[str] = field(default_factory=list)
    skill_order: list[str] = field(default_factory=list)
    proud_map: dict[str, str] = field(default_factory=dict)


# Offline fallback for which talent slot C3 boosts (0=A, 1=E, 2=Q) when Enka ProudMap is not synced.
# Default is 1 (E); only non-E characters need explicit entries here.
C3_TALENT_SLOT: dict[str, int] = {
    # C3 boosts Normal Attack (0)
    "10000087": 0,  # 那维莱特
    "10000096": 0,  # 阿蕾奇诺
    "10000086": 0,  # 莱欧斯利
    "10000084": 0,  # 林尼
    "10000075": 0,  # 流浪者 (C3=Q below overrides if needed; Wanderer C3=Q, C5=E)
    # C3 boosts Burst (2)
    "10000052": 2,  # 雷电将军
    "10000089": 2,  # 芙宁娜
    "10000060": 2,  # 夜兰
    "10000106": 2,  # 玛薇卡
    "10000002": 2,  # 神里绫华
    "10000003": 2,  # 琴
    "10000015": 2,  # 凯亚
    "10000022": 2,  # 温迪
    "10000023": 2,  # 香菱
    "10000024": 2,  # 北斗
    "10000025": 2,  # 行秋
    "10000035": 2,  # 七七
    "10000036": 2,  # 重云
    "10000037": 2,  # 甘雨
    "10000041": 2,  # 莫娜
    "10000042": 2,  # 刻晴
    "10000045": 2,  # 罗莎莉亚
    "10000051": 2,  # 优菈
    "10000054": 2,  # 珊瑚宫心海
    "10000056": 2,  # 九条裟罗
    "10000057": 2,  # 荒泷一斗
    "10000066": 2,  # 神里绫人
    "10000070": 2,  # 妮露
    "10000071": 2,  # 赛诺
    "10000114": 2,  # 丝柯克
    "10000120": 2,  # 菲林斯
    "10000149": 2,  # 安娜丝塔夏
}
C3_TALENT_SLOT["10000075"] = 2  # 流浪者 C3=Q


# 4-star Genshin character IDs (all others default to 5-star)
FOUR_STAR_CHAR_IDS: set[str] = {
    "10000006", "10000014", "10000015", "10000020", "10000021", "10000023",
    "10000024", "10000025", "10000027", "10000031", "10000032", "10000034",
    "10000036", "10000039", "10000043", "10000044", "10000045", "10000048",
    "10000050", "10000053", "10000055", "10000056", "10000059", "10000061",
    "10000064", "10000065", "10000067", "10000068", "10000072", "10000074",
    "10000076", "10000077", "10000080", "10000081", "10000083", "10000085",
    "10000088", "10000090", "10000092", "10000097", "10000100", "10000105",
    "10000108", "10000110", "10000113", "10000115", "10000121", "10000124",
    "10000127", "10000132", "10000137", "10000148",
}

# Verified offline skill/constellation icons (all other characters populated automatically via Enka characters.json)
_POPULAR_SKILL_CONST_ICONS: dict[str, tuple[list[str], list[str]]] = {
    "10000052": (
        ["Skill_A_03", "Skill_S_Shougun_01", "Skill_E_Shougun_01_HD"],
        [
            "UI_Talent_S_Shougun_01",
            "UI_Talent_S_Shougun_03",
            "UI_Talent_U_Shougun_02",
            "UI_Talent_S_Shougun_02",
            "UI_Talent_U_Shougun_01",
            "UI_Talent_S_Shougun_04",
        ],
    ),
    "10000089": (
        ["Skill_A_01", "Skill_S_Furina_01", "Skill_E_Furina_01_HD"],
        [],
    ),
    "10000087": (
        ["Skill_A_Catalyst_MD", "Skill_S_Neuvillette_01", "Skill_E_Neuvillette_01_HD"],
        [],
    ),
    "10000046": (
        ["Skill_A_03", "Skill_S_Hutao_01", "Skill_E_Hutao_01_HD"],
        [],
    ),
    "10000060": (
        ["Skill_A_02", "Skill_S_Yelan_01", "Skill_E_Yelan_01_HD"],
        [],
    ),
    "10000073": (
        ["Skill_A_Catalyst_MD", "Skill_S_Nahida_01", "Skill_E_Nahida_01_HD"],
        [],
    ),
    "10000030": (
        ["Skill_A_03", "Skill_S_Zhongli_01", "Skill_E_Zhongli_01_HD"],
        [],
    ),
    "10000096": (
        ["Skill_A_03", "Skill_S_Arlecchino_01", "Skill_E_Arlecchino_01_HD"],
        [],
    ),
    "10000106": (
        ["Skill_A_04", "Skill_S_Mavuika_01", "Skill_E_Mavuika_01"],
        [
            "UI_Talent_S_Mavuika_01",
            "UI_Talent_S_Mavuika_02",
            "UI_Talent_U_Mavuika_01",
            "UI_Talent_S_Mavuika_03",
            "UI_Talent_U_Mavuika_02",
            "UI_Talent_S_Mavuika_04",
        ],
    ),
    "10000125": (
        ["Skill_A_Catalyst_MD", "Skill_S_Columbina_01", "Skill_E_Columbina_01"],
        [
            "UI_Talent_S_Columbina_01",
            "UI_Talent_S_Columbina_02",
            "UI_Talent_U_Columbina_01",
            "UI_Talent_S_Columbina_03",
            "UI_Talent_U_Columbina_02",
            "UI_Talent_S_Columbina_04",
        ],
    ),
}

# Offline weapon fallback table keyed by icon stem (after UI_EquipIcon_) -> (cn_name, rarity, short_effect)
WEAPON_META_BY_ICON: dict[str, tuple[str, int, str]] = {
    "Pole_Narukami": ("薙草之稻光", 5, "超出100%的元素充能效率按比例转化为攻击力，施放元素爆发后充能提升。"),
    "Pole_Homa": ("护摩之杖", 5, "生命值提升20%~40%，基于生命上限获得额外攻击力，半血以下进一步提升。"),
    "Pole_BloodMoon": ("赤月之形", 5, "重击命中赋予生命之契，拥有生命之契时造成伤害大幅提升。"),
    "Pole_Mori": ("「渔获」", 4, "元素爆发造成的伤害与元素爆发暴击率提升。"),
    "Pole_Zephyrus": ("西风长枪", 4, "攻击暴击时有几率产生元素微粒，为全队回复元素能量。"),
    "Pole_Stardust": ("匣里灭辰", 4, "对处于水或火元素影响下的敌人造成的伤害提升。"),
    "Pole_Noire": ("黑缨枪", 3, "副词条高额生命值加成，对史莱姆类敌人伤害提升。"),
    "Sword_Regalis": ("静水流涌之辉", 5, "生命值变动提升战技伤害；队友生命值变动提升自身生命上限。"),
    "Sword_Narukami": ("雾切之回光", 5, "获得全元素伤害加成，普攻/爆发/能量不满时叠加雾切之巴印增伤。"),
    "Sword_Widsith": ("苍古自由之誓", 5, "触发元素反应叠加奋起之符，为全队提供普攻/重击/下落增伤与攻击力。"),
    "Sword_Fossil": ("祭礼剑", 4, "元素战技造成伤害时有概率重置战技冷却时间。"),
    "Sword_Zephyrus": ("西风剑", 4, "攻击暴击时有几率产生元素微粒，缓解队伍充能压力。"),
    "Sword_Exotic": ("铁蜂刺", 4, "造成元素伤害后提升自身造成的所有伤害，可叠加2层。"),
    "Sword_Dawn": ("黎明神剑", 3, "生命值高于90%时，暴击率大幅提升。"),
    "Catalyst_Brisingamen": ("帷间夜曲", 5, "生命上限提升，触发月曜反应或造成月曜反应伤害时回复元素能量，并进一步提升生命上限与月曜反应暴击伤害。"),
    "Catalyst_Iudex": ("万世流涌大典", 5, "生命值提升；生命值变动时重击伤害大幅提升，叠满回复元素能量。"),
    "Catalyst_Ayus": ("千夜浮梦", 5, "按队伍同/异元素角色数量分别提供元素精通或元素伤害加成，全队精通提升。"),
    "Catalyst_Troupe": ("流浪乐章", 4, "登场随机获得攻击/全元素伤/元素精通高额增益之一，持续10秒。"),
    "Catalyst_Proto": ("试作金珀", 4, "施放元素爆发后持续回复自身能量并为全队恢复生命值。"),
    "Bow_Kirin": ("若水", 5, "生命值提升；周围存在敌人时，无论前台后台造成伤害均大幅提升。"),
    "Bow_Amos": ("阿莫斯之弓", 5, "普攻与重击伤害提升，箭矢飞行时间越长伤害加成越高。"),
    "Bow_Zephyrus": ("西风猎弓", 4, "攻击暴击时有几率产生元素微粒，为全队回复元素能量。"),
    "Bow_Fossil": ("祭礼弓", 4, "元素战技造成伤害时有概率重置冷却时间。"),
    "Claymore_Radiance": ("焚曜千阳", 5, "施放战技或爆发后获得暴击伤害与攻击力大幅提升，夜魂加持下效果增强。"),
    "Claymore_Wolfmound": ("狼的末路", 5, "攻击力提升；命中生命值低于30%的敌人时全队攻击力大幅提升。"),
    "Claymore_Lapis": ("螭骨剑", 4, "角色在场时每4秒提升造成的伤害，最多叠加5层。"),
}

# Offline artifact set table keyed by Enka set numeric ID (from UI_RelicIcon_{set_id}_x) -> (cn_name, 2pc/4pc summary)
ARTIFACT_SET_BY_ID: dict[str, tuple[str, str]] = {
    "15001": ("角斗士的终幕礼", "2件+18%攻击 · 4件单手剑/双手剑/长柄普攻+35%"),
    "15002": ("翠绿之影", "2件+15%风伤 · 4件扩散增伤60%并降低对应元素抗性40%"),
    "15003": ("流浪大地的乐团", "2件+80精通 · 4件法器/弓箭重击+35%"),
    "15004": ("被怜爱的少女", "2件+15%治疗加成 · 4件释放战技或爆发后全队受治疗+20%"),
    "15005": ("如雷的盛怒", "2件+15%雷伤 · 4件雷系反应增伤并缩短战技冷却"),
    "15006": ("炽烈的炎之魔女", "2件+15%火伤 · 4件蒸发/融化系数+15%，战技叠火伤"),
    "15007": ("昔日宗室之仪", "2件+20%爆发伤 · 4件爆发后全队+20%攻击力"),
    "15008": ("染血的骑士道", "2件+25%物伤 · 4件击败敌人后重击增伤50%"),
    "15014": ("冰风迷途的勇士", "2件+15%冰伤 · 4件攻击冰附着/冻结敌人+20%/40%暴击"),
    "15015": ("悠古的磐岩", "2件+15%岩伤 · 4件拾取结晶晶片全队对应元素伤+35%"),
    "15016": ("沉沦之心", "2件+15%水伤 · 4件战技后普攻重击增伤30%"),
    "15017": ("千岩牢固", "2件+20%生命 · 4件战技命中全队+20%攻击与30%护盾强效"),
    "15018": ("苍白之火", "2件+25%物伤 · 4件战技叠攻击，满层物伤翻倍"),
    "15019": ("追忆之注连", "2件+18%攻击 · 4件耗能提升普攻/重击/下落+50%"),
    "15020": ("绝缘之旗印", "2件+20%充能 · 4件基于充能提升爆发伤害(至多75%)"),
    "15021": ("华馆梦醒形骸记", "2件+30%防御 · 4件问答叠层至多+24%防御与24%岩伤"),
    "15022": ("海染砗磲", "2件+15%治疗加成 · 4件记录治疗量产生海染泡沫炸伤"),
    "15023": ("辰砂往生录", "2件+18%攻击 · 4件爆发后生命降低叠加高额攻击力"),
    "15024": ("来歆余响", "2件+18%攻击 · 4件普攻概率获得70%攻击力基础倍率加成"),
    "15025": ("深林的记忆", "2件+15%草伤 · 4件战技/爆发命中降低目标30%草抗"),
    "15026": ("饰金之梦", "2件+80精通 · 4件按队伍元素构成提升攻击或精通"),
    "15027": ("沙上楼阁史话", "2件+15%风伤 · 4件重击命中后攻速+10%、普攻/重击/下落+40%"),
    "15028": ("乐园遗落之花", "2件+80精通 · 4件绽放/超绽放/烈绽放伤害至多+80%"),
    "15029": ("水仙之梦", "2件+15%水伤 · 4件叠满镜中水仙+25%攻击与15%水伤"),
    "15030": ("花海甘露之光", "2件+20%生命 · 4件受击叠层战技与爆发增伤至多50%"),
    "15031": ("逐影猎人", "2件+15%普攻重击 · 4件血量变动至多+36%暴击"),
    "15032": ("黄金剧团", "2件+20%战技伤 · 4件战技增伤至多70%"),
    "15033": ("昔时之歌", "2件+15%治疗加成 · 4件记录治疗量转化为前台基础伤害加成"),
    "15034": ("回声之林夜话", "2件+18%攻击 · 4件战技后获得结晶护盾+50%岩伤"),
    "15035": ("谐律异想断章", "2件+18%攻击 · 4件生命之契变动至多+54%增伤"),
    "15036": ("未竟的遐思", "2件+18%攻击 · 4件燃烧状态下增伤至多50%"),
    "15037": ("烬城勇者绘卷", "2件触发夜魂迸发回能 · 4件触发反应全队+40%对应元素伤"),
    "15038": ("黑曜秘典", "2件夜魂+15%增伤 · 4件消耗夜魂+40%暴击"),
    "15039": ("深廊终曲", "2件+15%冰伤 · 4件0能量时普攻或爆发增伤60%"),
    "15040": ("长夜之誓", "2件+25%下落伤 · 4件下落/重击/战技叠层至多+75%下落伤"),
    "15041": ("穹境示现之夜", "2件+80精通 · 4件月曜体系触发+30%暴击与10%月曜增伤"),
    "15042": ("纺月的夜歌", "2件+20%充能 · 4件全队+120精通与10%月曜反应增伤"),
    "15043": ("晨星与月的晓歌", "2件+80精通 · 4件后台大幅提升月曜反应伤害（月兆满辉额外增伤）"),
    "15044": ("风起之日", "2件+18%攻击 · 4件触发元素反应后提升攻击力与暴击率"),
}

# Talent book icon IDs on Enka CDN (3-star golden philosophy book)
TALENT_BOOK_ICONS: dict[str, str] = {
    "自由": "UI_ItemIcon_104303",
    "抗争": "UI_ItemIcon_104306",
    "诗文": "UI_ItemIcon_104309",
    "繁荣": "UI_ItemIcon_104312",
    "勤劳": "UI_ItemIcon_104315",
    "黄金": "UI_ItemIcon_104318",
    "浮世": "UI_ItemIcon_104322",
    "风雅": "UI_ItemIcon_104325",
    "天光": "UI_ItemIcon_104328",
    "诤言": "UI_ItemIcon_104331",
    "巧思": "UI_ItemIcon_104334",
    "笃行": "UI_ItemIcon_104337",
    "公平": "UI_ItemIcon_104340",
    "正义": "UI_ItemIcon_104343",
    "秩序": "UI_ItemIcon_104346",
    "角逐": "UI_ItemIcon_104349",
    "焚燔": "UI_ItemIcon_104352",
    "纷争": "UI_ItemIcon_104355",
    "月光": "UI_ItemIcon_104358",
    "乐园": "UI_ItemIcon_104361",
    "浪迹": "UI_ItemIcon_104364",
    "慈爱": "UI_ItemIcon_104367",
    "坚忍": "UI_ItemIcon_104370",
    "荣光": "UI_ItemIcon_104373",
}


# Comprehensive offline Genshin character table (1.0 - 7.x), extensible via Enka characters.json sync.
# Tuple format: (name, element, icon_key, region, talent_day, birthday, aliases)
_RAW_GENSHIN_META: dict[str, tuple[str, str, str, str, int, str, tuple[str, ...]]] = {
    "10000002": ("神里绫华", "Cryo", "UI_AvatarIcon_Ayaka", "稻妻", 2, "09-28", ("绫华", "神里", "ayaka")),
    "10000003": ("琴", "Anemo", "UI_AvatarIcon_Qin", "蒙德", 2, "03-14", ("琴团长", "jean")),
    "10000005": ("旅行者(空)", "Anemo", "UI_AvatarIcon_PlayerBoy", "蒙德", 1, "", ("空", "男主")),
    "10000006": ("丽莎", "Electro", "UI_AvatarIcon_Lisa", "蒙德", 3, "06-09", ("lisa",)),
    "10000007": ("旅行者(荧)", "Anemo", "UI_AvatarIcon_PlayerGirl", "蒙德", 1, "", ("荧", "女主")),
    "10000014": ("芭芭拉", "Hydro", "UI_AvatarIcon_Barbara", "蒙德", 1, "07-05", ("barbara",)),
    "10000015": ("凯亚", "Cryo", "UI_AvatarIcon_Kaeya", "蒙德", 3, "11-30", ("kaeya",)),
    "10000016": ("迪卢克", "Pyro", "UI_AvatarIcon_Diluc", "蒙德", 2, "04-30", ("卢姥爷", "diluc")),
    "10000020": ("雷泽", "Electro", "UI_AvatarIcon_Razor", "蒙德", 2, "09-09", ("razor",)),
    "10000021": ("安柏", "Pyro", "UI_AvatarIcon_Ambor", "蒙德", 1, "08-10", ("amber",)),
    "10000022": ("温迪", "Anemo", "UI_AvatarIcon_Venti", "蒙德", 3, "06-16", ("风神", "巴巴托斯", "venti")),
    "10000023": ("香菱", "Pyro", "UI_AvatarIcon_Xiangling", "璃月", 2, "11-02", ("锅巴", "xiangling")),
    "10000024": ("北斗", "Electro", "UI_AvatarIcon_Beidou", "璃月", 3, "02-14", ("beidou",)),
    "10000025": ("行秋", "Hydro", "UI_AvatarIcon_Xingqiu", "璃月", 3, "10-09", ("水神", "xingqiu")),
    "10000026": ("魈", "Anemo", "UI_AvatarIcon_Xiao", "璃月", 1, "04-17", ("降魔大圣", "xiao")),
    "10000027": ("凝光", "Geo", "UI_AvatarIcon_Ningguang", "璃月", 1, "08-26", ("ningguang",)),
    "10000029": ("可莉", "Pyro", "UI_AvatarIcon_Klee", "蒙德", 1, "07-27", ("klee",)),
    "10000030": ("钟离", "Geo", "UI_AvatarIcon_Zhongli", "璃月", 3, "12-31", ("岩王帝君", "岩神", "摩拉克斯", "zhongli")),
    "10000031": ("菲谢尔", "Electro", "UI_AvatarIcon_Fischl", "蒙德", 3, "05-27", ("皇女", "小艾咪", "fischl")),
    "10000032": ("班尼特", "Pyro", "UI_AvatarIcon_Bennett", "蒙德", 2, "02-29", ("点赞哥", "bennett")),
    "10000033": ("达达利亚", "Hydro", "UI_AvatarIcon_Tartaglia", "璃月", 1, "07-20", ("公子", "鸭鸭", "childe")),
    "10000034": ("诺艾尔", "Geo", "UI_AvatarIcon_Noel", "蒙德", 2, "03-21", ("女仆", "noelle")),
    "10000035": ("七七", "Cryo", "UI_AvatarIcon_Qiqi", "璃月", 1, "03-03", ("qiqi",)),
    "10000036": ("重云", "Cryo", "UI_AvatarIcon_Chongyun", "璃月", 2, "09-07", ("chongyun",)),
    "10000037": ("甘雨", "Cryo", "UI_AvatarIcon_Ganyu", "璃月", 2, "12-02", ("椰羊", "王小美", "ganyu")),
    "10000038": ("阿贝多", "Geo", "UI_AvatarIcon_Albedo", "蒙德", 3, "09-13", ("albedo",)),
    "10000039": ("迪奥娜", "Cryo", "UI_AvatarIcon_Diona", "蒙德", 1, "01-18", ("猫猫", "diona")),
    "10000041": ("莫娜", "Hydro", "UI_AvatarIcon_Mona", "蒙德", 2, "08-31", ("mona",)),
    "10000042": ("刻晴", "Electro", "UI_AvatarIcon_Keqing", "璃月", 1, "11-20", ("阿晴", "玉衡星", "keqing")),
    "10000043": ("砂糖", "Anemo", "UI_AvatarIcon_Sucrose", "蒙德", 1, "11-26", ("sucrose",)),
    "10000044": ("辛焱", "Pyro", "UI_AvatarIcon_Xinyan", "璃月", 3, "10-16", ("xinyan",)),
    "10000045": ("罗莎莉亚", "Cryo", "UI_AvatarIcon_Rosaria", "蒙德", 3, "01-24", ("修女", "rosaria")),
    "10000046": ("胡桃", "Pyro", "UI_AvatarIcon_Hutao", "璃月", 2, "07-15", ("堂主", "hutao")),
    "10000047": ("枫原万叶", "Anemo", "UI_AvatarIcon_Kazuha", "稻妻", 2, "10-29", ("万叶", "叶天帝", "kazuha")),
    "10000048": ("烟绯", "Pyro", "UI_AvatarIcon_Feiyan", "璃月", 3, "07-28", ("yanfei",)),
    "10000049": ("宵宫", "Pyro", "UI_AvatarIcon_Yoimiya", "稻妻", 1, "06-21", ("yoimiya",)),
    "10000050": ("托马", "Pyro", "UI_AvatarIcon_Tohma", "稻妻", 1, "01-09", ("thoma",)),
    "10000051": ("优菈", "Cryo", "UI_AvatarIcon_Eula", "蒙德", 2, "10-25", ("浪花骑士", "eula")),
    "10000052": ("雷电将军", "Electro", "UI_AvatarIcon_Shougun", "稻妻", 3, "06-26", ("雷神", "影", "将军", "raiden")),
    "10000053": ("早柚", "Anemo", "UI_AvatarIcon_Sayu", "稻妻", 3, "10-19", ("sayu",)),
    "10000054": ("珊瑚宫心海", "Hydro", "UI_AvatarIcon_Kokomi", "稻妻", 1, "02-22", ("心海", "kokomi")),
    "10000055": ("五郎", "Geo", "UI_AvatarIcon_Gorou", "稻妻", 3, "05-18", ("gorou",)),
    "10000056": ("九条裟罗", "Electro", "UI_AvatarIcon_Sara", "稻妻", 2, "07-14", ("九条", "sara")),
    "10000057": ("荒泷一斗", "Geo", "UI_AvatarIcon_Itto", "稻妻", 2, "06-01", ("一斗", "itto")),
    "10000058": ("八重神子", "Electro", "UI_AvatarIcon_Yae", "稻妻", 3, "06-27", ("神子", "狐狸", "yae")),
    "10000059": ("鹿野院平藏", "Anemo", "UI_AvatarIcon_Heizo", "稻妻", 1, "07-24", ("平藏", "heizou")),
    "10000060": ("夜兰", "Hydro", "UI_AvatarIcon_Yelan", "璃月", 1, "04-20", ("夜天后", "yelan")),
    "10000061": ("绮良良", "Dendro", "UI_AvatarIcon_Momoka", "稻妻", 1, "01-22", ("猫箱", "kirara")),
    "10000062": ("埃洛伊", "Cryo", "UI_AvatarIcon_Aloy", "蒙德", 1, "04-04", ("aloy",)),
    "10000063": ("申鹤", "Cryo", "UI_AvatarIcon_Shenhe", "璃月", 1, "03-10", ("小姨", "shenhe")),
    "10000064": ("云堇", "Geo", "UI_AvatarIcon_Yunjin", "璃月", 2, "05-21", ("yunjin",)),
    "10000065": ("久岐忍", "Electro", "UI_AvatarIcon_Shinobu", "稻妻", 2, "07-27", ("阿忍", "kuki", "shinobu")),
    "10000066": ("神里绫人", "Hydro", "UI_AvatarIcon_Ayato", "稻妻", 2, "03-26", ("绫人", "大舅哥", "ayato")),
    "10000067": ("柯莱", "Dendro", "UI_AvatarIcon_Collei", "须弥", 3, "05-08", ("collei",)),
    "10000068": ("多莉", "Electro", "UI_AvatarIcon_Dori", "须弥", 2, "12-21", ("dori",)),
    "10000069": ("提纳里", "Dendro", "UI_AvatarIcon_Tighnari", "须弥", 1, "12-29", ("小提", "tighnari")),
    "10000070": ("妮露", "Hydro", "UI_AvatarIcon_Nilou", "须弥", 3, "12-03", ("nilou",)),
    "10000071": ("赛诺", "Electro", "UI_AvatarIcon_Cyno", "须弥", 1, "06-23", ("cyno",)),
    "10000072": ("坎蒂丝", "Hydro", "UI_AvatarIcon_Candace", "须弥", 1, "05-03", ("candace",)),
    "10000073": ("纳西妲", "Dendro", "UI_AvatarIcon_Nahida", "须弥", 2, "10-27", ("草神", "小草神", "nahida")),
    "10000074": ("莱依拉", "Cryo", "UI_AvatarIcon_Layla", "须弥", 2, "12-19", ("layla",)),
    "10000075": ("流浪者", "Anemo", "UI_AvatarIcon_Wanderer", "须弥", 3, "01-03", ("散兵", "阿帽", "wanderer")),
    "10000076": ("珐露珊", "Anemo", "UI_AvatarIcon_Faruzan", "须弥", 1, "08-20", ("前辈", "faruzan")),
    "10000077": ("瑶瑶", "Dendro", "UI_AvatarIcon_Yaoyao", "璃月", 2, "03-06", ("yaoyao",)),
    "10000078": ("艾尔海森", "Dendro", "UI_AvatarIcon_Alhatham", "须弥", 2, "02-11", ("海哥", "alhaitham")),
    "10000079": ("迪希雅", "Pyro", "UI_AvatarIcon_Dehya", "须弥", 3, "04-07", ("dehya",)),
    "10000080": ("米卡", "Cryo", "UI_AvatarIcon_Mika", "蒙德", 3, "08-11", ("mika",)),
    "10000081": ("卡维", "Dendro", "UI_AvatarIcon_Kaveh", "须弥", 2, "07-09", ("kaveh",)),
    "10000082": ("白术", "Dendro", "UI_AvatarIcon_Baizhuer", "璃月", 3, "04-25", ("baizhu",)),
    "10000083": ("琳妮特", "Anemo", "UI_AvatarIcon_Linette", "枫丹", 3, "02-02", ("lynette",)),
    "10000084": ("林尼", "Pyro", "UI_AvatarIcon_Liney", "枫丹", 1, "02-02", ("lyney",)),
    "10000085": ("菲米尼", "Cryo", "UI_AvatarIcon_Freminet", "枫丹", 2, "09-24", ("freminet",)),
    "10000086": ("莱欧斯利", "Cryo", "UI_AvatarIcon_Wriothesley", "枫丹", 3, "11-23", ("典狱长", "wriothesley")),
    "10000087": ("那维莱特", "Hydro", "UI_AvatarIcon_Neuvillette", "枫丹", 1, "12-18", ("龙王", "水龙王", "那维", "neuvillette")),
    "10000088": ("夏洛蒂", "Cryo", "UI_AvatarIcon_Charlotte", "枫丹", 2, "04-10", ("charlotte",)),
    "10000089": ("芙宁娜", "Hydro", "UI_AvatarIcon_Furina", "枫丹", 2, "10-13", ("芙芙", "水神", "furina")),
    "10000090": ("夏沃蕾", "Pyro", "UI_AvatarIcon_Chevreuse", "枫丹", 3, "01-10", ("chevreuse",)),
    "10000091": ("娜维娅", "Geo", "UI_AvatarIcon_Navia", "枫丹", 1, "08-16", ("大小姐", "navia")),
    "10000092": ("嘉明", "Pyro", "UI_AvatarIcon_Gaming", "璃月", 1, "12-22", ("gaming",)),
    "10000093": ("闲云", "Anemo", "UI_AvatarIcon_Liuyun", "璃月", 3, "04-11", ("留云", "仙鹤", "xianyun")),
    "10000094": ("千织", "Geo", "UI_AvatarIcon_Chiori", "稻妻", 3, "08-17", ("chiori",)),
    "10000095": ("希格雯", "Hydro", "UI_AvatarIcon_Sigewinne", "枫丹", 1, "03-30", ("护士长", "sigewinne")),
    "10000096": ("阿蕾奇诺", "Pyro", "UI_AvatarIcon_Arlecchino", "枫丹", 3, "08-22", ("仆人", "父亲", "arlecchino")),
    "10000097": ("赛索斯", "Electro", "UI_AvatarIcon_Sethos", "须弥", 3, "05-31", ("sethos",)),
    "10000098": ("克洛琳德", "Electro", "UI_AvatarIcon_Clorinde", "枫丹", 2, "09-20", ("决斗代理人", "clorinde")),
    "10000099": ("艾梅莉埃", "Dendro", "UI_AvatarIcon_Emilie", "枫丹", 3, "09-22", ("调香师", "emilie")),
    "10000100": ("卡齐娜", "Geo", "UI_AvatarIcon_Kachina", "纳塔", 3, "04-22", ("kachina",)),
    "10000101": ("基尼奇", "Dendro", "UI_AvatarIcon_Kinich", "纳塔", 2, "11-11", ("kinich",)),
    "10000102": ("玛拉妮", "Hydro", "UI_AvatarIcon_Mualani", "纳塔", 1, "08-03", ("mualani",)),
    "10000103": ("希诺宁", "Geo", "UI_AvatarIcon_Xilonen", "纳塔", 2, "03-13", ("豹女", "xilonen")),
    "10000104": ("恰斯卡", "Anemo", "UI_AvatarIcon_Chasca", "纳塔", 3, "12-10", ("chasca",)),
    "10000105": ("欧洛伦", "Electro", "UI_AvatarIcon_Olorun", "纳塔", 2, "10-14", ("ororon",)),
    "10000106": ("玛薇卡", "Pyro", "UI_AvatarIcon_Mavuika", "纳塔", 1, "08-28", ("火神", "mavuika")),
    "10000107": ("茜特菈莉", "Cryo", "UI_AvatarIcon_Citlali", "纳塔", 2, "01-20", ("奶奶", "黑曜石奶奶", "citlali")),
    "10000108": ("蓝砚", "Anemo", "UI_AvatarIcon_Lanyan", "璃月", 2, "01-06", ("lanyan",)),
    "10000109": ("梦见月瑞希", "Anemo", "UI_AvatarIcon_Mizuki", "稻妻", 1, "03-16", ("瑞希", "mizuki")),
    "10000110": ("伊安珊", "Electro", "UI_AvatarIcon_Iansan", "纳塔", 1, "08-08", ("iansan",)),
    "10000111": ("瓦雷莎", "Electro", "UI_AvatarIcon_Varesa", "纳塔", 3, "11-15", ("varesa",)),
    "10000112": ("爱可菲", "Cryo", "UI_AvatarIcon_Escoffier", "枫丹", 2, "06-08", ("大厨", "escoffier")),
    "10000113": ("伊法", "Anemo", "UI_AvatarIcon_Ifa", "纳塔", 3, "03-23", ("ifa",)),
    "10000114": ("丝柯克", "Cryo", "UI_AvatarIcon_Skirk", "纳塔", 1, "11-05", ("师傅", "skirk")),
    "10000115": ("塔利雅", "Hydro", "UI_AvatarIcon_Dahlia", "蒙德", 3, "05-25", ("dahlia",)),
    "10000116": ("伊涅芙", "Electro", "UI_AvatarIcon_Ineffa", "纳塔", 3, "", ("ineffa",)),
    "10000119": ("菈乌玛", "Dendro", "UI_AvatarIcon_Lauma", "挪德卡莱", 1, "", ("lauma",)),
    "10000120": ("菲林斯", "Electro", "UI_AvatarIcon_Flins", "挪德卡莱", 3, "", ("flins",)),
    "10000121": ("爱诺", "Hydro", "UI_AvatarIcon_Aino", "挪德卡莱", 2, "", ("aino",)),
    "10000122": ("奈芙尔", "Dendro", "UI_AvatarIcon_Nefer", "挪德卡莱", 2, "", ("nefer",)),
    "10000125": ("少女", "Hydro", "UI_AvatarIcon_Columbina", "挪德卡莱", 1, "", ("哥伦比娅", "columbina")),
    "10000126": ("兹白", "Geo", "UI_AvatarIcon_Zibai", "璃月", 3, "", ("zibai",)),
    "10000127": ("叶洛亚", "Geo", "UI_AvatarIcon_Illuga", "挪德卡莱", 2, "", ("illuga",)),
    "10000128": ("法尔伽", "Anemo", "UI_AvatarIcon_Varka", "蒙德", 1, "", ("大团长", "varka")),
    "10000130": ("莉奈娅", "Geo", "UI_AvatarIcon_Linnea", "挪德卡莱", 3, "", ("linnea",)),
    "10000131": ("尼可", "Pyro", "UI_AvatarIcon_Nicole", "挪德卡莱", 2, "", ("nicole",)),
    "10000133": ("桑多涅", "Cryo", "UI_AvatarIcon_MarionetteNew", "挪德卡莱", 3, "", ("木偶", "sandrone")),
    "10000136": ("米提亚", "Electro", "UI_AvatarIcon_Mitya", "至冬", 1, "", ("mitia", "mitya")),
    "10000149": ("安娜丝塔夏", "Cryo", "UI_AvatarIcon_Anastasya", "至冬", 1, "", ("冰神", "安娜斯塔夏", "anastasya", "anastasia")),
}

# Playable 6.x/7.x characters not yet covered by the built-in damage-model registry.
# Kept separate from _RAW_GENSHIN_META so the talent calendar (天赋书轮换) covers them
# without breaking the "every metadata character has a dedicated damage spec" invariant.
# Tuple format: (name, element, icon_key, region, talent_day)
_EXTRA_TALENT_ROSTER: dict[str, tuple[str, str, str, str, int]] = {
    "10000123": ("杜林", "Pyro", "UI_AvatarIcon_Durin", "蒙德", 3),
    "10000124": ("雅珂达", "Anemo", "UI_AvatarIcon_Jahoda", "挪德卡莱", 3),
    "10000129": ("洛恩", "Cryo", "UI_AvatarIcon_Lohen", "蒙德", 2),
    "10000132": ("布伦妮", "Anemo", "UI_AvatarIcon_Prune", "蒙德", 2),
    "10000137": ("瓦列里", "Electro", "UI_AvatarIcon_Valeriy", "至冬", 3),
    "10000140": ("沃雅妮莎", "Hydro", "UI_AvatarIcon_Vodyanitsa", "至冬", 2),
    "10000143": ("薇斯纳", "Anemo", "UI_AvatarIcon_Vesna", "至冬", 3),
    "10000147": ("达妮卡", "Electro", "UI_AvatarIcon_Danica", "至冬", 3),
    "10000148": ("阿罗夏", "Electro", "UI_AvatarIcon_Alyosha", "至冬", 2),
    "10000150": ("奥黛塔", "Cryo", "UI_AvatarIcon_Odette", "至冬", 1),
}


class GameMetadataStore:
    """Provides Genshin/HSR character & localization metadata with optional online sync."""

    YATTA_WEAPON_URL = "https://gi.yatta.moe/api/v2/chs/weapon"
    YATTA_RELIQUARY_URL = "https://gi.yatta.moe/api/v2/chs/reliquary"
    HAKUSH_WEAPON_URL = "https://api.hakush.in/gi/data/weapon.json"
    HAKUSH_ARTIFACT_URL = "https://api.hakush.in/gi/data/artifact.json"
    ENKA_CHAR_URLS = (
        "https://raw.githubusercontent.com/EnkaNetwork/API-docs/master/store/gi/avatars.json",
        "https://ghfast.top/https://raw.githubusercontent.com/EnkaNetwork/API-docs/master/store/gi/avatars.json",
    )
    ENKA_LOC_URLS = (
        "https://raw.githubusercontent.com/EnkaNetwork/API-docs/master/store/gi/locs.json",
        "https://ghfast.top/https://raw.githubusercontent.com/EnkaNetwork/API-docs/master/store/gi/locs.json",
    )
    CACHE_TTL_SECONDS = 86400.0
    MISS_SYNC_COOLDOWN_SECONDS = 600.0

    def __init__(self, meta_dir: str | Path = "./data/meta") -> None:
        self.meta_dir = Path(meta_dir)
        self.characters: dict[str, CharacterMeta] = {}
        self.loc_zh: dict[str, str] = {}
        self.weapons_by_id: dict[str, tuple[str, int]] = {}
        self.weapons_by_icon: dict[str, tuple[str, int]] = {}
        self.artifacts_by_id: dict[str, str] = {}
        self._last_sync: float = 0.0
        self._last_equip_sync: float = 0.0
        self._last_miss_sync: float = 0.0
        self._equip_sync_lock: asyncio.Lock | None = None
        self._bg_sync_task: asyncio.Task[bool] | None = None
        self._load_builtin()
        self._load_disk_cache()

    def _load_builtin(self) -> None:
        for cid, (name, element, icon, region, tday, bday, aliases) in _RAW_GENSHIN_META.items():
            splash = icon.replace("UI_AvatarIcon_", "UI_Gacha_AvatarImg_") if icon else ""
            skill_icons, const_icons = _POPULAR_SKILL_CONST_ICONS.get(cid, ([], []))
            self.characters[cid] = CharacterMeta(
                id=cid,
                name=name,
                element=element,
                rarity=4 if cid in FOUR_STAR_CHAR_IDS else 5,
                icon=icon,
                splash=splash,
                region=region,
                talent_day=tday,
                birthday=bday,
                aliases=list(aliases),
                const_icons=list(const_icons),
                skill_icons=list(skill_icons),
            )
        if _BUNDLED_EQUIP_BASELINE.is_file():
            try:
                loaded = json.loads(_BUNDLED_EQUIP_BASELINE.read_text(encoding="utf-8"))
                self._merge_equip_payload(loaded)
            except Exception as exc:
                logger.warning("Failed to load bundled equip baseline %s: %s", _BUNDLED_EQUIP_BASELINE, exc)

    def _merge_equip_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        for wid, entry in (payload.get("weapons_by_id") or {}).items():
            if isinstance(entry, (list, tuple)) and entry and str(entry[0]).strip():
                rank = int(entry[1]) if len(entry) > 1 and entry[1] else 4
                self.weapons_by_id[str(wid)] = (str(entry[0]).strip(), rank)
        for icon, entry in (payload.get("weapons_by_icon") or {}).items():
            if isinstance(entry, (list, tuple)) and entry and str(entry[0]).strip():
                stem = str(icon).replace("UI_EquipIcon_", "").strip()
                rank = int(entry[1]) if len(entry) > 1 and entry[1] else 4
                if stem:
                    self.weapons_by_icon[stem] = (str(entry[0]).strip(), rank)
        for aid, name in (payload.get("artifacts_by_id") or {}).items():
            txt = str(name or "").strip()
            if txt:
                self.artifacts_by_id[str(aid)] = txt

    def _load_disk_cache(self) -> None:
        equip_file = self.meta_dir / "genshin_equip_zh.json"
        if equip_file.is_file():
            try:
                loaded = json.loads(equip_file.read_text(encoding="utf-8"))
                self._merge_equip_payload(loaded)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", equip_file, exc)

        loc_file = self.meta_dir / "enka_loc_zh.json"
        if loc_file.is_file():
            try:
                loaded = json.loads(loc_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.loc_zh.update({str(k): str(v) for k, v in loaded.items()})
            except Exception as exc:
                logger.warning("Failed to load %s: %s", loc_file, exc)

        chars_file = self.meta_dir / "enka_characters.json"
        if chars_file.is_file():
            try:
                loaded = json.loads(chars_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._merge_enka_characters(loaded)
            except Exception as exc:
                logger.warning("Failed to load %s: %s", chars_file, exc)

    def _is_file_fresh(self, path: Path, ttl: float | None = None) -> bool:
        if not path.is_file():
            return False
        limit = self.CACHE_TTL_SECONDS if ttl is None else ttl
        try:
            age = time.time() - path.stat().st_mtime
            return 0.0 <= age < limit
        except OSError:
            return False

    def is_equip_cache_stale(self) -> bool:
        return not self._is_file_fresh(self.meta_dir / "genshin_equip_zh.json")

    def is_enka_char_cache_stale(self) -> bool:
        chars_file = self.meta_dir / "enka_characters.json"
        if not self._is_file_fresh(chars_file):
            return True
        try:
            # Legacy store/characters.json (~68KB) lacks 5.x/6.x avatars; gi/avatars.json is ~360KB+
            return chars_file.stat().st_size < 120_000
        except OSError:
            return True

    @staticmethod
    def _normalize_enka_icon(raw: Any) -> str:
        text = str(raw or "").strip()
        if not text:
            return ""
        if text.startswith("/ui/"):
            text = text[4:]
        elif text.startswith("ui/"):
            text = text[3:]
        for ext in (".png", ".webp", ".jpg", ".jpeg"):
            if text.lower().endswith(ext):
                text = text[: -len(ext)]
                break
        return text

    def _merge_enka_characters(self, raw_chars: dict[str, Any]) -> None:
        elem_map = {
            "Fire": "Pyro",
            "Water": "Hydro",
            "Wind": "Anemo",
            "Electric": "Electro",
            "Grass": "Dendro",
            "Ice": "Cryo",
            "Rock": "Geo",
        }
        for raw_id, entry in raw_chars.items():
            if not isinstance(entry, dict):
                continue
            cid = str(raw_id).split("-")[0]
            side_icon = self._normalize_enka_icon(entry.get("SideIconName"))
            icon = side_icon.replace("UI_AvatarIcon_Side_", "UI_AvatarIcon_") if side_icon else ""
            elem = elem_map.get(str(entry.get("Element") or ""), "Default")
            name_hash = str(entry.get("NameTextMapHash") or "")
            loc_name = self.loc_zh.get(name_hash, "")
            raw_consts = [
                norm
                for c in (entry.get("Consts") or [])
                if (norm := self._normalize_enka_icon(c))
            ]
            raw_skills_map = entry.get("Skills") or {}
            skill_order = [str(sid) for sid in (entry.get("SkillOrder") or [])]
            raw_proud_map = {str(k): str(v) for k, v in (entry.get("ProudMap") or {}).items()}
            raw_skill_icons = [
                norm
                for sid in skill_order[:3]
                if sid in raw_skills_map
                and (norm := self._normalize_enka_icon(raw_skills_map.get(sid)))
            ]
            quality = str(entry.get("QualityType") or "")
            rarity = 4 if "PURPLE" in quality else (5 if "ORANGE" in quality else (4 if cid in FOUR_STAR_CHAR_IDS else 5))

            existing = self.characters.get(cid)
            if existing is not None:
                if not existing.icon and icon:
                    existing.icon = icon
                    existing.splash = icon.replace("UI_AvatarIcon_", "UI_Gacha_AvatarImg_")
                if existing.element == "Default" and elem != "Default":
                    existing.element = elem
                if raw_consts:
                    existing.const_icons = raw_consts[:6]
                if raw_skill_icons:
                    existing.skill_icons = raw_skill_icons[:3]
                if skill_order:
                    existing.skill_order = skill_order[:3]
                if raw_proud_map:
                    existing.proud_map = raw_proud_map
            else:
                self.characters[cid] = CharacterMeta(
                    id=cid,
                    name=loc_name or f"角色#{cid[-3:]}",
                    element=elem,
                    rarity=rarity,
                    icon=icon,
                    splash=icon.replace("UI_AvatarIcon_", "UI_Gacha_AvatarImg_") if icon else "",
                    const_icons=raw_consts[:6],
                    skill_icons=raw_skill_icons[:3],
                    skill_order=skill_order[:3],
                    proud_map=raw_proud_map,
                )

    @staticmethod
    def _parse_yatta_weapons(payload: Any) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        by_id: dict[str, list[Any]] = {}
        by_icon: dict[str, list[Any]] = {}
        items = (payload.get("data") or {}).get("items") if isinstance(payload, dict) else None
        if not isinstance(items, dict):
            return by_id, by_icon
        for wid, entry in items.items():
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if not name:
                continue
            rank = int(entry.get("rank") or 4)
            icon = str(entry.get("icon") or "").replace("UI_EquipIcon_", "").strip()
            by_id[str(wid)] = [name, rank]
            if icon:
                by_icon[icon] = [name, rank]
        return by_id, by_icon

    @staticmethod
    def _parse_hakush_weapons(payload: Any) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
        by_id: dict[str, list[Any]] = {}
        by_icon: dict[str, list[Any]] = {}
        if not isinstance(payload, dict):
            return by_id, by_icon
        for wid, entry in payload.items():
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("CHS") or entry.get("name") or "").strip()
            if not name:
                continue
            rank = int(entry.get("rank") or 4)
            icon = str(entry.get("icon") or "").replace("UI_EquipIcon_", "").strip()
            by_id[str(wid)] = [name, rank]
            if icon:
                by_icon[icon] = [name, rank]
        return by_id, by_icon

    @staticmethod
    def _parse_yatta_artifacts(payload: Any) -> dict[str, str]:
        by_id: dict[str, str] = {}
        items = (payload.get("data") or {}).get("items") if isinstance(payload, dict) else None
        if not isinstance(items, dict):
            return by_id
        for aid, entry in items.items():
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or "").strip()
            if name:
                by_id[str(aid)] = name
        return by_id

    @staticmethod
    def _parse_hakush_artifacts(payload: Any) -> dict[str, str]:
        by_id: dict[str, str] = {}
        if not isinstance(payload, dict):
            return by_id
        for aid, entry in payload.items():
            if not isinstance(entry, dict):
                continue
            set_info = entry.get("set") or {}
            name = str(set_info.get("CHS") or "").strip() if isinstance(set_info, dict) else ""
            if not name:
                name = str(entry.get("CHS") or entry.get("name") or "").strip()
            if name:
                by_id[str(aid)] = name
        return by_id

    @staticmethod
    def _write_json_atomic(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)

    async def sync_equip_metadata(
        self,
        *,
        force: bool = False,
        timeout: float = 10.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> bool:
        """Lightweight Chinese-only weapon & artifact sync (Yatta + Hakush, 24h disk TTL)."""
        equip_file = self.meta_dir / "genshin_equip_zh.json"
        if not force and self._is_file_fresh(equip_file):
            return False

        if self._equip_sync_lock is None:
            self._equip_sync_lock = asyncio.Lock()

        async with self._equip_sync_lock:
            if not force and self._is_file_fresh(equip_file):
                return False

            owned = http_client is None
            client = http_client or httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=True,
                headers={"User-Agent": "GGMate-Meta-Sync/1.0"},
            )
            new_w_id: dict[str, list[Any]] = {}
            new_w_icon: dict[str, list[Any]] = {}
            new_a_id: dict[str, str] = {}
            try:
                # 1. Primary: Project Amber / Yatta (~50KB total, fast & stable)
                try:
                    resp = await client.get(self.YATTA_WEAPON_URL)
                    if resp.status_code == 200:
                        w_id, w_icon = self._parse_yatta_weapons(resp.json())
                        new_w_id.update(w_id)
                        new_w_icon.update(w_icon)
                except Exception as exc:
                    logger.debug("Yatta weapon sync failed: %s", exc)

                try:
                    resp = await client.get(self.YATTA_RELIQUARY_URL)
                    if resp.status_code == 200:
                        new_a_id.update(self._parse_yatta_artifacts(resp.json()))
                except Exception as exc:
                    logger.debug("Yatta reliquary sync failed: %s", exc)

                # 2. Secondary: Hakush.in (supplements newest patch items)
                try:
                    resp = await client.get(self.HAKUSH_WEAPON_URL)
                    if resp.status_code == 200:
                        w_id, w_icon = self._parse_hakush_weapons(resp.json())
                        for k, v in w_id.items():
                            new_w_id.setdefault(k, v)
                        for k, v in w_icon.items():
                            new_w_icon.setdefault(k, v)
                except Exception as exc:
                    logger.debug("Hakush weapon sync failed: %s", exc)

                try:
                    resp = await client.get(self.HAKUSH_ARTIFACT_URL)
                    if resp.status_code == 200:
                        for k, v in self._parse_hakush_artifacts(resp.json()).items():
                            new_a_id.setdefault(k, v)
                except Exception as exc:
                    logger.debug("Hakush artifact sync failed: %s", exc)
            finally:
                if owned:
                    await client.aclose()

            self._last_equip_sync = time.monotonic()
            if not new_w_id and not new_w_icon and not new_a_id:
                return False

            payload = {
                "weapons_by_id": new_w_id,
                "weapons_by_icon": new_w_icon,
                "artifacts_by_id": new_a_id,
            }
            self._merge_equip_payload(payload)
            try:
                self._write_json_atomic(equip_file, payload)
            except Exception as exc:
                logger.warning("Failed to persist %s: %s", equip_file, exc)
            return True

    def trigger_background_equip_sync(self, *, reason: str = "stale") -> bool:
        """Schedule a non-blocking debounced equip & Enka character metadata refresh."""
        now = time.monotonic()
        if reason == "miss":
            if (now - self._last_miss_sync) < self.MISS_SYNC_COOLDOWN_SECONDS:
                return False
            self._last_miss_sync = now
        elif not self.is_equip_cache_stale() and not self.is_enka_char_cache_stale():
            return False

        if self._bg_sync_task is not None and not self._bg_sync_task.done():
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False

        async def _runner() -> bool:
            try:
                return await self.sync_enka_metadata(force=(reason == "miss"), timeout=15.0)
            except Exception as exc:
                logger.debug("Background metadata sync failed: %s", exc)
                return False

        self._bg_sync_task = loop.create_task(_runner())
        return True

    async def sync_enka_metadata(
        self,
        *,
        force: bool = False,
        timeout: float = 20.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> bool:
        """Best-effort sync of lightweight equip metadata + Enka characters/loc (24h disk TTL)."""
        equip_updated = await self.sync_equip_metadata(
            force=force,
            timeout=min(timeout, 10.0),
            http_client=http_client,
        )
        loc_file = self.meta_dir / "enka_loc_zh.json"
        need_loc = force or not (self._is_file_fresh(loc_file) and self.loc_zh)
        need_chars = force or self.is_enka_char_cache_stale()
        now = time.monotonic()
        if not need_loc and not need_chars:
            return equip_updated

        self.meta_dir.mkdir(parents=True, exist_ok=True)
        owned = http_client is None
        client = http_client or httpx.AsyncClient(timeout=timeout, follow_redirects=True)
        updated = equip_updated
        try:
            if need_loc:
                for url in self.ENKA_LOC_URLS:
                    try:
                        resp = await client.get(url)
                        if resp.status_code == 200:
                            data = resp.json()
                            zh = data.get("zh-cn") or data.get("chs") or {}
                            if isinstance(zh, dict) and zh:
                                self.loc_zh = {str(k): str(v) for k, v in zh.items()}
                                self._write_json_atomic(loc_file, self.loc_zh)
                                updated = True
                                break
                    except Exception as exc:
                        logger.debug("Enka loc sync from %s failed: %s", url, exc)
                        continue

            if need_chars:
                for url in self.ENKA_CHAR_URLS:
                    try:
                        resp = await client.get(url)
                        if resp.status_code == 200:
                            data = resp.json()
                            if isinstance(data, dict) and data:
                                self._write_json_atomic(self.meta_dir / "enka_characters.json", data)
                                self._merge_enka_characters(data)
                                updated = True
                                break
                    except Exception as exc:
                        logger.debug("Enka characters sync from %s failed: %s", url, exc)
                        continue
        finally:
            if owned:
                await client.aclose()

        self._last_sync = now
        return updated

    def get_character(self, avatar_id: str) -> CharacterMeta | None:
        return self.characters.get(str(avatar_id))

    def get_loc_text(self, text_hash: str | int | None, fallback: str = "") -> str:
        if text_hash is None:
            return fallback
        return self.loc_zh.get(str(text_hash), fallback)

    def resolve_weapon_meta(
        self,
        icon: str,
        text_hash: str | int | None = None,
        item_id: str | int | None = None,
    ) -> tuple[str, int, str]:
        """Return (cn_name, rarity, short_effect) for a weapon via multi-level lookup."""
        stem = str(icon or "").replace("UI_EquipIcon_", "").strip()
        hardcoded = WEAPON_META_BY_ICON.get(stem)
        short_eff = hardcoded[2] if hardcoded is not None else ""

        # 1. item_id -> synced / bundled equip table
        if item_id is not None and str(item_id) in self.weapons_by_id:
            cn_name, rarity = self.weapons_by_id[str(item_id)]
            return (cn_name, rarity, short_eff)

        # 2. icon stem -> synced / bundled equip table (also heals legacy caches without item_id)
        if stem and stem in self.weapons_by_icon:
            cn_name, rarity = self.weapons_by_icon[stem]
            return (cn_name, rarity, short_eff)

        # 3. Enka loc.json hash
        loc_name = self.get_loc_text(text_hash, "")
        if loc_name:
            rarity = hardcoded[1] if hardcoded is not None else 4
            return (loc_name, rarity, short_eff)

        # 4. Legacy hardcoded table (keeps custom effects & popular entries)
        if hardcoded is not None:
            return hardcoded

        # 5. Unknown future weapon: return Chinese type fallback (never leak raw English stem)
        return (_weapon_type_fallback(stem), 4, "")

    def resolve_artifact_set(self, icon: str, set_hash: str | int | None = None) -> tuple[str, str]:
        """Return (set_cn_name, set_effect_summary) for a relic icon/hash."""
        parts = str(icon or "").split("_")
        set_id = parts[2] if len(parts) >= 3 else ""
        hardcoded = ARTIFACT_SET_BY_ID.get(set_id)
        set_eff = hardcoded[1] if hardcoded is not None else ""

        # 1. set_id -> synced / bundled equip table
        if set_id and set_id in self.artifacts_by_id:
            return (self.artifacts_by_id[set_id], set_eff)

        # 2. Enka loc.json hash
        loc_set = self.get_loc_text(set_hash, "")
        if loc_set:
            return (loc_set, set_eff)

        # 3. Legacy hardcoded table
        if hardcoded is not None:
            return hardcoded

        return ("", "")

    def resolve_character_name(self, query: str) -> CharacterMeta | None:
        """Resolve a user-typed character name or alias to CharacterMeta."""
        q = query.strip().lower()
        if not q:
            return None
        for meta in self.characters.values():
            if q == meta.name.lower() or q == meta.id:
                return meta
            if any(q == a.lower() for a in meta.aliases):
                return meta
        for meta in self.characters.values():
            if q in meta.name.lower() or any(q in a.lower() for a in meta.aliases):
                return meta
        return None

    def get_characters_for_talent_weekday(self, weekday: int) -> list[dict[str, Any]]:
        """Return characters grouped by region + talent book for Python weekday (0=Mon..6=Sun)."""
        day_groups = (1, 2, 3) if weekday == 6 else ((weekday % 3) + 1,)
        extra_chars = [
            CharacterMeta(
                id=cid,
                name=name,
                element=element,
                rarity=4 if cid in FOUR_STAR_CHAR_IDS else 5,
                icon=icon,
                region=region,
                talent_day=tday,
            )
            for cid, (name, element, icon, region, tday) in _EXTRA_TALENT_ROSTER.items()
            if cid not in _RAW_GENSHIN_META
        ]
        roster = list(self.characters.values()) + extra_chars

        grouped: list[dict[str, Any]] = []
        for region, books in TALENT_BOOKS.items():
            for dg in day_groups:
                book_name = books[dg]
                chars = [
                    c
                    for c in roster
                    if c.region == region and c.talent_day == dg
                ]
                if chars:
                    grouped.append(
                        {
                            "region": region,
                            "book": book_name,
                            "characters": chars,
                        }
                    )
        return grouped

    def get_birthdays_in_dates(self, mm_dd_list: list[str]) -> dict[str, list[CharacterMeta]]:
        result: dict[str, list[CharacterMeta]] = {d: [] for d in mm_dd_list}
        target_set = set(mm_dd_list)
        for meta in self.characters.values():
            if meta.birthday in target_set:
                result[meta.birthday].append(meta)
        return result


def heal_character_equipment(
    char: dict[str, Any],
    meta_store: GameMetadataStore,
    *,
    game: str = "genshin",
) -> dict[str, Any]:
    """Return a character dict with legacy/unresolved weapon & artifact set names healed."""
    if game != "genshin" or not isinstance(char, dict):
        return char

    healed = dict(char)

    # 1. Heal weapon name / effect
    weapon = char.get("weapon")
    if isinstance(weapon, dict) and (
        weapon.get("icon") or weapon.get("item_id") or weapon.get("name_hash")
    ):
        w_icon = str(weapon.get("icon") or "")
        w_name = str(weapon.get("name") or "")
        w_eff = str(weapon.get("effect_summary") or "")
        w_hash = weapon.get("name_hash")
        w_item_id = weapon.get("item_id")
        if is_unresolved_weapon_name(w_name) or not w_eff:
            resolved_name, resolved_rarity, resolved_eff = meta_store.resolve_weapon_meta(
                w_icon, w_hash, w_item_id
            )
            w_copy = dict(weapon)
            if is_unresolved_weapon_name(w_name) and resolved_name:
                w_copy["name"] = resolved_name
            if not w_copy.get("rarity") and resolved_rarity:
                w_copy["rarity"] = resolved_rarity
            if not w_eff and resolved_eff:
                w_copy["effect_summary"] = resolved_eff
            healed["weapon"] = w_copy

    # 2. Heal artifact set names & rebuild missing set_bonuses / set_bonuses_detail
    raw_arts = char.get("artifacts")
    if isinstance(raw_arts, list) and raw_arts:
        set_counter: Counter[str] = Counter()
        set_icons: dict[str, str] = {}
        set_effects: dict[str, str] = {}
        arts_changed = False
        new_arts: list[dict[str, Any]] = []

        for art in raw_arts:
            if not isinstance(art, dict):
                new_arts.append(art)
                continue
            a_icon = str(art.get("icon") or "")
            a_set = str(art.get("set_name") or "").strip()
            a_hash = art.get("set_name_hash")
            set_eff = ""
            if not a_set and (a_icon or a_hash is not None):
                resolved_set, resolved_eff = meta_store.resolve_artifact_set(a_icon, a_hash)
                if resolved_set:
                    a_set = resolved_set
                    set_eff = resolved_eff
                    art = dict(art)
                    art["set_name"] = a_set
                    arts_changed = True
            elif a_set and a_icon:
                _, set_eff = meta_store.resolve_artifact_set(a_icon, a_hash)

            if a_set:
                set_counter[a_set] += 1
                if a_set not in set_icons and a_icon:
                    set_icons[a_set] = a_icon
                if set_eff:
                    set_effects[a_set] = set_eff
            new_arts.append(art)

        if arts_changed:
            healed["artifacts"] = new_arts

        has_bonuses = bool(char.get("set_bonuses")) and bool(char.get("set_bonuses_detail"))
        if (arts_changed or not has_bonuses) and any(cnt >= 2 for cnt in set_counter.values()):
            healed["set_bonuses"] = [
                f"{sname}({cnt}件)"
                for sname, cnt in set_counter.most_common()
                if cnt >= 2
            ]
            healed["set_bonuses_detail"] = [
                {
                    "name": sname,
                    "count": cnt,
                    "icon": set_icons.get(sname, ""),
                    "effect": set_effects.get(sname, ""),
                }
                for sname, cnt in set_counter.most_common()
                if cnt >= 2
            ]

    return healed


_DEFAULT_META_STORE: GameMetadataStore | None = None


def get_metadata_store(meta_dir: str | Path = "./data/meta") -> GameMetadataStore:
    global _DEFAULT_META_STORE
    if _DEFAULT_META_STORE is None:
        _DEFAULT_META_STORE = GameMetadataStore(meta_dir=meta_dir)
    return _DEFAULT_META_STORE
