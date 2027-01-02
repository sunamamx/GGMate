"""HoYoverse Query Plugin (Genshin Impact & Honkai: Star Rail).

Strictly Apache-2.0 compatible:
- Genshin public showcase: direct httpx client for Enka.Network JSON API (+ configurable mirrors)
- HSR public showcase: direct httpx Mihomo JSON API
- Cookie-bound real-time notes: genshin.py (MIT) with automatic CN/OS region detection
- High-readability PNG cards via CardRenderer (Jinja2 + Playwright) with clean plain-text fallback
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from ggmate.core.events import MediaSegment, MessageEvent, OutboundMessage, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command, tool
from ggmate.core.storage import AccountStore, PanelCacheStore, detect_region_from_uid
from ggmate.plugins.hoyo_query.cards import (
    render_artifact_detail_card,
    render_calendar_card,
    render_character_detail_card,
    render_panel_list_card,
    render_realtime_note_card,
)
from ggmate.plugins.hoyo_query.metadata import (
    C3_TALENT_SLOT,
    DMG_PROP_TO_ELEMENT,
    ELEMENT_CN,
    EQUIP_SLOT_ORDER,
    PROP_META,
    GameMetadataStore,
    get_metadata_store,
    heal_character_equipment,
    is_unresolved_weapon_name,
)
from ggmate.plugins.hoyo_query.scoring import score_character_artifacts
from ggmate.render.engine import CardRenderer

logger = logging.getLogger(__name__)

# Backward-compatible map (now superseded by GameMetadataStore with 110+ characters + Enka sync)
DEFAULT_GENSHIN_CHARACTER_MAP: dict[str, str] = {
    "10000002": "神里绫华",
    "10000022": "温迪",
    "10000030": "钟离",
    "10000046": "胡桃",
    "10000052": "雷电将军",
    "10000060": "夜兰",
    "10000073": "纳西妲",
    "10000087": "那维莱特",
    "10000089": "芙宁娜",
    "10000096": "阿蕾奇诺",
    "10000106": "玛薇卡",
}


class PlayerPanelInput(BaseModel):
    uid: str = Field(default="", description="Player UID (leave empty to use bound UID)")
    game: Literal["genshin", "hsr"] = Field(default="genshin", description="Target game")
    character: str = Field(
        default="",
        description="Optional character name or alias to inspect a detailed build card",
    )


class RealtimeNoteInput(BaseModel):
    game: Literal["genshin", "hsr"] = Field(default="genshin", description="Target game")


class CalendarInput(BaseModel):
    game: Literal["genshin"] = Field(default="genshin", description="Target game")


class EnkaGenshinClient:
    """Lightweight Apache-2.0 httpx client for Enka.Network Genshin UID showcase with mirror fallback."""

    def __init__(
        self,
        base_url: str = "https://enka.network",
        fallback_urls: list[str] | None = None,
        cache_ttl: int = 180,
        character_map: dict[str, str] | None = None,
        meta_store: GameMetadataStore | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.fallback_urls = [u.rstrip("/") for u in (fallback_urls or []) if u and u.rstrip("/") != self.base_url]
        self.cache_ttl = cache_ttl
        self.character_map = dict(character_map or {})
        self.meta_store = meta_store or get_metadata_store()
        self._http = http_client
        self._cache: dict[str, tuple[float, dict[str, Any], str]] = {}
        self.last_source: str = "Enka.Network"

    async def fetch_uid(self, uid: str) -> dict[str, Any]:
        now = time.monotonic()
        cached = self._cache.get(uid)
        if cached and (now - cached[0]) < self.cache_ttl:
            self.last_source = cached[2]
            return cached[1]

        urls = [self.base_url, *self.fallback_urls]
        headers = {"User-Agent": "GGMate-v3/3.0 (Apache-2.0)"}
        last_exc: Exception | None = None

        for base in urls:
            url = f"{base}/api/uid/{uid}"
            try:
                if self._http is not None:
                    resp = await self._http.get(url, headers=headers)
                else:
                    async with httpx.AsyncClient(timeout=15.0) as client:
                        resp = await client.get(url, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                source_label = "MiniGG-Api" if "microgg" in base else "Enka.Network"
                self.last_source = source_label
                ttl = int(data.get("ttl", self.cache_ttl))
                self._cache[uid] = (now + max(0, ttl - self.cache_ttl), data, source_label)
                return data
            except Exception as exc:
                last_exc = exc
                logger.warning("Enka fetch failed on %s for UID %s: %s", base, uid, exc)

        assert last_exc is not None
        raise last_exc

    def parse_showcase(self, uid: str, data: dict[str, Any]) -> dict[str, Any]:
        player = data.get("playerInfo", {})
        avatars: list[dict[str, Any]] = []

        for av in data.get("avatarInfoList", []):
            avatar_id = str(av.get("avatarId", ""))
            meta = self.meta_store.get_character(avatar_id)
            name = (
                self.character_map.get(avatar_id)
                or (meta.name if meta is not None else None)
                or f"角色#{avatar_id[-3:] if avatar_id else '?'}"
            )
            fight = av.get("fightPropMap", {})
            prop_map = av.get("propMap", {})
            level = int(prop_map.get("4001", {}).get("val", 0) or 0)
            constellation = len(av.get("talentIdList") or [])

            # Infer element from metadata or highest elemental DMG bonus
            element = meta.element if meta is not None else "Default"
            best_dmg_val = 0.0
            best_dmg_elem = element
            for prop_id, elem_name in DMG_PROP_TO_ELEMENT.items():
                val = float(fight.get(prop_id, 0.0)) * 100.0
                if val > best_dmg_val:
                    best_dmg_val = val
                    best_dmg_elem = elem_name
            phys_dmg = float(fight.get("30", 0.0)) * 100.0
            if phys_dmg > best_dmg_val:
                dmg_bonus = round(phys_dmg, 1)
                dmg_bonus_label = "物理伤害加成"
            else:
                dmg_bonus = round(best_dmg_val, 1)
                dmg_bonus_label = (
                    f"{ELEMENT_CN.get(best_dmg_elem, '')}伤加成"
                    if best_dmg_val > 0
                    else "伤害加成"
                )
                if element == "Default" and best_dmg_val > 0:
                    element = best_dmg_elem

            # Parse talents (normal / skill / burst) using Enka SkillOrder + ProudMap when available
            skill_map = {str(k): int(v) for k, v in (av.get("skillLevelMap") or {}).items()}
            extra_map = {str(k): int(v) for k, v in (av.get("proudSkillExtraLevelMap") or {}).items()}
            skill_icons = meta.skill_icons if meta is not None else []
            skill_order = list(meta.skill_order) if (meta is not None and meta.skill_order) else []
            proud_map = dict(meta.proud_map) if (meta is not None and meta.proud_map) else {}

            if skill_order:
                ordered_ids = skill_order[:3]
            else:
                sorted_ids = sorted(skill_map.keys(), key=lambda x: int(x) if x.isdigit() else 0)
                if len(sorted_ids) > 3:
                    ordered_ids = [sorted_ids[0], sorted_ids[1], sorted_ids[-1]]
                else:
                    ordered_ids = sorted_ids

            talent_labels = ("普攻", "战技", "爆发")
            talents = []
            extra_vals = list(extra_map.values())
            c3_slot = C3_TALENT_SLOT.get(avatar_id, 1)
            for idx, lbl in enumerate(talent_labels):
                sid = ordered_ids[idx] if idx < len(ordered_ids) else ""
                base_lv = skill_map.get(sid, 1) if sid else 1
                bonus_lv = 0
                if sid and proud_map and sid in proud_map:
                    bonus_lv = extra_map.get(proud_map[sid], 0)
                elif extra_vals:
                    if len(extra_vals) == 1:
                        bonus_lv = extra_vals[0] if idx == c3_slot else 0
                    elif idx >= 1 and (idx - 1) < len(extra_vals):
                        bonus_lv = extra_vals[idx - 1]
                talents.append(
                    {
                        "label": lbl,
                        "level": base_lv + bonus_lv,
                        "base_level": base_lv,
                        "bonus_level": bonus_lv,
                        "is_crowned": base_lv >= 10,
                        "icon": skill_icons[idx] if idx < len(skill_icons) else "",
                    }
                )

            # Parse weapon and 5 artifacts from equipList
            weapon_info: dict[str, Any] | None = None
            artifacts: list[dict[str, Any]] = []
            set_counter: Counter[str] = Counter()
            set_icons: dict[str, str] = {}
            set_effects: dict[str, str] = {}

            for eq in av.get("equipList") or []:
                flat = eq.get("flat") or {}
                item_type = flat.get("itemType")
                if item_type == "ITEM_WEAPON":
                    w = eq.get("weapon") or {}
                    affix_map = w.get("affixMap") or {}
                    affix_lv = (next(iter(affix_map.values()), 0) if affix_map else 0) + 1
                    w_stats = flat.get("weaponStats") or []
                    main_val = w_stats[0].get("statValue", 0) if w_stats else 0
                    sub_label = ""
                    sub_val = 0
                    sub_is_pct = False
                    if len(w_stats) > 1:
                        sub_id = str(w_stats[1].get("appendPropId") or "")
                        s_lbl, s_pct, _ = PROP_META.get(sub_id, (sub_id, False, ""))
                        sub_label = s_lbl
                        sub_val = w_stats[1].get("statValue", 0)
                        sub_is_pct = s_pct
                    w_icon = str(flat.get("icon") or "")
                    w_item_id = eq.get("itemId")
                    w_name_hash = flat.get("nameTextMapHash")
                    w_name, w_rarity_meta, w_effect = self.meta_store.resolve_weapon_meta(
                        w_icon, w_name_hash, item_id=w_item_id
                    )
                    w_rarity = int(flat.get("rankLevel") or w_rarity_meta)
                    weapon_info = {
                        "item_id": str(w_item_id) if w_item_id is not None else "",
                        "name_hash": str(w_name_hash) if w_name_hash is not None else "",
                        "name": w_name,
                        "level": int(w.get("level", 1)),
                        "refinement": int(affix_lv),
                        "rarity": w_rarity,
                        "icon": w_icon,
                        "effect_summary": w_effect,
                        "main_value": main_val,
                        "sub_label": sub_label,
                        "sub_value": sub_val,
                        "sub_is_percent": sub_is_pct,
                    }
                elif item_type == "ITEM_RELIQUARY":
                    rel = eq.get("reliquary") or {}
                    equip_type = str(flat.get("equipType") or "")
                    slot_idx, slot_label = EQUIP_SLOT_ORDER.get(equip_type, (9, "圣遗物"))
                    main_stat = flat.get("reliquaryMainstat") or {}
                    m_id = str(main_stat.get("mainPropId") or "")
                    m_label, m_pct, m_key = PROP_META.get(m_id, (m_id, False, m_id))

                    subs: list[dict[str, Any]] = []
                    for sub in flat.get("reliquarySubstats") or []:
                        s_id = str(sub.get("appendPropId") or "")
                        s_label, s_pct, s_key = PROP_META.get(s_id, (s_id, False, s_id))
                        subs.append(
                            {
                                "key": s_key,
                                "label": s_label,
                                "value": float(sub.get("statValue") or 0.0),
                                "is_percent": s_pct,
                            }
                        )

                    art_icon = str(flat.get("icon") or "")
                    set_name_hash = flat.get("setNameTextMapHash")
                    set_name, set_eff = self.meta_store.resolve_artifact_set(
                        art_icon, set_name_hash
                    )
                    if set_name:
                        set_counter[set_name] += 1
                        if set_name not in set_icons and art_icon:
                            set_icons[set_name] = art_icon
                        if set_eff:
                            set_effects[set_name] = set_eff
                    art_name = self.meta_store.get_loc_text(flat.get("nameTextMapHash"), slot_label)
                    artifacts.append(
                        {
                            "slot_index": slot_idx,
                            "slot_label": slot_label,
                            "name": art_name,
                            "set_name": set_name,
                            "set_name_hash": str(set_name_hash) if set_name_hash is not None else "",
                            "level": max(0, int(rel.get("level", 1)) - 1),
                            "rarity": int(flat.get("rankLevel") or 5),
                            "icon": art_icon,
                            "main_key": m_key,
                            "main_label": m_label,
                            "main_value": main_stat.get("statValue", 0),
                            "main_is_percent": m_pct,
                            "substats": subs,
                        }
                    )

            artifacts.sort(key=lambda a: a["slot_index"])
            set_bonuses = [
                f"{sname}({cnt}件)"
                for sname, cnt in set_counter.most_common()
                if cnt >= 2
            ]
            set_bonuses_detail = [
                {
                    "name": sname,
                    "count": cnt,
                    "icon": set_icons.get(sname, ""),
                    "effect": set_effects.get(sname, ""),
                }
                for sname, cnt in set_counter.most_common()
                if cnt >= 2
            ]

            avatars.append(
                {
                    "id": avatar_id,
                    "name": name,
                    "element": element,
                    "rarity": meta.rarity if meta is not None else 5,
                    "icon": meta.icon if meta is not None else "",
                    "splash": meta.splash if meta is not None else "",
                    "const_icons": list(meta.const_icons) if meta is not None else [],
                    "level": level,
                    "fetter": int((av.get("fetterInfo") or {}).get("expLevel") or 10),
                    "constellation": constellation,
                    "base_hp": round(float(fight.get("1", 0.0)), 1),
                    "hp": round(float(fight.get("2000", 0.0)), 1),
                    "base_atk": round(float(fight.get("4", 0.0)), 1),
                    "atk": round(float(fight.get("2001", 0.0)), 1),
                    "base_def": round(float(fight.get("7", 0.0)), 1),
                    "def": round(float(fight.get("2002", 0.0)), 1),
                    "crit_rate": round(float(fight.get("20", 0.0)) * 100, 1),
                    "crit_dmg": round(float(fight.get("22", 0.0)) * 100, 1),
                    "em": round(float(fight.get("28", 0.0)), 1),
                    "er": round(float(fight.get("23", 1.0)) * 100, 1),
                    "heal_bonus": round(float(fight.get("26", 0.0)) * 100, 1),
                    "dmg_bonus": dmg_bonus,
                    "dmg_bonus_label": dmg_bonus_label,
                    "talents": talents,
                    "weapon": weapon_info,
                    "artifacts": artifacts,
                    "set_bonuses": set_bonuses,
                    "set_bonuses_detail": set_bonuses_detail,
                }
            )

        theater_act = player.get("theaterActIndex")
        theater_str = f"第{theater_act}幕" if theater_act else ""

        return {
            "game": "genshin",
            "uid": uid,
            "nickname": player.get("nickname", "Unknown"),
            "level": player.get("level", 0),
            "world_level": player.get("worldLevel", 0),
            "signature": player.get("signature", ""),
            "abyss": f"{player.get('towerFloorIndex', '-')}-{player.get('towerLevelIndex', '-')}",
            "theater": theater_str,
            "achievements": int(player.get("finishAchievementNum") or 0),
            "fetter_count": int(player.get("fetterCount") or 0),
            "source": self.last_source,
            "fetched_at": datetime.now(UTC).isoformat(),
            "characters": avatars,
        }


class MihomoHSRClient:
    """HSR public UID showcase client using mihomo API (MIT compatible)."""

    def __init__(
        self,
        base_url: str = "https://api.mihomo.me",
        cache_ttl: int = 180,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_ttl = cache_ttl
        self._http = http_client
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    async def fetch_uid(self, uid: str, lang: str = "cn") -> dict[str, Any]:
        now = time.monotonic()
        cached = self._cache.get(uid)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1]

        url = f"{self.base_url}/sr_info_parsed/{uid}"
        headers = {"User-Agent": "GGMate-v3/3.0 (Apache-2.0)"}
        if self._http is not None:
            resp = await self._http.get(url, params={"lang": lang}, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, params={"lang": lang}, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        self._cache[uid] = (now, data)
        return data

    def parse_showcase(self, uid: str, data: dict[str, Any]) -> dict[str, Any]:
        player = data.get("player", {})
        chars: list[dict[str, Any]] = []
        for ch in data.get("characters", []):
            attrs = {a.get("field"): float(a.get("value", 0)) for a in ch.get("attributes", [])}
            adds = {a.get("field"): float(a.get("value", 0)) for a in ch.get("additions", [])}
            elem_obj = ch.get("element") or {}
            element = str(elem_obj.get("id") or "Default") if isinstance(elem_obj, dict) else "Default"
            lc = ch.get("light_cone")
            weapon_info = None
            if isinstance(lc, dict) and lc.get("name"):
                lc_attrs = lc.get("attributes") or []
                weapon_info = {
                    "name": lc.get("name", ""),
                    "level": int(lc.get("level", 1)),
                    "refinement": int(lc.get("rank", 1)),
                    "icon": str(lc.get("icon") or ""),
                    "main_value": lc_attrs[1].get("display", "") if len(lc_attrs) > 1 else "",
                    "sub_label": "",
                    "sub_value": "",
                    "sub_is_percent": False,
                }
            chars.append(
                {
                    "id": str(ch.get("id", "")),
                    "name": ch.get("name", "Unknown"),
                    "element": element,
                    "icon": str(ch.get("icon") or ""),
                    "splash": str(ch.get("portrait") or ch.get("preview") or ch.get("icon") or ""),
                    "level": int(ch.get("level", 0)),
                    "constellation": int(ch.get("rank", 0)),
                    "base_hp": round(attrs.get("hp", 0.0), 1),
                    "hp": round(attrs.get("hp", 0.0) + adds.get("hp", 0.0), 1),
                    "base_atk": round(attrs.get("atk", 0.0), 1),
                    "atk": round(attrs.get("atk", 0.0) + adds.get("atk", 0.0), 1),
                    "base_def": round(attrs.get("def", 0.0), 1),
                    "def": round(attrs.get("def", 0.0) + adds.get("def", 0.0), 1),
                    "spd": round(attrs.get("spd", 0.0) + adds.get("spd", 0.0), 1),
                    "crit_rate": round((attrs.get("crit_rate", 0.0) + adds.get("crit_rate", 0.0)) * 100, 1),
                    "crit_dmg": round((attrs.get("crit_dmg", 0.0) + adds.get("crit_dmg", 0.0)) * 100, 1),
                    "weapon": weapon_info,
                    "artifacts": [],
                }
            )
        return {
            "game": "hsr",
            "uid": uid,
            "nickname": player.get("nickname", "Unknown"),
            "level": player.get("level", 0),
            "signature": player.get("signature", ""),
            "source": "Mihomo",
            "fetched_at": datetime.now(UTC).isoformat(),
            "characters": chars,
        }


async def default_genshin_note_fetcher(
    uid: str, cookie: str, game: str, region: str
) -> dict[str, Any]:
    """Fetch real-time Resin / Trailblaze Power via genshin.py (MIT)."""
    try:
        import genshin
    except ImportError as exc:
        raise RuntimeError(
            "genshin.py is not installed. Run: pip install 'ggmate[hoyo]'"
        ) from exc

    gs_region = genshin.Region.OVERSEAS if region == "os" else genshin.Region.CHINESE
    client = genshin.Client(cookies=cookie, region=gs_region)
    if game == "hsr":
        note = await client.get_starrail_notes(int(uid))
        return {
            "game": "hsr",
            "uid": uid,
            "stamina": note.current_stamina,
            "max_stamina": note.max_stamina,
            "stamina_recovery_seconds": note.stamina_recover_time.total_seconds(),
            "reserve_stamina": int(getattr(note, "current_reserve_stamina", 0) or 0),
            "daily_training": f"{note.current_train_score}/{note.max_train_score}",
            "weekly_rogue": f"{getattr(note, 'current_rogue_score', 0)}/{getattr(note, 'max_rogue_score', 14000)}",
            "expeditions": [
                {
                    "name": getattr(exp, "name", "委托"),
                    "status": str(getattr(exp, "status", "")),
                    "remaining_seconds": getattr(exp, "remaining_time", None).total_seconds()
                    if getattr(exp, "remaining_time", None)
                    else 0,
                }
                for exp in (getattr(note, "expeditions", None) or [])
            ],
        }
    note = await client.get_genshin_notes(int(uid))
    transformer_rt = getattr(note, "remaining_transformer_recovery_time", None)
    return {
        "game": "genshin",
        "uid": uid,
        "resin": note.current_resin,
        "max_resin": note.max_resin,
        "resin_recovery_seconds": note.remaining_resin_recovery_time.total_seconds(),
        "completed_commissions": f"{note.completed_commissions}/{note.max_commissions}",
        "claimed_commission_reward": bool(getattr(note, "claimed_commission_reward", False)),
        "remaining_resin_discounts": int(getattr(note, "remaining_resin_discounts", 0) or 0),
        "max_resin_discounts": int(getattr(note, "max_resin_discounts", 3) or 3),
        "realm_currency": int(getattr(note, "current_realm_currency", 0) or 0),
        "max_realm_currency": int(getattr(note, "max_realm_currency", 2400) or 2400),
        "transformer_ready": bool(transformer_rt is None or transformer_rt.total_seconds() <= 0),
        "expeditions": [
            {
                "icon": str(getattr(exp, "character_icon", "") or ""),
                "status": str(getattr(exp, "status", "")),
                "remaining_seconds": getattr(exp, "remaining_time", None).total_seconds()
                if getattr(exp, "remaining_time", None)
                else 0,
            }
            for exp in (getattr(note, "expeditions", None) or [])
        ],
    }


def _format_panel_summary(panel: dict[str, Any]) -> str:
    """Clean plain-text fallback (no Markdown tables that break in WeChat/QQ)."""
    game_label = "原神" if panel["game"] == "genshin" else "崩坏：星穹铁道"
    lines = [
        f"【{game_label}面板】{panel['nickname']}（UID {panel['uid']} · Lv.{panel['level']}）"
    ]
    if panel.get("abyss") and panel["abyss"] != "---":
        lines.append(f"深境螺旋：{panel['abyss']}")
    chars = panel.get("characters", [])
    if not chars:
        lines.append("展柜暂无公开角色，请先在游戏内开启角色展柜详情。")
    else:
        for ch in chars[:10]:
            cons = ch.get("constellation", 0)
            cons_unit = "魂" if panel["game"] == "hsr" else "命"
            extra = (
                f"速度 {ch.get('spd', 0):.0f}"
                if panel["game"] == "hsr"
                else f"精通 {ch.get('em', 0):.0f} / 充能 {ch.get('er', 100):.0f}%"
            )
            grade_str = ""
            if panel["game"] == "genshin" and ch.get("artifacts"):
                sc = score_character_artifacts(ch)
                grade_str = f" [{sc['total_score']}分 {sc['total_grade']}]"
            lines.append(
                f"• {ch['name']} Lv.{ch['level']} ({cons}{cons_unit}) | "
                f"攻 {ch['atk']:.0f} · 双暴 {ch['crit_rate']}%/{ch['crit_dmg']}% · {extra}{grade_str}"
            )
    return "\n".join(lines)


class HoyoQueryPlugin(BasePlugin):
    name = "hoyo_query"
    version = "2.0.0"
    description = "Genshin Impact & Honkai: Star Rail visual showcase panels, artifact scoring, calendar, and notes"

    def __init__(
        self,
        registry: Any = None,
        *,
        enka_client: EnkaGenshinClient | None = None,
        mihomo_client: MihomoHSRClient | None = None,
        note_fetcher: Any = None,
        renderer: CardRenderer | None = None,
        panel_cache: PanelCacheStore | None = None,
        meta_store: GameMetadataStore | None = None,
    ) -> None:
        super().__init__(registry)
        self._enka = enka_client
        self._mihomo = mihomo_client
        self._note_fetcher = note_fetcher or default_genshin_note_fetcher
        self._renderer = renderer
        self._panel_cache = panel_cache
        self._meta_store = meta_store

    def _get_meta_store(self) -> GameMetadataStore:
        if self._meta_store is None:
            meta_dir = "./data/meta"
            if self.registry and "settings" in self.registry.services:
                meta_dir = self.registry.services["settings"].render.meta_dir
            self._meta_store = get_metadata_store(meta_dir)
        return self._meta_store

    def _get_enka(self) -> EnkaGenshinClient:
        if self._enka is None:
            cfg: dict[str, Any] = {}
            if self.registry and "settings" in self.registry.services:
                cfg = self.registry.services["settings"].plugins.hoyo_query
            self._enka = EnkaGenshinClient(
                base_url=cfg.get("enka_base_url", "https://enka.network"),
                fallback_urls=list(cfg.get("enka_fallback_urls") or []),
                cache_ttl=int(cfg.get("cache_ttl_seconds", 180)),
                meta_store=self._get_meta_store(),
            )
        return self._enka

    def _get_mihomo(self) -> MihomoHSRClient:
        if self._mihomo is None:
            self._mihomo = MihomoHSRClient()
        return self._mihomo

    def _get_account_store(self) -> AccountStore | None:
        if self.registry:
            return self.registry.services.get("account_store")
        return None

    def _get_panel_cache(self) -> PanelCacheStore | None:
        if self._panel_cache is not None:
            return self._panel_cache
        if self.registry:
            return self.registry.services.get("panel_cache")
        return None

    def _get_renderer(self) -> CardRenderer | None:
        if self._renderer is not None:
            return self._renderer
        if self.registry:
            return self.registry.services.get("card_renderer")
        return None

    async def _resolve_uid(self, uid: str, game: str, ctx: ToolContext) -> tuple[str, str] | None:
        if uid and uid.isdigit():
            return uid, game
        store = self._get_account_store()
        if store is None:
            return None
        record = await store.get_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=game,
        )
        if record is not None and record.uid:
            return record.uid, game
        # Fallback to the other game if user only bound one
        other = "hsr" if game == "genshin" else "genshin"
        record = await store.get_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=other,
        )
        if record is not None and record.uid:
            return record.uid, other
        return None

    def _find_character_in_panel(self, panel: dict[str, Any], query: str) -> dict[str, Any] | None:
        q = query.strip().lower()
        if not q:
            return None
        meta = self._get_meta_store().resolve_character_name(q)
        target_id = meta.id if meta is not None else ""
        target_name = meta.name.lower() if meta is not None else q

        for ch in panel.get("characters") or []:
            cid = str(ch.get("id") or "")
            cname = str(ch.get("name") or "").lower()
            if (target_id and cid == target_id) or q == cname or target_name == cname:
                return ch
        for ch in panel.get("characters") or []:
            cname = str(ch.get("name") or "").lower()
            if q in cname or (target_name and target_name in cname):
                return ch
        return None

    async def fetch_panel(self, uid: str, game: str = "genshin") -> dict[str, Any]:
        if game == "hsr":
            client = self._get_mihomo()
            raw = await client.fetch_uid(uid)
            panel = client.parse_showcase(uid, raw)
        else:
            client = self._get_enka()
            if client._http is None and (
                client.meta_store.is_equip_cache_stale()
                or client.meta_store.is_enka_char_cache_stale()
            ):
                if not client.meta_store.weapons_by_icon:
                    try:
                        await client.meta_store.sync_equip_metadata(timeout=4.0)
                    except Exception as exc:
                        logger.debug("Best-effort equip metadata sync skipped: %s", exc)
                else:
                    client.meta_store.trigger_background_equip_sync(reason="stale")
            raw = await client.fetch_uid(uid)
            panel = client.parse_showcase(uid, raw)

        cache_store = self._get_panel_cache()
        if cache_store is not None:
            try:
                panel = await cache_store.merge_panel(panel)
            except Exception as exc:
                logger.warning("Failed to merge panel cache for %s/%s: %s", game, uid, exc)

        if game == "genshin":
            meta_store = self._get_meta_store()
            chars = panel.get("characters") or []
            healed_chars = [
                heal_character_equipment(ch, meta_store, game=game)
                for ch in chars
            ]
            panel["characters"] = healed_chars
            if self._get_enka()._http is None:
                has_miss = any(
                    (
                        isinstance(ch.get("weapon"), dict)
                        and (ch["weapon"].get("icon") or ch["weapon"].get("item_id"))
                        and is_unresolved_weapon_name(ch["weapon"].get("name"))
                    )
                    or any(
                        isinstance(a, dict) and a.get("icon") and not a.get("set_name")
                        for a in (ch.get("artifacts") or [])
                    )
                    or (
                        (meta := meta_store.get_character(str(ch.get("id") or ""))) is None
                        or not meta.const_icons
                        or not meta.skill_icons
                    )
                    for ch in healed_chars
                )
                if has_miss:
                    meta_store.trigger_background_equip_sync(reason="miss")
        return panel

    async def _try_render_panel_image(
        self,
        panel: dict[str, Any],
        character_query: str = "",
    ) -> tuple[str | None, dict[str, Any] | None]:
        renderer = self._get_renderer()
        if renderer is None or not renderer.is_available:
            return None, None
        try:
            if character_query:
                matched = self._find_character_in_panel(panel, character_query)
                if matched is not None:
                    b64 = await render_character_detail_card(renderer, panel, matched)
                    return b64, matched
            b64 = await render_panel_list_card(renderer, panel)
            return b64, None
        except Exception as exc:
            logger.warning("Panel card render failed, falling back to text: %s", exc)
            return None, None

    @command(
        "绑定",
        aliases=("绑定uid", "binduid"),
        help="免 Cookie 绑定原神/星铁 UID（群聊/私聊均可，仅用于查面板）: #绑定 <UID> [genshin|hsr]",
    )
    async def cmd_bind_uid(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str:
        store = self._get_account_store()
        if store is None:
            return "当前未启用账号存储，无法绑定 UID。"

        parts = args.split()
        uid = ""
        game = "genshin"
        for part in parts:
            low = part.lower()
            if low in {"genshin", "gs", "原神"}:
                game = "genshin"
            elif low in {"hsr", "sr", "星铁", "崩铁"}:
                game = "hsr"
            elif part.isdigit() and 8 <= len(part) <= 10:
                uid = part

        if not uid:
            return "用法：#绑定 <UID> [genshin|hsr]（免 Cookie，群聊/私聊均可，绑定后直接发 #面板 即可查询）"

        existing = await store.get_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=game,
        )
        preserve_checkin = bool(existing and existing.cookie and existing.uid == uid)
        rec = await store.bind_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=game,
            uid=uid,
            cookie=None,
            channel_id=existing.channel_id if preserve_checkin else ctx.channel_id,
            chat_type=existing.chat_type if preserve_checkin else ctx.chat_type.value,
            auto_checkin=existing.auto_checkin if preserve_checkin else False,
        )
        game_label = "星穹铁道" if rec.game == "hsr" else "原神"
        region_label = "国际服" if rec.region == "os" else "国服"
        return (
            f"已绑定{game_label} UID {rec.uid}（{region_label}，免 Cookie）。"
            "之后直接发送 #面板 或 #面板 角色名 即可查询。"
        )

    @command(
        "uid",
        aliases=("panel", "面板", "角色面板", "面板列表"),
        suffix=("面板", "角色面板"),
        help="查询原神/星铁角色面板图: #面板 [UID|角色名] [genshin|hsr]",
    )
    async def cmd_uid(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str | OutboundMessage:
        parts = args.split()
        uid = ""
        game = "genshin"
        char_query = ""

        for part in parts:
            low = part.lower()
            if low in {"genshin", "gs", "原神"}:
                game = "genshin"
            elif low in {"hsr", "sr", "星铁", "崩铁"}:
                game = "hsr"
            elif part.isdigit() and len(part) >= 8:
                uid = part
            else:
                char_query = part

        resolved = await self._resolve_uid(uid, game, ctx)
        if resolved is None:
            return "未提供 UID 且未绑定账号。用法：#面板 <UID> [genshin|hsr]，或先发 #绑定 <UID>（免 Cookie）绑定默认 UID。"
        resolved_uid, resolved_game = resolved

        try:
            panel = await self.fetch_panel(resolved_uid, resolved_game)
        except Exception as exc:
            return f"查询 {resolved_game} UID {resolved_uid} 面板失败：{exc}"

        if not panel.get("characters"):
            return _format_panel_summary(panel)

        b64_png, _matched_char = await self._try_render_panel_image(panel, char_query)
        if b64_png:
            return OutboundMessage(
                platform=event.platform,
                bot_id=event.bot_id,
                chat_type=event.chat_type,
                channel_id=event.channel_id,
                user_id=event.user_id,
                reply_to_id=event.event_id,
                segments=[MediaSegment.from_image(base64_data=b64_png, mime_type="image/png")],
            )

        return _format_panel_summary(panel)

    @command(
        "sr面板",
        aliases=("星铁面板", "崩铁面板"),
        help="查询星穹铁道角色面板图: #星铁面板 [UID|角色名]",
    )
    async def cmd_hsr_panel(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str | OutboundMessage:
        return await self.cmd_uid(event, f"{args} hsr".strip(), ctx)

    @command(
        "日历",
        aliases=("calendar", "活动日历"),
        help="查看原神当前活动日历与今日可刷天赋书角色: #日历",
    )
    async def cmd_calendar(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str | OutboundMessage:
        renderer = self._get_renderer()
        if renderer is not None and renderer.is_available:
            try:
                b64_png = await render_calendar_card(renderer, meta_store=self._get_meta_store())
                return OutboundMessage(
                    platform=event.platform,
                    bot_id=event.bot_id,
                    chat_type=event.chat_type,
                    channel_id=event.channel_id,
                    user_id=event.user_id,
                    reply_to_id=event.event_id,
                    segments=[MediaSegment.from_image(base64_data=b64_png, mime_type="image/png")],
                )
            except Exception as exc:
                logger.warning("Calendar card render failed: %s", exc)
        return "当前环境未启用图片渲染引擎，无法生成活动日历图（请安装 ggmate[render] 并安装 Playwright Chromium）。"

    @command(
        "圣遗物",
        aliases=("artifact", "圣遗物评分"),
        help="查看角色圣遗物逐条副词条评分与替换建议: #圣遗物 <角色名> [UID]",
    )
    async def cmd_artifact(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str | OutboundMessage:
        parts = args.split()
        uid = ""
        char_query = ""
        for part in parts:
            if part.isdigit() and len(part) >= 8:
                uid = part
            else:
                char_query = part

        if not char_query:
            return "请指定角色名，例如：#圣遗物 雷电将军 或 #圣遗物 芙宁娜 104724563"

        resolved = await self._resolve_uid(uid, "genshin", ctx)
        if resolved is None:
            return "未提供 UID 且未绑定原神账号。用法：#圣遗物 <角色名> [UID]，或先发 #绑定 <UID> 绑定默认 UID。"
        resolved_uid, _ = resolved

        try:
            panel = await self.fetch_panel(resolved_uid, "genshin")
        except Exception as exc:
            return f"查询原神 UID {resolved_uid} 面板失败：{exc}"

        matched = self._find_character_in_panel(panel, char_query)
        if matched is None:
            return f"在 UID {resolved_uid} 的展柜缓存中未找到角色「{char_query}」，请先发送 #面板 刷新。"

        renderer = self._get_renderer()
        if renderer is not None and renderer.is_available:
            try:
                b64_png = await render_artifact_detail_card(renderer, panel, matched)
                return OutboundMessage(
                    platform=event.platform,
                    bot_id=event.bot_id,
                    chat_type=event.chat_type,
                    channel_id=event.channel_id,
                    user_id=event.user_id,
                    reply_to_id=event.event_id,
                    segments=[MediaSegment.from_image(base64_data=b64_png, mime_type="image/png")],
                )
            except Exception as exc:
                logger.warning("Artifact detail card render failed: %s", exc)

        scored = score_character_artifacts(matched)
        return (
            f"【{matched['name']} 圣遗物评分】总分 {scored['total_score']}（{scored['total_grade']}）"
        )

    @command(
        "note",
        aliases=("resin", "stamina", "体力", "便笺"),
        help="查询实时树脂/开拓力（需先私聊 #bind）: #体力 [genshin|hsr]",
    )
    async def cmd_note(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str | OutboundMessage:
        low = args.strip().lower()
        game = "hsr" if low in {"hsr", "sr", "星铁", "崩铁"} else "genshin"
        result = await self.tool_query_realtime_note(RealtimeNoteInput(game=game), ctx=ctx)
        if "error" in result:
            return result["error"]

        images = result.get("_outbound_images") or []
        if images:
            return OutboundMessage(
                platform=event.platform,
                bot_id=event.bot_id,
                chat_type=event.chat_type,
                channel_id=event.channel_id,
                user_id=event.user_id,
                reply_to_id=event.event_id,
                segments=[
                    MediaSegment.from_image(
                        base64_data=images[0]["base64_data"],
                        mime_type=images[0].get("mime_type", "image/png"),
                    )
                ],
            )

        if game == "hsr":
            return (
                f"[HSR Note] UID {result['uid']} | "
                f"Trailblaze Power: {result['stamina']}/{result['max_stamina']} | "
                f"Daily Training: {result.get('daily_training', '-')}"
            )
        return (
            f"[Genshin Note] UID {result['uid']} | "
            f"Resin: {result['resin']}/{result['max_resin']} | "
            f"Commissions: {result.get('completed_commissions', '-')}"
        )

    @tool(
        name="query_player_panel",
        description=(
            "Query public Genshin Impact or Honkai: Star Rail player profile and character stats by UID "
            "(or bound UID when uid is empty). Automatically attaches a high-readability panel card image."
        ),
        args_schema=PlayerPanelInput,
    )
    async def tool_query_player_panel(
        self, args: PlayerPanelInput, ctx: ToolContext
    ) -> dict[str, Any]:
        resolved = await self._resolve_uid(args.uid, args.game, ctx)
        if resolved is None:
            return {"error": "No UID provided and no bound account found."}
        resolved_uid, resolved_game = resolved
        panel = await self.fetch_panel(resolved_uid, resolved_game)

        result = dict(panel)
        b64_png, matched_char = await self._try_render_panel_image(panel, args.character)
        if b64_png:
            result["_outbound_images"] = [
                {"base64_data": b64_png, "mime_type": "image/png"}
            ]
            result["image_only_default"] = True
            result["render_note"] = (
                "A high-readability panel card image has already been attached to this reply. "
                "Do NOT output a Markdown table or text summary; output `[SKIP]` so only the image is sent "
                "(only add brief text if the user explicitly asked for build analysis, advice, or comparison, "
                "and ground any build advice in kb_search/web_search first)."
            )
            if matched_char is not None:
                result["focused_character"] = matched_char["name"]
        return result

    @tool(
        name="query_realtime_note",
        description="Query the calling user's real-time Genshin Resin or HSR Trailblaze Power using their bound account.",
        args_schema=RealtimeNoteInput,
    )
    async def tool_query_realtime_note(
        self, args: RealtimeNoteInput, ctx: ToolContext
    ) -> dict[str, Any]:
        store = self._get_account_store()
        if store is None:
            return {"error": "AccountStore is not configured."}
        record = await store.get_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=args.game,
        )
        if record is None or not record.cookie:
            return {
                "error": f"No bound {args.game} cookie found. Send '#bind {args.game} <uid> <cookie>' in private chat first."
            }
        region = record.region or detect_region_from_uid(record.uid)
        data = await self._note_fetcher(record.uid, record.cookie, args.game, region)
        result = dict(data)
        renderer = self._get_renderer()
        if renderer is not None and renderer.is_available:
            try:
                b64_png = await render_realtime_note_card(renderer, result)
                result["_outbound_images"] = [
                    {"base64_data": b64_png, "mime_type": "image/png"}
                ]
            except Exception as exc:
                logger.warning("Realtime note card render failed: %s", exc)
        return result
