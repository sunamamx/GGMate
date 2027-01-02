"""ViewModel builders connecting HoyoQuery data to all 5 CardRenderer templates."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from ggmate.plugins.hoyo_query.calendar import build_calendar_viewmodel
from ggmate.plugins.hoyo_query.damage import calculate_character_damage
from ggmate.plugins.hoyo_query.metadata import (
    ELEMENT_CN,
    TALENT_BOOK_ICONS,
    GameMetadataStore,
    get_metadata_store,
    heal_character_equipment,
)
from ggmate.plugins.hoyo_query.scoring import score_character_artifacts
from ggmate.render.engine import CardRenderer, build_svg_placeholder

ENKA_UI_BASES = (
    "https://enka.network/ui/{icon}.png",
    "https://gi.yatta.moe/assets/UI/{icon}.png",
)
STARRAIL_RES_BASE = "https://raw.githubusercontent.com/Mar-7th/StarRailRes/master/{icon}"

# Clean inline SVG paths for the 8 character attribute icons
_ATTR_SVG: dict[str, str] = {
    "hp": '<path d="M12 21s-7-4.4-9-9.2C1.6 8.3 3.7 5 7 5c2 0 3.5 1.1 5 2.8C13.5 6.1 15 5 17 5c3.3 0 5.4 3.3 4 6.8C19 16.6 12 21 12 21z"/>',
    "atk": '<path d="M14.5 17.5L3 6V3h3l11.5 11.5M13 19l6-6M16 16l4 4M19 21l2-2"/>',
    "def": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "em": '<circle cx="12" cy="12" r="3"/><path d="M12 2v4m0 12v4M4.93 4.93l2.83 2.83m8.48 8.48l2.83 2.83M2 12h4m12 0h4M4.93 19.07l2.83-2.83m8.48-8.48l2.83-2.83"/>',
    "cr": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "cd": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "er": '<path d="M21 12a9 9 0 1 1-3-6.7L21 8"/><polyline points="21 3 21 8 16 8"/>',
    "dmg": '<path d="M12 2c.5 4.5 4 7 4 11a4 4 0 1 1-8 0c0-2.5 1.5-4.5 2-6 1 1.5 2 2 2-5z"/>',
    "spd": '<path d="M13 2L3 14h9l-1 8 10-12h-9l1-8z"/>',
}

_REGION_COLORS: dict[str, str] = {
    "蒙德": "#34d399",
    "璃月": "#f59e0b",
    "稻妻": "#a855f7",
    "须弥": "#84cc16",
    "枫丹": "#38bdf8",
    "纳塔": "#f97316",
    "挪德卡莱": "#a78bfa",
    "至冬": "#67e8f9",
}


def _icon_urls(game: str, icon: str) -> list[str]:
    if not icon:
        return []
    if icon.startswith(("http://", "https://")):
        return [icon]
    if game == "hsr":
        return [STARRAIL_RES_BASE.format(icon=icon.lstrip("/"))]
    norm = icon.strip()
    if norm.startswith("/ui/"):
        norm = norm[4:]
    elif norm.startswith("ui/"):
        norm = norm[3:]
    if norm.lower().endswith(".png"):
        norm = norm[:-4]
    return [tpl.format(icon=norm) for tpl in ENKA_UI_BASES]


def _short_set_tag(char: dict[str, Any]) -> str:
    details = char.get("set_bonuses_detail") or []
    if details:
        parts = [f"{str(d['name'])[:2]}{d['count']}" for d in details[:2]]
        return "+".join(parts)
    raw = char.get("set_bonuses") or []
    if raw:
        parts = []
        for s in raw[:2]:
            txt = str(s)
            name_part = txt.split("(")[0][:2]
            cnt_part = "4" if "4" in txt else "2"
            parts.append(f"{name_part}{cnt_part}")
        return "+".join(parts)
    return ""


async def render_panel_list_card(
    renderer: CardRenderer,
    panel: dict[str, Any],
) -> str:
    """Render high-density `#面板列表` overview card and return base64 PNG."""
    game = str(panel.get("game", "genshin"))
    updated_set = set(str(x) for x in (panel.get("updated_ids") or []))
    raw_chars = panel.get("characters") or []
    meta_store = get_metadata_store()

    asset_requests: list[tuple[str, list[str], str, str]] = []
    prepared_chars: list[dict[str, Any]] = []

    for raw_ch in raw_chars:
        ch = heal_character_equipment(raw_ch, meta_store, game=game)
        cid = str(ch.get("id") or "")
        meta = meta_store.get_character(cid) if game == "genshin" else None
        name = str(ch.get("name") or (meta.name if meta else f"角色#{cid[-3:]}"))
        elem = str(ch.get("element") or (meta.element if meta else "Default"))
        rarity = int(ch.get("rarity") or (meta.rarity if meta else 5))
        icon = str(ch.get("icon") or (meta.icon if meta else ""))
        if icon:
            asset_requests.append((icon, _icon_urls(game, icon), name[:2], elem))

        weapon = ch.get("weapon") or {}
        w_icon = str(weapon.get("icon") or "")
        w_name = str(weapon.get("name") or "")
        if w_icon:
            asset_requests.append((w_icon, _icon_urls(game, w_icon), "武", elem))

        art_score = 0.0
        art_grade = ""
        if game == "genshin" and ch.get("artifacts"):
            scored = score_character_artifacts(ch)
            art_score = scored["total_score"]
            art_grade = scored["total_grade"]

        prepared_chars.append(
            {
                "id": cid,
                "name": name,
                "element": elem,
                "element_cn": ELEMENT_CN.get(elem, elem),
                "rarity": rarity,
                "level": int(ch.get("level") or 0),
                "constellation": max(0, min(6, int(ch.get("constellation") or 0))),
                "hp": float(ch.get("hp") or 0.0),
                "atk": float(ch.get("atk") or 0.0),
                "def_val": float(ch.get("def") or 0.0),
                "spd": float(ch.get("spd") or 0.0),
                "crit_rate": float(ch.get("crit_rate") or 0.0),
                "crit_dmg": float(ch.get("crit_dmg") or 0.0),
                "em": float(ch.get("em") or 0.0),
                "er": float(ch.get("er") or 100.0),
                "icon": icon,
                "weapon_icon": w_icon,
                "weapon_name": w_name,
                "weapon_short": w_name,
                "weapon_refine": int(weapon.get("refinement") or 1),
                "set_tag": _short_set_tag(ch),
                "is_updated": cid in updated_set,
                "artifact_score": art_score,
                "artifact_grade": art_grade,
            }
        )

    uri_map = await renderer.assets.ensure_many(asset_requests)
    for item in prepared_chars:
        icon = item["icon"]
        item["avatar_uri"] = (
            uri_map.get(icon)
            if icon and icon in uri_map
            else build_svg_placeholder(item["name"][:2], item["element"])
        )
        w_icon = item["weapon_icon"]
        item["weapon_uri"] = uri_map.get(w_icon, "") if w_icon else ""

    sample_name = prepared_chars[0]["name"] if prepared_chars else "胡桃"
    fetched_raw = str(panel.get("fetched_at") or "")
    fetched_at = fetched_raw[:16].replace("T", " ") if fetched_raw else datetime.now().strftime("%Y-%m-%d %H:%M")

    ctx = {
        "game": game,
        "game_label": "星铁" if game == "hsr" else "原神",
        "uid": str(panel.get("uid") or ""),
        "nickname": str(panel.get("nickname") or "旅行者"),
        "level": int(panel.get("level") or 0),
        "abyss": str(panel.get("abyss") or ""),
        "theater": str(panel.get("theater") or ""),
        "achievements": int(panel.get("achievements") or 0),
        "signature": str(panel.get("signature") or ""),
        "source": str(panel.get("source") or ("Mihomo" if game == "hsr" else "Enka.Network")),
        "fetched_at": fetched_at,
        "sample_char_name": sample_name,
        "characters": prepared_chars,
    }
    return await renderer.render_base64("panel_list.html", ctx, viewport_width=820)


async def render_character_detail_card(
    renderer: CardRenderer,
    panel: dict[str, Any],
    char: dict[str, Any],
) -> str:
    """Render Miao-Plugin grade single-character detail card with real icons & damage table."""
    game = str(panel.get("game", "genshin"))
    meta_store = get_metadata_store()
    char = heal_character_equipment(char, meta_store, game=game)
    cid = str(char.get("id") or "")
    meta = meta_store.get_character(cid) if game == "genshin" else None

    name = str(char.get("name") or (meta.name if meta else "未知角色"))
    elem = str(char.get("element") or (meta.element if meta else "Default"))
    constellation = max(0, min(6, int(char.get("constellation") or 0)))

    scoring = score_character_artifacts(char) if char.get("artifacts") else None
    weights = scoring["weights"] if scoring else {}

    asset_requests: list[tuple[str, list[str], str, str]] = []
    splash_icon = str(char.get("splash") or char.get("icon") or (meta.splash if meta else ""))
    if splash_icon:
        splash_urls = _icon_urls(game, splash_icon)
        avatar_icon = str(char.get("icon") or (meta.icon if meta else ""))
        if avatar_icon and avatar_icon != splash_icon:
            splash_urls.extend(_icon_urls(game, avatar_icon))
        asset_requests.append((splash_icon, splash_urls, name[:2], elem))

    # Constellation icons
    const_icons = list(char.get("const_icons") or (meta.const_icons if meta else []))
    for ci in const_icons[:6]:
        if ci:
            asset_requests.append((ci, _icon_urls(game, ci), "命", elem))

    # Talent skill icons
    raw_talents = list(char.get("talents") or [])
    fallback_skill_icons = meta.skill_icons if meta else []
    for idx, t in enumerate(raw_talents[:3]):
        t_icon = str(t.get("icon") or (fallback_skill_icons[idx] if idx < len(fallback_skill_icons) else ""))
        if t_icon:
            asset_requests.append((t_icon, _icon_urls(game, t_icon), str(t.get("label", "技"))[:1], elem))

    # Weapon
    weapon_raw = char.get("weapon")
    weapon_ctx: dict[str, Any] | None = None
    if isinstance(weapon_raw, dict) and (weapon_raw.get("name") or weapon_raw.get("icon")):
        w_icon = str(weapon_raw.get("icon") or "")
        w_name = str(weapon_raw.get("name") or "")
        w_effect = str(weapon_raw.get("effect_summary") or "")
        if w_icon:
            asset_requests.append((w_icon, _icon_urls(game, w_icon), "武", elem))
        weapon_ctx = dict(weapon_raw)
        weapon_ctx["name"] = w_name or "武器"
        weapon_ctx["effect_summary"] = w_effect

    # Artifacts
    arts_source = scoring["artifacts"] if scoring else (char.get("artifacts") or [])
    for art in arts_source:
        a_icon = str(art.get("icon") or "")
        if a_icon:
            asset_requests.append((a_icon, _icon_urls(game, a_icon), str(art.get("slot_label", "圣"))[:1], elem))

    uri_map = await renderer.assets.ensure_many(asset_requests)

    splash_uri = (
        uri_map.get(splash_icon)
        if splash_icon and splash_icon in uri_map
        else build_svg_placeholder(name[:2], elem)
    )

    # Build 6 constellation items (only pass real raster icons, not fallback SVGs)
    const_items: list[dict[str, Any]] = []
    for i in range(6):
        ci = const_icons[i] if i < len(const_icons) else ""
        uri = uri_map.get(ci, "") if ci else ""
        if uri.startswith("data:image/svg+xml"):
            uri = ""
        const_items.append(
            {
                "index": i + 1,
                "unlocked": i < constellation,
                "uri": uri,
            }
        )

    # Build 3 talent items
    talents_ctx: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_talents[:3]):
        t_icon = str(t.get("icon") or (fallback_skill_icons[idx] if idx < len(fallback_skill_icons) else ""))
        t_uri = uri_map.get(t_icon, "") if t_icon else ""
        if t_uri.startswith("data:image/svg+xml"):
            t_uri = ""
        lv = int(t.get("level") or 1)
        bonus_lv = int(t.get("bonus_level") or (3 if lv >= 11 else 0))
        base_lv = int(t.get("base_level") or (lv - bonus_lv))
        talents_ctx.append(
            {
                "label": str(t.get("label") or ""),
                "level": lv,
                "base_level": base_lv,
                "bonus_level": bonus_lv,
                "is_crowned": bool(t.get("is_crowned", base_lv >= 10)),
                "uri": t_uri,
            }
        )

    if weapon_ctx is not None:
        w_icon = str(weapon_ctx.get("icon") or "")
        weapon_ctx["uri"] = (
            uri_map.get(w_icon)
            if w_icon and w_icon in uri_map
            else build_svg_placeholder("武", elem)
        )

    artifacts_ctx: list[dict[str, Any]] = []
    for art in arts_source:
        art_item = dict(art)
        a_icon = str(art.get("icon") or "")
        a_name = str(art.get("name") or "").strip()
        a_slot = str(art.get("slot_label") or "").strip()
        a_set = str(art.get("set_name") or "").strip()
        if (not a_name or a_name == a_slot) and a_set and a_slot:
            art_item["name"] = f"{a_set}·{a_slot[-1]}"
        art_item["uri"] = (
            uri_map.get(a_icon)
            if a_icon and a_icon in uri_map
            else build_svg_placeholder(str(art.get("slot_label", "圣"))[:1], elem)
        )
        artifacts_ctx.append(art_item)

    # Build 8 attribute rows with SVG icons and full base + bonus splits
    hp = float(char.get("hp") or 0.0)
    base_hp = float(char.get("base_hp") or 0.0)
    atk = float(char.get("atk") or 0.0)
    base_atk = float(char.get("base_atk") or 0.0)
    def_v = float(char.get("def") or 0.0)
    base_def = float(char.get("base_def") or 0.0)
    cr = float(char.get("crit_rate") or 0.0)
    cd = float(char.get("crit_dmg") or 0.0)
    em = float(char.get("em") or 0.0)
    er = float(char.get("er") or 100.0)
    dmg_b = float(char.get("dmg_bonus") or 0.0)

    def _w_tag(key: str) -> str:
        w = weights.get(key, 0.0)
        return str(int(round(w * 100))) if w >= 0.4 else ""

    attr_rows: list[dict[str, Any]] = [
        {
            "label": "生命值",
            "svg_path": _ATTR_SVG["hp"],
            "weight_pct": _w_tag("hp_pct"),
            "total": f"{hp:,.0f}",
            "base": f"{base_hp:,.0f}" if base_hp > 0 else "",
            "bonus": f"+{max(0.0, hp - base_hp):,.0f}" if base_hp > 0 else "",
        },
        {
            "label": "攻击力",
            "svg_path": _ATTR_SVG["atk"],
            "weight_pct": _w_tag("atk_pct"),
            "total": f"{atk:,.1f}",
            "base": f"{base_atk:,.1f}" if base_atk > 0 else "",
            "bonus": f"+{max(0.0, atk - base_atk):,.1f}" if base_atk > 0 else "",
        },
        {
            "label": "防御力",
            "svg_path": _ATTR_SVG["def"],
            "weight_pct": _w_tag("def_pct"),
            "total": f"{def_v:,.1f}",
            "base": f"{base_def:,.1f}" if base_def > 0 else "",
            "bonus": f"+{max(0.0, def_v - base_def):,.1f}" if base_def > 0 else "",
        },
    ]

    if game == "hsr":
        attr_rows.append(
            {
                "label": "速度",
                "svg_path": _ATTR_SVG["spd"],
                "weight_pct": "",
                "total": f"{float(char.get('spd') or 0.0):.1f}",
                "base": "",
                "bonus": "",
            }
        )
    else:
        attr_rows.append(
            {
                "label": "元素精通",
                "svg_path": _ATTR_SVG["em"],
                "weight_pct": _w_tag("em"),
                "total": f"{em:.1f}",
                "base": "0.0",
                "bonus": f"+{em:.1f}" if em > 0 else "+0.0",
            }
        )

    attr_rows.extend(
        [
            {
                "label": "暴击率",
                "svg_path": _ATTR_SVG["cr"],
                "weight_pct": _w_tag("crit_rate"),
                "total": f"{cr:.1f}%",
                "base": "5.0%",
                "bonus": f"+{max(0.0, cr - 5.0):.1f}%",
            },
            {
                "label": "暴击伤害",
                "svg_path": _ATTR_SVG["cd"],
                "weight_pct": _w_tag("crit_dmg"),
                "total": f"{cd:.1f}%",
                "base": "50.0%",
                "bonus": f"+{max(0.0, cd - 50.0):.1f}%",
            },
        ]
    )

    if game != "hsr":
        attr_rows.extend(
            [
                {
                    "label": "元素充能",
                    "svg_path": _ATTR_SVG["er"],
                    "weight_pct": _w_tag("er"),
                    "total": f"{er:.1f}%",
                    "base": "100.0%",
                    "bonus": f"+{max(0.0, er - 100.0):.1f}%",
                },
                {
                    "label": str(char.get("dmg_bonus_label") or "伤害加成"),
                    "svg_path": _ATTR_SVG["dmg"],
                    "weight_pct": "",
                    "total": f"{dmg_b:.1f}%",
                    "base": "0.0%",
                    "bonus": f"+{dmg_b:.1f}%",
                },
            ]
        )

    damage_ctx = calculate_character_damage(char) if game == "genshin" else None

    fetched_raw = str(panel.get("fetched_at") or "")
    fetched_at = fetched_raw[:16].replace("T", " ") if fetched_raw else datetime.now().strftime("%Y-%m-%d %H:%M")

    ctx = {
        "game": game,
        "uid": str(panel.get("uid") or ""),
        "nickname": str(panel.get("nickname") or "旅行者"),
        "name": name,
        "element": elem,
        "element_cn": ELEMENT_CN.get(elem, elem),
        "level": int(char.get("level") or 0),
        "fetter": int(char.get("fetter") or 0),
        "constellation": constellation,
        "const_items": const_items,
        "splash_uri": splash_uri,
        "talents": talents_ctx,
        "attr_rows": attr_rows,
        "scoring": scoring,
        "weapon": weapon_ctx,
        "set_bonuses": list(char.get("set_bonuses") or []),
        "set_bonuses_detail": list(char.get("set_bonuses_detail") or []),
        "artifacts": artifacts_ctx,
        "damage": damage_ctx,
        "source": str(panel.get("source") or ("Mihomo" if game == "hsr" else "Enka.Network")),
        "fetched_at": fetched_at,
    }
    return await renderer.render_base64("character_detail.html", ctx, viewport_width=620)


async def render_artifact_detail_card(
    renderer: CardRenderer,
    panel: dict[str, Any],
    char: dict[str, Any],
) -> str:
    """Render `#圣遗物` deep substat & optimization card and return base64 PNG."""
    meta_store = get_metadata_store()
    char = heal_character_equipment(char, meta_store, game=str(panel.get("game", "genshin")))
    cid = str(char.get("id") or "")
    meta = meta_store.get_character(cid)
    name = str(char.get("name") or (meta.name if meta else "未知角色"))
    elem = str(char.get("element") or (meta.element if meta else "Default"))
    rarity = int(char.get("rarity") or (meta.rarity if meta else 5))

    scoring = score_character_artifacts(char)
    asset_requests: list[tuple[str, list[str], str, str]] = []

    avatar_icon = str(char.get("icon") or (meta.icon if meta else ""))
    if avatar_icon:
        asset_requests.append((avatar_icon, _icon_urls("genshin", avatar_icon), name[:2], elem))

    for art in scoring["artifacts"]:
        a_icon = str(art.get("icon") or "")
        if a_icon:
            asset_requests.append((a_icon, _icon_urls("genshin", a_icon), str(art.get("slot_label", "圣"))[:1], elem))

    uri_map = await renderer.assets.ensure_many(asset_requests)
    avatar_uri = (
        uri_map.get(avatar_icon)
        if avatar_icon and avatar_icon in uri_map
        else build_svg_placeholder(name[:2], elem)
    )

    artifacts_ctx: list[dict[str, Any]] = []
    effective_rolls = 0.0
    weakest: dict[str, Any] | None = None
    for art in scoring["artifacts"]:
        item = dict(art)
        a_icon = str(art.get("icon") or "")
        item["rarity"] = int(art.get("rarity") or 5)
        item["uri"] = (
            uri_map.get(a_icon)
            if a_icon and a_icon in uri_map
            else build_svg_placeholder(str(art.get("slot_label", "圣"))[:1], elem)
        )
        for s in art.get("substats") or []:
            if s.get("useful"):
                effective_rolls += float(s.get("rolls") or 0.0)
        if weakest is None or float(item.get("score") or 0.0) < float(weakest.get("score") or 0.0):
            weakest = item
        artifacts_ctx.append(item)

    if weakest is not None:
        advice = (
            f"当前短板部位为【{weakest['slot_label']}】（{weakest['score']}分 {weakest['grade']}），"
            f"建议优先刷取或祝圣之霜定向强化该部位，追求双暴与核心有效词条。"
        )
    else:
        advice = "暂未检测到圣遗物数据，请确认角色已穿戴圣遗物并开启展柜详情。"

    ctx = {
        "uid": str(panel.get("uid") or ""),
        "name": name,
        "element": elem,
        "rarity": rarity,
        "level": int(char.get("level") or 0),
        "avatar_uri": avatar_uri,
        "scoring": scoring,
        "effective_rolls": round(effective_rolls, 1),
        "set_bonuses_detail": list(char.get("set_bonuses_detail") or []),
        "advice": advice,
        "artifacts": artifacts_ctx,
    }
    return await renderer.render_base64("artifact_detail.html", ctx, viewport_width=620)


async def render_calendar_card(
    renderer: CardRenderer,
    *,
    now: datetime | None = None,
    meta_store: GameMetadataStore | None = None,
    announcements: list[dict[str, Any]] | None = None,
) -> str:
    """Render Miao-Plugin style Genshin activity calendar card with official banners & rarity grid."""
    vm = await build_calendar_viewmodel(
        now=now,
        meta_store=meta_store,
        announcements=announcements,
    )

    asset_requests: list[tuple[str, list[str], str, str]] = []
    seen_keys: set[str] = set()

    def _enqueue(key: str, urls: list[str], label: str, elem: str) -> None:
        if key and key not in seen_keys:
            seen_keys.add(key)
            asset_requests.append((key, urls, label, elem))

    # Birthday avatars
    for d in vm["days"]:
        for b in d["birthdays"]:
            _enqueue(b["icon"], _icon_urls("genshin", b["icon"]), b["name"][:2], b["element"])

    # Official announcement banners for Gantt bars
    for bar in vm["bars"]:
        banner_url = str(bar.get("banner") or "")
        if banner_url.startswith(("http://", "https://")):
            b_key = "banner_" + hashlib.md5(banner_url.encode("utf-8")).hexdigest()[:12]
            bar["_banner_key"] = b_key
            _enqueue(b_key, [banner_url], "", "Default")
        else:
            bar["_banner_key"] = ""

    # Talent book icons & characters
    for grp in vm["talent_groups"]:
        book_icon = TALENT_BOOK_ICONS.get(grp["book"], "")
        grp["book_icon"] = book_icon
        grp["color"] = _REGION_COLORS.get(grp["region"], "#38bdf8")
        if book_icon:
            _enqueue(book_icon, _icon_urls("genshin", book_icon), grp["book"][:1], "Geo")
        for c in grp["characters"]:
            _enqueue(c.icon, _icon_urls("genshin", c.icon), c.name[:2], c.element)

    uri_map = await renderer.assets.ensure_many(asset_requests)

    for d in vm["days"]:
        for b in d["birthdays"]:
            meta = (meta_store or get_metadata_store()).get_character(b["id"])
            b["rarity"] = meta.rarity if meta else 5
            b["avatar_uri"] = (
                uri_map.get(b["icon"])
                if b["icon"] in uri_map
                else build_svg_placeholder(b["name"][:2], b["element"])
            )

    for bar in vm["bars"]:
        b_key = bar.get("_banner_key", "")
        uri = uri_map.get(b_key, "") if b_key else ""
        # Only attach actual fetched raster images (not fallback SVG placeholders)
        bar["banner_uri"] = uri if uri.startswith("data:image/png") or uri.startswith("data:image/jpeg") or uri.startswith("data:image/webp") else ""

    rendered_groups: list[dict[str, Any]] = []
    for grp in vm["talent_groups"]:
        b_icon = grp.get("book_icon", "")
        book_uri = uri_map.get(b_icon, "") if b_icon else ""
        if book_uri.startswith("data:image/svg+xml"):
            book_uri = ""
        chars_rendered = [
            {
                "name": c.name,
                "element": c.element,
                "rarity": c.rarity,
                "avatar_uri": (
                    uri_map.get(c.icon)
                    if c.icon in uri_map
                    else build_svg_placeholder(c.name[:2], c.element)
                ),
            }
            for c in grp["characters"]
        ]
        rendered_groups.append(
            {
                "region": grp["region"],
                "book": grp["book"],
                "color": grp["color"],
                "book_uri": book_uri,
                "characters": chars_rendered,
            }
        )
    vm["talent_groups"] = rendered_groups

    return await renderer.render_base64("calendar.html", vm, viewport_width=780)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    if sec <= 0:
        return "已回满"
    hours = sec // 3600
    mins = (sec % 3600) // 60
    return f"约 {hours}小时{mins}分钟 后回满"


async def render_realtime_note_card(
    renderer: CardRenderer,
    note: dict[str, Any],
) -> str:
    """Render `#体力` / `#note` real-time Resin / Trailblaze Power card and return base64 PNG."""
    game = str(note.get("game") or "genshin")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    if game == "hsr":
        cur = int(note.get("stamina") or 0)
        mx = max(1, int(note.get("max_stamina") or 240))
        rec_sec = float(note.get("stamina_recovery_seconds") or 0.0)
        metrics = [
            {
                "label": "后备开拓力",
                "value": f"{int(note.get('reserve_stamina') or 0)} / 2400",
                "sub": "溢出自动储存",
                "style": "gold",
            },
            {
                "label": "每日实训",
                "value": str(note.get("daily_training") or "0/500"),
                "sub": "今日活跃进度",
                "style": "ok" if str(note.get("daily_training", "")).startswith("500") else "",
            },
            {
                "label": "模拟宇宙 / 差分宇宙",
                "value": str(note.get("weekly_rogue") or "0/14000"),
                "sub": "本周积分奖励",
                "style": "",
            },
            {
                "label": "委托派遣",
                "value": f"{len(note.get('expeditions') or [])} 项",
                "sub": "定期收取材料",
                "style": "",
            },
        ]
        stamina_label = "开拓力"
        game_label = "星铁"
    else:
        cur = int(note.get("resin") or 0)
        mx = max(1, int(note.get("max_resin") or 200))
        rec_sec = float(note.get("resin_recovery_seconds") or 0.0)
        comm = str(note.get("completed_commissions") or "0/4")
        claimed = bool(note.get("claimed_commission_reward", False))
        rem_boss = int(note.get("remaining_resin_discounts") or 0)
        max_boss = int(note.get("max_resin_discounts") or 3)
        realm = int(note.get("realm_currency") or 0)
        max_realm = int(note.get("max_realm_currency") or 2400)
        trans_ready = bool(note.get("transformer_ready", False))

        metrics = [
            {
                "label": "每日委托",
                "value": comm,
                "sub": "额外奖励已领取" if claimed else "记得找凯瑟琳领奖",
                "style": "ok" if claimed else "gold",
            },
            {
                "label": "周本减半次数",
                "value": f"剩余 {rem_boss} / {max_boss}",
                "sub": "征讨领域消耗减半",
                "style": "ok" if rem_boss == 0 else "",
            },
            {
                "label": "洞天宝钱",
                "value": f"{realm} / {max_realm}",
                "sub": "尘歌壶信任等阶产出",
                "style": "gold" if realm >= max_realm * 0.85 else "",
            },
            {
                "label": "参量质变仪",
                "value": "已就绪" if trans_ready else "冷却中",
                "sub": "每周可转化素材",
                "style": "gold" if trans_ready else "ok",
            },
        ]
        stamina_label = "原粹树脂"
        game_label = "原神"

    # Fetch expedition icons if present
    raw_exps = note.get("expeditions") or []
    exp_reqs: list[tuple[str, list[str], str, str]] = []
    for idx, exp in enumerate(raw_exps[:5]):
        ic = str(exp.get("icon") or "")
        if ic:
            key = f"exp_{idx}_" + hashlib.md5(ic.encode("utf-8")).hexdigest()[:8]
            exp["_key"] = key
            exp_reqs.append((key, _icon_urls(game, ic), "派", "Default"))
    exp_uri_map = await renderer.assets.ensure_many(exp_reqs) if exp_reqs else {}

    expeditions_ctx: list[dict[str, Any]] = []
    for exp in raw_exps[:5]:
        rem = float(exp.get("remaining_seconds") or 0.0)
        is_done = rem <= 0 or "Finished" in str(exp.get("status") or "")
        expeditions_ctx.append(
            {
                "avatar_uri": exp_uri_map.get(exp.get("_key", ""), ""),
                "is_done": is_done,
                "status_text": "已完成" if is_done else f"剩 {int(rem // 3600)}h{int((rem % 3600) // 60)}m",
            }
        )

    pct = min(100, max(0, int(round((cur / mx) * 100))))
    ctx = {
        "game_label": game_label,
        "uid": str(note.get("uid") or ""),
        "now_str": now_str,
        "stamina_label": stamina_label,
        "current_stamina": cur,
        "max_stamina": mx,
        "stamina_pct": pct,
        "recovery_text": _format_duration(rec_sec),
        "metrics": metrics,
        "expeditions": expeditions_ctx,
    }
    return await renderer.render_base64("realtime_note.html", ctx, viewport_width=620)
