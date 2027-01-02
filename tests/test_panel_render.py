"""Tests for high-readability panel cards, metadata, artifact scoring, cache merge, and calendar."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, Platform, ToolContext
from ggmate.core.storage import AccountStore, Database, PanelCacheStore
from ggmate.plugins.hoyo_query.calendar import (
    CN_TZ,
    _extract_period_from_content,
    _parse_version_open_times,
    build_calendar_viewmodel,
    fetch_official_announcements,
)
from ggmate.plugins.hoyo_query.cards import (
    render_artifact_detail_card,
    render_calendar_card,
    render_character_detail_card,
    render_panel_list_card,
    render_realtime_note_card,
)
from ggmate.plugins.hoyo_query.damage import calculate_character_damage
from ggmate.plugins.hoyo_query.metadata import GameMetadataStore
from ggmate.plugins.hoyo_query.plugin import (
    EnkaGenshinClient,
    HoyoQueryPlugin,
    PlayerPanelInput,
    _format_panel_summary,
)
from ggmate.plugins.hoyo_query.scoring import score_character_artifacts
from ggmate.render.engine import CardRenderer, build_svg_placeholder

SAMPLE_ENKA_PAYLOAD: dict[str, Any] = {
    "playerInfo": {
        "nickname": "提瓦特公务员",
        "level": 60,
        "worldLevel": 9,
        "signature": "要做的事，还有很多...",
        "towerFloorIndex": 12,
        "towerLevelIndex": 3,
    },
    "avatarInfoList": [
        {
            "avatarId": 10000052,  # 雷电将军
            "propMap": {"4001": {"val": "90"}},
            "talentIdList": [521, 522, 523],
            "skillLevelMap": {"10521": 8, "10522": 9, "10525": 10},
            "proudSkillExtraLevelMap": {"5232": 3, "5239": 0},
            "fightPropMap": {
                "1": 12907.0,
                "2000": 18498.0,
                "4": 945.0,
                "2001": 2387.0,
                "7": 789.0,
                "2002": 950.0,
                "20": 0.781,
                "22": 1.640,
                "23": 2.742,
                "28": 82.0,
                "41": 0.696,
            },
            "equipList": [
                {
                    "weapon": {"level": 90, "affixMap": {"113509": 0}},
                    "flat": {
                        "itemType": "ITEM_WEAPON",
                        "icon": "UI_EquipIcon_Pole_Narukami",
                        "weaponStats": [
                            {"appendPropId": "FIGHT_PROP_BASE_ATTACK", "statValue": 608},
                            {"appendPropId": "FIGHT_PROP_CHARGE_EFFICIENCY", "statValue": 55.1},
                        ],
                    },
                },
                {
                    "reliquary": {"level": 21},
                    "flat": {
                        "itemType": "ITEM_RELIQUARY",
                        "equipType": "EQUIP_BRACER",
                        "icon": "UI_RelicIcon_15020_4",
                        "reliquaryMainstat": {"mainPropId": "FIGHT_PROP_HP", "statValue": 4780},
                        "reliquarySubstats": [
                            {"appendPropId": "FIGHT_PROP_CRITICAL", "statValue": 11.7},
                            {"appendPropId": "FIGHT_PROP_CRITICAL_HURT", "statValue": 14.8},
                            {"appendPropId": "FIGHT_PROP_CHARGE_EFFICIENCY", "statValue": 11.0},
                            {"appendPropId": "FIGHT_PROP_DEFENSE", "statValue": 23.0},
                        ],
                    },
                },
                {
                    "reliquary": {"level": 21},
                    "flat": {
                        "itemType": "ITEM_RELIQUARY",
                        "equipType": "EQUIP_NECKLACE",
                        "icon": "UI_RelicIcon_15020_2",
                        "reliquaryMainstat": {"mainPropId": "FIGHT_PROP_ATTACK", "statValue": 311},
                        "reliquarySubstats": [
                            {"appendPropId": "FIGHT_PROP_CRITICAL", "statValue": 12.8},
                            {"appendPropId": "FIGHT_PROP_CRITICAL_HURT", "statValue": 14.0},
                            {"appendPropId": "FIGHT_PROP_ATTACK_PERCENT", "statValue": 9.9},
                            {"appendPropId": "FIGHT_PROP_HP", "statValue": 299.0},
                        ],
                    },
                },
                {
                    "reliquary": {"level": 21},
                    "flat": {
                        "itemType": "ITEM_RELIQUARY",
                        "equipType": "EQUIP_SHOES",
                        "icon": "UI_RelicIcon_15020_5",
                        "reliquaryMainstat": {"mainPropId": "FIGHT_PROP_CHARGE_EFFICIENCY", "statValue": 51.8},
                        "reliquarySubstats": [
                            {"appendPropId": "FIGHT_PROP_CRITICAL", "statValue": 7.4},
                            {"appendPropId": "FIGHT_PROP_CRITICAL_HURT", "statValue": 19.4},
                            {"appendPropId": "FIGHT_PROP_ATTACK_PERCENT", "statValue": 5.3},
                            {"appendPropId": "FIGHT_PROP_DEFENSE_PERCENT", "statValue": 7.3},
                        ],
                    },
                },
                {
                    "reliquary": {"level": 21},
                    "flat": {
                        "itemType": "ITEM_RELIQUARY",
                        "equipType": "EQUIP_RING",
                        "icon": "UI_RelicIcon_15020_1",
                        "reliquaryMainstat": {"mainPropId": "FIGHT_PROP_ELEC_ADD_HURT", "statValue": 46.6},
                        "reliquarySubstats": [
                            {"appendPropId": "FIGHT_PROP_CRITICAL", "statValue": 10.5},
                            {"appendPropId": "FIGHT_PROP_CRITICAL_HURT", "statValue": 21.0},
                            {"appendPropId": "FIGHT_PROP_CHARGE_EFFICIENCY", "statValue": 5.8},
                            {"appendPropId": "FIGHT_PROP_HP_PERCENT", "statValue": 4.7},
                        ],
                    },
                },
                {
                    "reliquary": {"level": 21},
                    "flat": {
                        "itemType": "ITEM_RELIQUARY",
                        "equipType": "EQUIP_DRESS",
                        "icon": "UI_RelicIcon_15020_3",
                        "reliquaryMainstat": {"mainPropId": "FIGHT_PROP_CRITICAL", "statValue": 31.1},
                        "reliquarySubstats": [
                            {"appendPropId": "FIGHT_PROP_CRITICAL_HURT", "statValue": 24.9},
                            {"appendPropId": "FIGHT_PROP_ATTACK_PERCENT", "statValue": 10.5},
                            {"appendPropId": "FIGHT_PROP_CHARGE_EFFICIENCY", "statValue": 11.7},
                            {"appendPropId": "FIGHT_PROP_DEFENSE", "statValue": 19.0},
                        ],
                    },
                },
            ],
        },
        {
            "avatarId": 10000060,  # 夜兰 (previously unrecognized!)
            "propMap": {"4001": {"val": "90"}},
            "talentIdList": [601],
            "fightPropMap": {
                "1": 14450.0,
                "2000": 32251.0,
                "4": 786.0,
                "2001": 1215.0,
                "7": 548.0,
                "2002": 650.0,
                "20": 0.915,
                "22": 2.113,
                "23": 1.59,
                "28": 21.0,
                "42": 0.466,
            },
        },
        {
            "avatarId": 10000022,  # 温迪 (previously unrecognized!)
            "propMap": {"4001": {"val": "90"}},
            "fightPropMap": {
                "2000": 17598.0,
                "2001": 1032.0,
                "2002": 750.0,
                "20": 0.334,
                "22": 0.554,
                "23": 1.84,
                "28": 771.6,
            },
        },
    ],
}


def test_metadata_resolves_previously_unknown_ids_and_aliases(tmp_path: Path) -> None:
    store = GameMetadataStore(meta_dir=tmp_path)
    assert store.get_character("10000022").name == "温迪"  # type: ignore[union-attr]
    assert store.get_character("10000060").name == "夜兰"  # type: ignore[union-attr]
    assert store.get_character("10000125").name == "少女"  # type: ignore[union-attr]
    assert store.get_character("10000149").name == "安娜丝塔夏"  # type: ignore[union-attr]
    assert store.get_character("10000149").element == "Cryo"  # type: ignore[union-attr]
    assert store.get_character("10000149").icon == "UI_AvatarIcon_Anastasya"  # type: ignore[union-attr]
    assert store.get_character("10000136").name == "米提亚"  # type: ignore[union-attr]
    assert store.get_character("10000137").name == "瓦列里"  # type: ignore[union-attr]
    assert store.get_character("10000137").element == "Electro"  # type: ignore[union-attr]
    assert store.get_character("10000123").name == "杜林"  # type: ignore[union-attr]
    assert store.get_character("10000150").name == "奥黛塔"  # type: ignore[union-attr]
    assert store.resolve_character_name("安娜斯塔夏").id == "10000149"  # type: ignore[union-attr]

    assert store.resolve_character_name("雷神").id == "10000052"  # type: ignore[union-attr]
    assert store.resolve_character_name("夜天后").id == "10000060"  # type: ignore[union-attr]
    assert store.resolve_character_name("龙王").id == "10000087"  # type: ignore[union-attr]

    groups = store.get_characters_for_talent_weekday(4)  # Friday -> day_group 2
    assert len(groups) >= 5
    assert any(g["region"] == "璃月" and g["book"] == "勤劳" for g in groups)
    # 挪德卡莱「乐园」与至冬「坚忍」均为周二/周五/周日
    nod_paradise = next((g for g in groups if g["region"] == "挪德卡莱" and g["book"] == "乐园"), None)
    assert nod_paradise is not None
    assert {"尼可", "奈芙尔", "爱诺", "叶洛亚"} <= {c.name for c in nod_paradise["characters"]}
    snez_endure = next((g for g in groups if g["region"] == "至冬" and g["book"] == "坚忍"), None)
    assert snez_endure is not None
    assert {"沃雅妮莎", "阿罗夏"} <= {c.name for c in snez_endure["characters"]}
    # 周六：挪德卡莱「浪迹」与至冬「荣光」
    sat_groups = store.get_characters_for_talent_weekday(5)
    assert any(g["region"] == "挪德卡莱" and g["book"] == "浪迹" for g in sat_groups)
    snez_glory = next((g for g in sat_groups if g["region"] == "至冬" and g["book"] == "荣光"), None)
    assert snez_glory is not None
    assert {"达妮卡", "瓦列里", "薇斯纳"} <= {c.name for c in snez_glory["characters"]}
    # 周一：挪德卡莱「月光」与至冬「慈爱」
    mon_groups = store.get_characters_for_talent_weekday(0)
    nod_moon = next((g for g in mon_groups if g["region"] == "挪德卡莱" and g["book"] == "月光"), None)
    assert nod_moon is not None
    assert {"菈乌玛", "少女"} <= {c.name for c in nod_moon["characters"]}
    snez_love = next((g for g in mon_groups if g["region"] == "至冬" and g["book"] == "慈爱"), None)
    assert snez_love is not None
    assert {"安娜丝塔夏", "米提亚", "奥黛塔"} <= {c.name for c in snez_love["characters"]}
    # 蒙德·诗文含杜林；纳塔书本名称为「焚燔」
    wed_groups = store.get_characters_for_talent_weekday(2)
    mond_story = next((g for g in wed_groups if g["region"] == "蒙德" and g["book"] == "诗文"), None)
    assert mond_story is not None and "杜林" in {c.name for c in mond_story["characters"]}
    tue_groups = store.get_characters_for_talent_weekday(1)
    assert any(g["region"] == "纳塔" and g["book"] == "焚燔" for g in tue_groups)


def test_calendar_announcement_period_prefers_body_over_display_window() -> None:
    api_start = datetime(2026, 12, 31, 16, 0, tzinfo=CN_TZ)
    api_end = datetime(2027, 1, 26, 14, 59, tzinfo=CN_TZ)
    wish_html = "〓祈愿介绍〓 祈愿时间 概率提升角色（5星） 2027/01/05 18:00 ~ 2027/01/26 14:59"
    start, end = _extract_period_from_content(wish_html, "gacha", api_start=api_start, api_end=api_end)
    assert start == datetime(2027, 1, 5, 18, 0, tzinfo=CN_TZ)
    assert end == datetime(2027, 1, 26, 14, 59, tzinfo=CN_TZ)

    # "版本更新后" 通过版本更新说明解析（06:00 开始 + 预计5小时 = 11:00）
    entries = [
        ("「她所眷爱的世界」7.3版本更新说明", "〓更新时间〓 2026/12/16 06:00 开始，预计5个小时完成。"),
    ]
    opens = _parse_version_open_times(entries)
    assert opens["7.3"] == datetime(2026, 12, 16, 11, 0, tzinfo=CN_TZ)
    # 维护时长不带「个」时同样换算
    opens_no_unit = _parse_version_open_times(
        [("7.4版本更新说明", "更新时间：2027/01/07 06:00，预计5小时完成")]
    )
    assert opens_no_unit["7.4"] == datetime(2027, 1, 7, 11, 0, tzinfo=CN_TZ)
    old_html = "〓祈愿介绍〓 祈愿时间 概率提升角色 7.3版本更新后 ~ 2027/01/05 17:59"
    s2, e2 = _extract_period_from_content(
        old_html,
        "gacha",
        api_start=datetime(2026, 12, 14, 12, 0, tzinfo=CN_TZ),
        api_end=datetime(2027, 1, 5, 17, 59, tzinfo=CN_TZ),
        version_open_times=opens,
    )
    assert s2 == datetime(2026, 12, 16, 11, 0, tzinfo=CN_TZ)
    assert e2 == datetime(2027, 1, 5, 17, 59, tzinfo=CN_TZ)

    # 活动公告取「整体活动时间」而非子阶段/爆发期
    event_html = "活动时间 整体活动时间： 2026/12/23 10:00 ~ 2027/01/26 03:59 紊乱爆发期： 2026/12/23 10:00 ~ 2027/01/02 03:59"
    s3, e3 = _extract_period_from_content(
        event_html,
        "event",
        api_start=datetime(2026, 12, 21, 12, 0, tzinfo=CN_TZ),
        api_end=datetime(2027, 1, 26, 3, 59, tzinfo=CN_TZ),
    )
    assert s3 == datetime(2026, 12, 23, 10, 0, tzinfo=CN_TZ)
    # 表格型活动时间取前两个日期
    table_html = "活动时间 活动内容 开启时间 结束时间 第一阶段 2026/12/31 10:00 2027/01/18 03:59 第二阶段 2027/01/02 04:00"
    s4, e4 = _extract_period_from_content(
        table_html,
        "event",
        api_start=datetime(2026, 12, 29, 12, 0, tzinfo=CN_TZ),
        api_end=datetime(2027, 1, 18, 3, 59, tzinfo=CN_TZ),
    )
    assert s4 == datetime(2026, 12, 31, 10, 0, tzinfo=CN_TZ)
    assert e4 == datetime(2027, 1, 18, 3, 59, tzinfo=CN_TZ)
    # 无法解析时回退公告接口时间
    fallback = _extract_period_from_content("无时间信息", "event", api_start=api_start, api_end=api_end)
    assert fallback == (api_start, api_end)


@pytest.mark.asyncio
async def test_calendar_fetch_skips_game_notices_and_keeps_all_bars(tmp_path: Path) -> None:
    ann_list = {
        "data": {
            "list": [
                {
                    "type_id": 2,
                    "type_label": "游戏公告",
                    "list": [
                        {
                            "ann_id": 1,
                            "title": "游戏更新修复与优化说明",
                            "start_time": "2026-12-31 10:00:00",
                            "end_time": "2027-01-20 10:00:00",
                            "banner": "",
                        },
                        {
                            "ann_id": 2,
                            "title": "7.3版本更新说明",
                            "start_time": "2026-12-31 10:00:00",
                            "end_time": "2027-01-20 10:00:00",
                            "banner": "",
                        },
                    ],
                },
                {
                    "type_id": 1,
                    "type_label": "活动公告",
                    "list": [
                        {
                            "ann_id": 3,
                            "title": "「风之歌与花之名」活动",
                            "start_time": "2026-12-31 10:00:00",
                            "end_time": "2027-01-20 10:00:00",
                            "banner": "",
                        },
                        {
                            "ann_id": 4,
                            "title": "「炽天的默想曲」祈愿",
                            "start_time": "2026-12-31 10:00:00",
                            "end_time": "2027-01-20 10:00:00",
                            "banner": "",
                        },
                        {
                            "ann_id": 5,
                            "title": "「巡历雪境，凝铸锋锐」活动：新手自选邀请「奔行世间」常驻祈愿5星角色",
                            "start_time": "2026-12-31 10:00:00",
                            "end_time": "2027-01-20 10:00:00",
                            "banner": "",
                        },
                    ],
                },
            ]
        }
    }
    ann_content = {
        "data": {
            "list": [
                {
                    "ann_id": 2,
                    "title": "7.3版本更新说明",
                    "content": "〓更新时间〓 2026/12/31 06:00 开始，预计5个小时完成。",
                },
                {
                    "ann_id": 4,
                    "title": "「炽天的默想曲」祈愿",
                    "content": "〓祈愿介绍〓 祈愿时间 概率提升角色 7.3版本更新后 ~ 2027/01/20 14:59",
                },
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "getAnnContent" in str(request.url):
            return httpx.Response(200, json=ann_content)
        return httpx.Response(200, json=ann_list)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        anns = await fetch_official_announcements(http_client=client)

    titles = [a["title"] for a in anns]
    assert "游戏更新修复与优化说明" not in titles
    assert "7.3版本更新说明" not in titles
    assert "「风之歌与花之名」活动" in titles
    # 游戏公告虽不进日历，但其正文仍用于换算「X.Y版本更新后」（06:00 + 5h）
    wish = next(a for a in anns if "炽天的默想曲" in a["title"])
    assert wish["category"] == "gacha"
    assert wish["start"] == datetime(2026, 12, 31, 11, 0, tzinfo=CN_TZ)
    # 标题带「活动：」的祈愿邀请福利活动归为活动，不误判成祈愿卡池
    newbie = next(a for a in anns if "巡历雪境" in a["title"])
    assert newbie["category"] == "event"

    now = datetime(2027, 1, 2, 12, 0, tzinfo=CN_TZ)
    many = [
        {
            "title": f"活动{i}",
            "category": "event",
            "start": now - timedelta(hours=1),
            "end": now + timedelta(days=2),
            "banner": "",
        }
        for i in range(25)
    ]
    vm = await build_calendar_viewmodel(
        now=now,
        meta_store=GameMetadataStore(meta_dir=tmp_path),
        announcements=many,
    )
    # 不再按 18 条截断：25 条窗口内公告全部保留
    assert sum(1 for b in vm["bars"] if b["title"].startswith("活动")) == 25


def test_enka_parse_and_artifact_scoring(tmp_path: Path) -> None:
    client = EnkaGenshinClient(meta_store=GameMetadataStore(meta_dir=tmp_path))
    parsed = client.parse_showcase("104724563", SAMPLE_ENKA_PAYLOAD)

    assert parsed["nickname"] == "提瓦特公务员"
    assert len(parsed["characters"]) == 3
    raiden = parsed["characters"][0]
    assert raiden["name"] == "雷电将军"
    assert raiden["element"] == "Electro"
    assert raiden["constellation"] == 3
    assert raiden["weapon"] is not None
    assert raiden["weapon"]["level"] == 90
    assert raiden["weapon"]["refinement"] == 1
    assert len(raiden["artifacts"]) == 5
    assert all(a["level"] == 20 for a in raiden["artifacts"])

    scored = score_character_artifacts(raiden)
    assert scored["total_score"] >= 200.0
    assert scored["total_grade"] in {"SSS", "ACE", "MAX"}
    # Useful substats (CR/CD/ER/ATK%) highlighted, flat DEF muted
    flower_subs = scored["artifacts"][0]["substats"]
    def_sub = next(s for s in flower_subs if s["key"] == "def_flat")
    cr_sub = next(s for s in flower_subs if s["key"] == "crit_rate")
    assert cr_sub["useful"] is True
    assert def_sub["useful"] is False

    # Plain-text fallback must NOT emit Markdown tables
    summary = _format_panel_summary(parsed)
    assert "|---|" not in summary
    assert "雷电将军" in summary
    assert "夜兰" in summary
    assert "温迪" in summary


@pytest.mark.asyncio
async def test_enka_mirror_fallback_and_panel_cache_merge(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "enka.network" in str(request.url):
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, json=SAMPLE_ENKA_PAYLOAD)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        client = EnkaGenshinClient(
            base_url="https://enka.network",
            fallback_urls=["https://profile.microgg.cn"],
            meta_store=GameMetadataStore(meta_dir=tmp_path),
            http_client=http_client,
        )
        raw = await client.fetch_uid("104724563")
        assert len(calls) == 2
        assert client.last_source == "MiniGG-Api"
        parsed = client.parse_showcase("104724563", raw)

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'panel.db'}")
    await db.init_db()
    store = PanelCacheStore(db)
    try:
        merged1 = await store.merge_panel(parsed)
        assert len(merged1["characters"]) == 3
        assert len(merged1["updated_ids"]) == 3

        # Second refresh only contains 1 new character -> old 3 should remain merged (total 4)
        second_panel = dict(parsed)
        second_panel["characters"] = [
            {
                "id": "10000046",
                "name": "胡桃",
                "element": "Pyro",
                "level": 90,
                "constellation": 1,
                "hp": 31000.0,
                "atk": 1650.0,
                "def": 876.0,
                "crit_rate": 80.0,
                "crit_dmg": 238.5,
                "em": 240.0,
                "er": 107.0,
            }
        ]
        merged2 = await store.merge_panel(second_panel)
        assert len(merged2["characters"]) == 4
        assert merged2["characters"][0]["id"] == "10000046"
        assert merged2["updated_ids"] == ["10000046"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_calendar_viewmodel_and_html_templates(tmp_path: Path) -> None:
    now = datetime(2027, 1, 1, 20, 18, tzinfo=CN_TZ)
    sample_anns = [
        {
            "title": "「极夜初晓时」祈愿：安娜丝塔夏概率UP",
            "category": "gacha",
            "start": now - timedelta(days=5),
            "end": now + timedelta(days=4),
            "banner": "",
        },
        {
            "title": "「风之歌与花之名」活动",
            "category": "event",
            "start": now - timedelta(days=2),
            "end": now + timedelta(days=10),
            "banner": "",
        },
    ]
    vm = await build_calendar_viewmodel(
        now=now,
        meta_store=GameMetadataStore(meta_dir=tmp_path),
        announcements=sample_anns,
    )
    assert len(vm["days"]) == 13
    assert any(d["is_today"] for d in vm["days"])
    assert len(vm["bars"]) >= 3
    for bar in vm["bars"]:
        assert 0.0 <= bar["left_pct"] <= 100.0
        assert bar["width_pct"] > 0.0

    # Render HTML templates without launching Chromium
    renderer = CardRenderer(enabled=True, assets_dir=tmp_path / "assets")
    for d in vm["days"]:
        for b in d["birthdays"]:
            b["avatar_uri"] = build_svg_placeholder(b["name"], b["element"])
    for grp in vm["talent_groups"]:
        grp["characters"] = [
            {"name": c.name, "avatar_uri": build_svg_placeholder(c.name, c.element)}
            for c in grp["characters"]
        ]
    html_out = renderer.render_html("calendar.html", vm)
    assert "#原神活动日历" in html_out
    assert "极夜初晓时" in html_out


@pytest.mark.asyncio
async def test_plugin_commands_and_tool_attach_outbound_images(tmp_path: Path) -> None:
    class FakeRenderer(CardRenderer):
        @property
        def is_available(self) -> bool:
            return True

        async def render_base64(
            self,
            template_name: str,
            context: dict[str, Any],
            *,
            viewport_width: int = 680,
            selector: str = "#container",
        ) -> str:
            # Verify template renders cleanly without Jinja errors
            rendered_html = self.render_html(template_name, context)
            assert "<div id=\"container\"" in rendered_html
            return base64.b64encode(b"\x89PNG\r\n\x1a\nfake-png").decode("ascii")

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'cmd.db'}")
    await db.init_db()
    account_store = AccountStore(db, "test-secret")
    await account_store.bind_account(
        platform="onebot_v11",
        user_id="u1",
        game="genshin",
        uid="104724563",
        cookie="",
    )
    panel_cache = PanelCacheStore(db)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=SAMPLE_ENKA_PAYLOAD)

    class _DummyRegistry:
        services = {"account_store": account_store, "panel_cache": panel_cache}

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        enka = EnkaGenshinClient(
            meta_store=GameMetadataStore(meta_dir=tmp_path),
            http_client=http_client,
        )
        renderer = FakeRenderer(enabled=True, assets_dir=tmp_path / "assets")
        # Avoid real network calls in AssetCache during unit test
        async def _fake_ensure_many(items: Any) -> dict[str, str]:
            return {k: build_svg_placeholder(lbl, elem) for k, _, lbl, elem in items}

        renderer.assets.ensure_many = _fake_ensure_many  # type: ignore[method-assign]

        plugin = HoyoQueryPlugin(
            registry=_DummyRegistry(),
            enka_client=enka,
            renderer=renderer,
            panel_cache=panel_cache,
            meta_store=GameMetadataStore(meta_dir=tmp_path),
        )
        event = MessageEvent(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="g1",
            user_id="u1",
            raw_text="#角色面板",
        )
        ctx = ToolContext(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="g1",
            user_id="u1",
        )

        # 1. `#角色面板` with no args uses bound UID and returns OutboundMessage with PNG
        out = await plugin.cmd_uid(event, "", ctx)
        assert isinstance(out, OutboundMessage)
        assert any(s.type == "image" and s.base64_data for s in out.segments)

        # 2. `#面板 雷神` renders single-character detail card (image-only)
        out_detail = await plugin.cmd_uid(event, "雷神", ctx)
        assert isinstance(out_detail, OutboundMessage)
        assert len(out_detail.segments) == 1
        assert out_detail.segments[0].type == "image" and out_detail.segments[0].base64_data
        assert out_detail.text == ""

        # 3. Agent tool attaches `_outbound_images` and `render_note`
        tool_res = await plugin.tool_query_player_panel(
            PlayerPanelInput(uid="", game="genshin", character="雷神"),
            ctx=ctx,
        )
        assert "_outbound_images" in tool_res
        assert len(tool_res["_outbound_images"]) == 1
        assert tool_res["image_only_default"] is True
        assert "Do NOT output a Markdown table" in tool_res["render_note"]
        assert tool_res["focused_character"] == "雷电将军"

        # 4. Calendar card helper renders cleanly
        cal_b64 = await render_calendar_card(renderer, meta_store=GameMetadataStore(meta_dir=tmp_path), announcements=[])
        assert cal_b64
        list_b64 = await render_panel_list_card(renderer, await plugin.fetch_panel("104724563"))
        assert list_b64
        detail_b64 = await render_character_detail_card(
            renderer,
            await plugin.fetch_panel("104724563"),
            (await plugin.fetch_panel("104724563"))["characters"][0],
        )
        assert detail_b64

        # 5. `#圣遗物 雷神` renders deep artifact breakdown card
        out_art = await plugin.cmd_artifact(event, "雷神", ctx)
        assert isinstance(out_art, OutboundMessage)
        assert any(s.type == "image" and s.base64_data for s in out_art.segments)
        art_b64 = await render_artifact_detail_card(
            renderer,
            await plugin.fetch_panel("104724563"),
            (await plugin.fetch_panel("104724563"))["characters"][0],
        )
        assert art_b64

        # 6. Realtime note card renders cleanly
        note_b64 = await render_realtime_note_card(
            renderer,
            {
                "game": "genshin",
                "uid": "104724563",
                "resin": 168,
                "max_resin": 200,
                "resin_recovery_seconds": 15360,
                "completed_commissions": "4/4",
                "claimed_commission_reward": True,
                "remaining_resin_discounts": 1,
                "max_resin_discounts": 3,
                "realm_currency": 2160,
                "max_realm_currency": 2400,
                "transformer_ready": True,
            },
        )
        assert note_b64

    await db.close()


def test_damage_calculator_and_weapon_set_resolution(tmp_path: Path) -> None:
    client = EnkaGenshinClient(meta_store=GameMetadataStore(meta_dir=tmp_path))
    parsed = client.parse_showcase("104724563", SAMPLE_ENKA_PAYLOAD)
    raiden = parsed["characters"][0]

    # Offline weapon name & artifact set resolution (no English Pole_Narukami leak)
    assert raiden["weapon"]["name"] == "薙草之稻光"
    assert raiden["weapon"]["effect_summary"]
    assert any("绝缘之旗印" in s for s in raiden["set_bonuses"])

    # Dedicated Raiden C3 damage calculation
    dmg = calculate_character_damage(raiden)
    assert dmg["is_dedicated"] is True
    assert dmg["enemy_lv"] == 103
    assert len(dmg["rows"]) >= 4
    # C3 Raiden full-resolve Q initial slash crit should be well over 100,000
    q_crit = int(dmg["rows"][0]["crit_dmg"].replace(",", ""))
    assert q_crit > 100000

    # Dedicated model now covers Venti too (100% roster coverage)
    venti = parsed["characters"][2]
    dmg_venti = calculate_character_damage(venti)
    assert dmg_venti["is_dedicated"] is True
    assert len(dmg_venti["rows"]) >= 3

    # Unknown future character still falls back cleanly to generic estimator
    unknown_char = dict(venti, name="未知未来角色")
    dmg_unknown = calculate_character_damage(unknown_char)
    assert dmg_unknown["is_dedicated"] is False
    assert len(dmg_unknown["rows"]) >= 3


def test_all_metadata_characters_have_dedicated_damage_model(tmp_path: Path) -> None:
    store = GameMetadataStore(meta_dir=tmp_path)
    missing: list[str] = []
    for meta in store.characters.values():
        sample_char = {
            "name": meta.name,
            "element": meta.element,
            "level": 90,
            "constellation": 0,
            "hp": 22000.0,
            "atk": 2000.0,
            "base_atk": 900.0,
            "def": 1400.0,
            "em": 240.0,
            "er": 150.0,
            "crit_rate": 70.0,
            "crit_dmg": 180.0,
            "dmg_bonus": 46.6,
            "talents": [{"level": 10}, {"level": 10}, {"level": 10}],
            "artifacts": [],
            "weapon": {"name": "", "refinement": 1},
        }
        dmg = calculate_character_damage(sample_char)
        if not dmg["is_dedicated"]:
            missing.append(meta.name)
        assert len(dmg["rows"]) >= 2, f"{meta.name} returned too few damage rows"
        for row in dmg["rows"]:
            assert int(row["crit_dmg"].replace(",", "")) > 0, f"{meta.name} -> {row['title']} was 0"
    assert not missing, f"Characters missing dedicated damage spec: {missing}"


def test_lunar_and_stellar_reaction_damage_mechanics() -> None:
    # 1. Lunar reaction (6.x): ignores standard elemental DMG bonus, scales with EM + Crit + Lunar sets
    base_columbina = {
        "name": "少女",
        "element": "Hydro",
        "level": 100,
        "constellation": 2,
        "hp": 40360.0,
        "atk": 1030.0,
        "def": 800.0,
        "em": 320.0,
        "er": 140.0,
        "crit_rate": 55.0,
        "crit_dmg": 240.0,
        "dmg_bonus": 0.0,
        "talents": [{"level": 10}, {"level": 10}, {"level": 10}],
        "artifacts": [{"set_name": "穹境示现之夜"} for _ in range(4)],
        "weapon": {"name": "", "refinement": 1},
    }
    res_no_goblet = calculate_character_damage(base_columbina)
    res_with_goblet = calculate_character_damage(dict(base_columbina, dmg_bonus=100.0))
    assert res_no_goblet["is_dedicated"] is True
    # Row 0 is Lunar-Bloom direct hit: immune to standard elemental DMG% goblet
    assert res_no_goblet["rows"][0]["crit_dmg"] == res_with_goblet["rows"][0]["crit_dmg"]
    assert int(res_no_goblet["rows"][0]["crit_dmg"].replace(",", "")) > int(
        res_no_goblet["rows"][0]["avg_dmg"].replace(",", "")
    )

    # 2. Stellar reaction (7.x): Lv.100 Mitia Star-Superconduct scales with EM + Crit + signature weapon
    mitia = {
        "name": "米提亚",
        "element": "Electro",
        "level": 100,
        "constellation": 2,
        "hp": 17538.0,
        "atk": 1381.0,
        "def": 1038.0,
        "em": 708.4,
        "er": 118.1,
        "crit_rate": 61.0,
        "crit_dmg": 288.4,
        "dmg_bonus": 0.0,
        "talents": [{"level": 10}, {"level": 10}, {"level": 8}],
        "artifacts": [],
        "weapon": {"name": "秘星典谕", "refinement": 1},
    }
    res_mitia = calculate_character_damage(mitia)
    assert res_mitia["is_dedicated"] is True
    assert "星超导" in res_mitia["rows"][0]["title"]
    crit_v = int(res_mitia["rows"][0]["crit_dmg"].replace(",", ""))
    avg_v = int(res_mitia["rows"][0]["avg_dmg"].replace(",", ""))
    assert crit_v > avg_v > 50000


def test_audit_regressions_c3_talent_heal_bonus_alias_and_offline_sets(tmp_path: Path) -> None:
    store = GameMetadataStore(meta_dir=tmp_path)
    # 1. Offline 6.x lunar artifact sets resolve without network
    assert store.resolve_artifact_set("UI_RelicIcon_15041_4")[0] == "穹境示现之夜"
    assert store.resolve_artifact_set("UI_RelicIcon_15042_4")[0] == "纺月的夜歌"
    # 4-star 6.x characters marked as 4-star
    assert store.get_character("10000121").rarity == 4
    assert store.get_character("10000127").rarity == 4

    # 2. C3 Raiden (+3 on Q, single extra entry) assigns bonus_level=3 to Q (index 2), NOT E (index 1)
    c3_raiden_payload = {
        "playerInfo": {"nickname": "Test", "level": 60},
        "avatarInfoList": [
            {
                "avatarId": 10000052,
                "propMap": {"4001": {"val": "90"}},
                "talentIdList": [521, 522, 523],
                "fightPropMap": {
                    "26": 0.359,  # Healing Bonus test
                    "2000": 18000,
                    "2001": 2200,
                    "20": 0.7,
                    "22": 1.6,
                    "23": 2.7,
                },
                "skillLevelMap": {"10521": 8, "10522": 9, "10525": 10},
                "proudSkillExtraLevelMap": {"5239": 3},
                "equipList": [],
            }
        ],
    }
    parsed = EnkaGenshinClient(meta_store=store).parse_showcase("104724563", c3_raiden_payload)
    raiden = parsed["characters"][0]
    assert raiden["heal_bonus"] == 35.9
    assert raiden["talents"][1]["bonus_level"] == 0
    assert raiden["talents"][1]["level"] == 9
    assert raiden["talents"][2]["bonus_level"] == 3
    assert raiden["talents"][2]["level"] == 13

    # 3. Heal bonus affects healer output
    kokomi_no_hb = {
        "name": "珊瑚宫心海",
        "element": "Hydro",
        "level": 90,
        "hp": 40000.0,
        "atk": 1200.0,
        "heal_bonus": 0.0,
        "talents": [{"level": 8}, {"level": 10}, {"level": 8}],
    }
    kokomi_with_hb = dict(kokomi_no_hb, heal_bonus=35.9)
    h0 = int(calculate_character_damage(kokomi_no_hb)["rows"][0]["avg_dmg"].replace(",", ""))
    h1 = int(calculate_character_damage(kokomi_with_hb)["rows"][0]["avg_dmg"].replace(",", ""))
    assert h1 > h0

    # 4. Alias normalization ("哥伦比娅" -> "少女") and pure buff row for Bennett
    alias_res = calculate_character_damage({"name": "哥伦比娅", "hp": 38000, "em": 260, "crit_rate": 60, "crit_dmg": 200})
    assert alias_res["is_dedicated"] is True
    assert "少女" in alias_res["rule_label"]

    bennett_res = calculate_character_damage(
        {"name": "班尼特", "base_atk": 865.0, "atk": 1400.0, "hp": 28000.0, "talents": [{"level": 6}, {"level": 9}, {"level": 13}]}
    )
    assert bennett_res["rows"][0]["is_non_crit"] is True
    assert int(bennett_res["rows"][0]["avg_dmg"].replace(",", "")) > 1000


@pytest.mark.asyncio
async def test_cookieless_bind_uid_and_panel_resolution(tmp_path: Path) -> None:
    from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, Platform
    from ggmate.core.plugin_sdk import PluginRegistry, ToolContext
    from ggmate.core.storage import AccountStore

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'bind_uid.db'}")
    await db.init_db()
    account_store = AccountStore(db, secret_key="test-secret-key")
    registry = PluginRegistry()
    registry.services["account_store"] = account_store

    plugin = HoyoQueryPlugin(
        registry=registry,
        meta_store=GameMetadataStore(meta_dir=tmp_path),
    )
    registry.register(plugin)

    async def _fake_fetch_panel(uid: str, game: str = "genshin") -> dict:
        return EnkaGenshinClient(meta_store=GameMetadataStore(meta_dir=tmp_path)).parse_showcase(
            uid, SAMPLE_ENKA_PAYLOAD
        )

    seen_char_queries: list[str] = []

    async def _fake_render_panel(
        panel: dict, character_query: str = ""
    ) -> tuple[str | None, dict | None]:
        seen_char_queries.append(character_query)
        return "ZmFrZS1wbmc=", None

    plugin.fetch_panel = _fake_fetch_panel  # type: ignore[method-assign]
    plugin._try_render_panel_image = _fake_render_panel  # type: ignore[method-assign]

    ev = MessageEvent(
        platform=Platform.ONEBOT_V11,
        bot_id="bot1",
        chat_type=ChatType.GROUP,
        channel_id="group_100",
        user_id="user_42",
        text="#绑定104724563",
    )
    ctx = ToolContext(
        platform=ev.platform,
        bot_id=ev.bot_id,
        chat_type=ev.chat_type,
        channel_id=ev.channel_id,
        user_id=ev.user_id,
    )

    try:
        # 1. Compact group command '#绑定104724563' matches and binds without cookie
        bind_spec = next(c for c in registry.commands if c.name == "绑定")
        m = bind_spec.pattern.match("绑定104724563")
        assert m is not None
        raw_args = m.group(1).strip()
        assert raw_args == "104724563"

        reply = await plugin.cmd_bind_uid(ev, raw_args, ctx)
        assert "104724563" in reply
        assert "免 Cookie" in reply

        rec = await account_store.get_account(
            platform="onebot_v11", user_id="user_42", game="genshin"
        )
        assert rec is not None
        assert rec.uid == "104724563"
        assert rec.region == "cn"
        assert rec.cookie is None
        assert rec.auto_checkin is False
        assert await account_store.list_auto_checkin_accounts() == []

        # 2. Subsequent '#面板' with no UID automatically uses bound UID
        out = await plugin.cmd_uid(ev, "", ctx)
        assert isinstance(out, OutboundMessage)
        assert out.text == ""
        assert len(out.segments) == 1

        # 3. HSR overseas UID binding
        reply_hsr = await plugin.cmd_bind_uid(ev, "800012345 hsr", ctx)
        assert "星穹铁道" in reply_hsr
        assert "国际服" in reply_hsr
        rec_hsr = await account_store.get_account(
            platform="onebot_v11", user_id="user_42", game="hsr"
        )
        assert rec_hsr is not None
        assert rec_hsr.uid == "800012345"
        assert rec_hsr.region == "os"

        # 4. Existing cookie + auto_checkin preserved when re-binding same UID without cookie
        await account_store.bind_account(
            platform="onebot_v11",
            user_id="user_42",
            game="genshin",
            uid="104724563",
            cookie="ltuid=1; ltoken=abc",
            auto_checkin=True,
        )
        await plugin.cmd_bind_uid(ev, "104724563", ctx)
        rec_after = await account_store.get_account(
            platform="onebot_v11", user_id="user_42", game="genshin"
        )
        assert rec_after is not None
        assert rec_after.cookie == "ltuid=1; ltoken=abc"
        assert rec_after.auto_checkin is True

        # 5. Invalid input returns usage help
        bad_reply = await plugin.cmd_bind_uid(ev, "not_a_uid", ctx)
        assert "用法：#绑定 <UID>" in bad_reply

        # 6. Suffix form '#火神面板' hits the fast path (image-only, no AI fallback)
        from ggmate.config import GuardConfig, RouterConfig
        from ggmate.core.guard import Guard
        from ggmate.core.router import HybridRouter

        panel_spec = next(c for c in registry.commands if c.name == "uid")
        m_panel = panel_spec.pattern.match("火神面板")
        assert m_panel is not None
        assert m_panel.group(1) is None
        assert m_panel.groupdict().get("target") == "火神"
        # Suffix form with explicit UID and spaced variant
        m_panel_uid = panel_spec.pattern.match("火神面板 104724563")
        assert m_panel_uid is not None and m_panel_uid.group(1) is None
        assert m_panel_uid.groupdict() == {"target": "火神", "rest": "104724563"}
        m_panel_spaced = panel_spec.pattern.match("火神 角色面板")
        assert m_panel_spaced is not None and m_panel_spaced.groupdict()["target"] == "火神"
        # Legacy prefix forms must stay on the unnamed group(1) branch
        for legacy in ("面板", "角色面板", "面板列表", "面板 火神", "面板 104724563 hsr"):
            m_legacy = panel_spec.pattern.match(legacy)
            assert m_legacy is not None, legacy
            assert m_legacy.group(1) is not None, legacy
        # Alias '火神' must resolve to 玛薇卡 (not 班尼特's meme alias)
        assert plugin._get_meta_store().resolve_character_name("火神").name == "玛薇卡"

        async def _fail_ai(event: MessageEvent, ctx: ToolContext) -> OutboundMessage:
            raise AssertionError("panel suffix command must not fall through to AI")

        router = HybridRouter(
            RouterConfig(),
            registry,
            Guard(GuardConfig()),
            ai_fallback_handler=_fail_ai,
        )
        suffix_ev = MessageEvent(
            platform=Platform.ONEBOT_V11,
            bot_id="bot1",
            chat_type=ChatType.GROUP,
            channel_id="group_100",
            user_id="user_42",
            raw_text="#火神面板",
        )
        out_suffix = await router.route(suffix_ev)
        assert isinstance(out_suffix, OutboundMessage)
        assert out_suffix.text == ""
        assert len(out_suffix.segments) == 1
        assert out_suffix.segments[0].type == "image"
        assert seen_char_queries[-1] == "火神"

        suffix_uid_ev = MessageEvent(
            platform=Platform.ONEBOT_V11,
            bot_id="bot1",
            chat_type=ChatType.GROUP,
            channel_id="group_100",
            user_id="user_42",
            raw_text="#火神面板 104724563",
        )
        out_suffix_uid = await router.route(suffix_uid_ev)
        assert isinstance(out_suffix_uid, OutboundMessage)
        assert out_suffix_uid.text == ""
        assert len(out_suffix_uid.segments) == 1
        assert out_suffix_uid.segments[0].type == "image"
        assert seen_char_queries[-1] == "火神"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_equip_baseline_sync_and_legacy_cache_healing(tmp_path: Path) -> None:
    from ggmate.plugins.hoyo_query.metadata import (
        GameMetadataStore,
        heal_character_equipment,
    )

    store = GameMetadataStore(meta_dir=tmp_path)

    # 1. Bundled offline baseline covers classic 4-star & latest 6.x sets without network
    w_name, w_rarity, _ = store.resolve_weapon_meta("UI_EquipIcon_Catalyst_Fossil")
    assert w_name == "祭礼残章"
    assert w_rarity == 4

    set_name, _ = store.resolve_artifact_set("UI_RelicIcon_15043_4")
    assert set_name == "晨星与月的晓歌"

    # 2. Unknown future weapons never leak raw English stems
    fut_cat, _, _ = store.resolve_weapon_meta("UI_EquipIcon_Catalyst_Future999")
    assert fut_cat == "法器"
    fut_sw, _, _ = store.resolve_weapon_meta("UI_EquipIcon_Sword_Future999")
    assert fut_sw == "单手剑"

    # 3. Lightweight online sync (Yatta + Hakush) persists to disk & honors 24h TTL
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "yatta.moe/api/v2/chs/weapon" in url:
            return httpx.Response(
                200,
                json={
                    "data": {
                        "items": {
                            "14599": {
                                "name": "月下银辉",
                                "rank": 5,
                                "icon": "UI_EquipIcon_Catalyst_Future999",
                            }
                        }
                    }
                },
            )
        if "yatta.moe/api/v2/chs/reliquary" in url:
            return httpx.Response(
                200,
                json={"data": {"items": {"15099": {"name": "极星之冕"}}}},
            )
        if "hakush.in/gi/data/weapon.json" in url:
            return httpx.Response(
                200,
                json={
                    "11599": {
                        "CHS": "白雪长剑",
                        "rank": 5,
                        "icon": "UI_EquipIcon_Sword_Future999",
                    }
                },
            )
        if "hakush.in/gi/data/artifact.json" in url:
            return httpx.Response(200, json={})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler)) as mock_http:
        updated = await store.sync_equip_metadata(http_client=mock_http)
        assert updated is True
        # Fresh disk cache skips redundant sync when force=False
        updated_again = await store.sync_equip_metadata(http_client=mock_http)
        assert updated_again is False

    # Reload from disk cache in a fresh store instance
    reloaded = GameMetadataStore(meta_dir=tmp_path)
    assert reloaded.resolve_weapon_meta("UI_EquipIcon_Catalyst_Future999")[0] == "月下银辉"
    assert reloaded.resolve_weapon_meta("", item_id=14599)[0] == "月下银辉"
    assert reloaded.resolve_weapon_meta("UI_EquipIcon_Sword_Future999")[0] == "白雪长剑"
    assert reloaded.resolve_artifact_set("UI_RelicIcon_15099_1")[0] == "极星之冕"

    # 4. Legacy SQLite cache healing: broken English weapon stem & missing artifact set_bonuses
    legacy_nahida = {
        "id": "10000073",
        "name": "纳西妲",
        "weapon": {
            "name": "Catalyst_Fossil",
            "icon": "UI_EquipIcon_Catalyst_Fossil",
            "refinement": 5,
        },
        "artifacts": [],
        "set_bonuses": [],
        "set_bonuses_detail": [],
    }
    healed_nahida = heal_character_equipment(legacy_nahida, reloaded)
    assert healed_nahida["weapon"]["name"] == "祭礼残章"
    assert legacy_nahida["weapon"]["name"] == "Catalyst_Fossil"  # original dict not mutated

    legacy_columbina = {
        "id": "10000125",
        "name": "少女",
        "weapon": {
            "name": "法器",  # generic fallback upgrades once synced
            "icon": "UI_EquipIcon_Catalyst_Future999",
            "refinement": 1,
        },
        "artifacts": [
            {"slot_index": i, "icon": f"UI_RelicIcon_15043_{i}", "set_name": ""}
            for i in range(1, 5)
        ],
        "set_bonuses": [],
        "set_bonuses_detail": [],
    }
    healed_columbina = heal_character_equipment(legacy_columbina, reloaded)
    assert healed_columbina["weapon"]["name"] == "月下银辉"
    assert healed_columbina["set_bonuses"] == ["晨星与月的晓歌(4件)"]
    assert healed_columbina["set_bonuses_detail"][0]["name"] == "晨星与月的晓歌"
    assert healed_columbina["set_bonuses_detail"][0]["count"] == 4


@pytest.mark.asyncio
async def test_panel_list_card_heals_and_keeps_full_weapon_name(tmp_path: Path) -> None:
    from ggmate.plugins.hoyo_query.cards import render_panel_list_card
    from ggmate.render.engine import CardRenderer

    renderer = CardRenderer(enabled=True, assets_dir=tmp_path / "assets")
    captured_html: list[str] = []

    async def _fake_render_base64(template: str, ctx: dict[str, Any], **_kw: Any) -> str:
        captured_html.append(renderer.render_html(template, ctx))
        return "ZmFrZQ=="

    async def _fake_ensure_many(_reqs: Any) -> dict[str, str]:
        return {}

    renderer.render_base64 = _fake_render_base64  # type: ignore[method-assign]
    renderer.assets.ensure_many = _fake_ensure_many  # type: ignore[method-assign]

    panel = {
        "game": "genshin",
        "uid": "104724563",
        "nickname": "旅行者",
        "level": 60,
        "world_level": 9,
        "characters": [
            {
                "id": "10000073",
                "name": "纳西妲",
                "element": "Dendro",
                "level": 90,
                "constellation": 6,
                "weapon": {
                    "name": "Catalyst_Fossil",
                    "icon": "UI_EquipIcon_Catalyst_Fossil",
                    "refinement": 5,
                },
                "artifacts": [],
            },
            {
                "id": "10000087",
                "name": "那维莱特",
                "element": "Hydro",
                "level": 90,
                "constellation": 1,
                "weapon": {
                    "name": "万世流涌大典",
                    "icon": "UI_EquipIcon_Catalyst_Iudex",
                    "refinement": 1,
                },
                "artifacts": [
                    {"slot_index": i, "icon": f"UI_RelicIcon_15043_{i}", "set_name": ""}
                    for i in range(1, 5)
                ],
                "set_bonuses": [],
                "set_bonuses_detail": [],
            },
        ],
    }

    b64 = await render_panel_list_card(renderer, panel)
    assert b64 == "ZmFrZQ=="
    assert len(captured_html) == 1
    html = captured_html[0]
    assert "精5 祭礼残章" in html
    assert "精1 万世流涌大典" in html
    assert "晨星4" in html
    assert "Catalyst_Fossil" not in html


@pytest.mark.asyncio
async def test_enka_gi_avatars_icon_normalization_and_sync(tmp_path: Path) -> None:
    from ggmate.plugins.hoyo_query.cards import _icon_urls

    # Pre-seed fresh loc file and tiny legacy characters.json (should be treated as stale)
    (tmp_path / "enka_loc_zh.json").write_text('{"1888371106": "哥伦比娅"}', encoding="utf-8")
    (tmp_path / "enka_characters.json").write_text('{"10000002": {}}', encoding="utf-8")

    gi_avatars_payload = {
        "10000125": {
            "Element": "Water",
            "SideIconName": "/ui/UI_AvatarIcon_Side_Columbina.png",
            "Consts": [
                "/ui/UI_Talent_S_Columbina_01.png",
                "/ui/UI_Talent_S_Columbina_02.png",
                "/ui/UI_Talent_U_Columbina_01.png",
                "/ui/UI_Talent_S_Columbina_03.png",
                "/ui/UI_Talent_U_Columbina_02.png",
                "/ui/UI_Talent_S_Columbina_04.png",
            ],
            "SkillOrder": [11251, 11252, 11255],
            "Skills": {
                "11251": "/ui/Skill_A_Catalyst_MD.png",
                "11252": "/ui/Skill_S_Columbina_01.png",
                "11255": "/ui/Skill_E_Columbina_01.png",
            },
            "ProudMap": {"11251": 12531, "11252": 12532, "11255": 12539},
            "QualityType": "QUALITY_ORANGE",
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "gi/avatars.json" in url:
            return httpx.Response(200, json=gi_avatars_payload)
        return httpx.Response(404)

    store = GameMetadataStore(meta_dir=tmp_path)
    assert store.is_enka_char_cache_stale() is True

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        updated = await store.sync_enka_metadata(http_client=client)

    assert updated is True
    columbina = store.get_character("10000125")
    assert columbina is not None
    assert columbina.const_icons[0] == "UI_Talent_S_Columbina_01"
    assert len(columbina.const_icons) == 6
    assert columbina.skill_icons == [
        "Skill_A_Catalyst_MD",
        "Skill_S_Columbina_01",
        "Skill_E_Columbina_01",
    ]
    assert columbina.proud_map["11252"] == "12532"

    urls = _icon_urls("genshin", "/ui/UI_Talent_S_Columbina_01.png")
    assert urls == [
        "https://enka.network/ui/UI_Talent_S_Columbina_01.png",
        "https://gi.yatta.moe/assets/UI/UI_Talent_S_Columbina_01.png",
    ]


