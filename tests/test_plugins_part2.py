"""Part 2 offline unit & integration tests: HybridRouter, Plugin SDK, and Genshin/HSR plugin pack."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from ggmate.config import GuardConfig, RouterConfig, Settings
from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, Platform, ToolContext
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter
from ggmate.core.storage import AccountRecord, AccountStore, Database
from ggmate.main import create_app
from ggmate.plugins.dps_calc.plugin import DPSCalcInput, compute_dps
from ggmate.plugins.hoyo_checkin.plugin import CheckinResult, HoyoCheckinPlugin
from ggmate.plugins.hoyo_query.plugin import (
    EnkaGenshinClient,
    HoyoQueryPlugin,
    MihomoHSRClient,
)
from ggmate.plugins.system.plugin import SystemPlugin


async def test_router_group_trigger_and_private_only_enforcement(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'p2.db').as_posix()}")
    await db.init_db()
    store = AccountStore(db, "secret")
    guard = Guard(GuardConfig(owner_ids=["owner_1"]))
    registry = PluginRegistry(services={"account_store": store})
    registry.register(SystemPlugin())
    registry.register(HoyoCheckinPlugin())

    ai_called = 0

    async def fake_ai(event: MessageEvent, ctx: ToolContext) -> OutboundMessage:
        nonlocal ai_called
        ai_called += 1
        return OutboundMessage.reply_text(event, f"AI:{event.clean_text}")

    router = HybridRouter(RouterConfig(), registry, guard, ai_fallback_handler=fake_ai)

    # 1. Group message without mention or wake word -> silent (no AI call)
    group_plain = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g1",
        user_id="u1",
        raw_text="hello everyone",
    )
    assert await router.route(group_plain) is None
    assert ai_called == 0

    # 2. Group message with mention -> AI triggered
    group_at = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g1",
        user_id="u1",
        raw_text="帮我算下伤害",
        is_mentioned=True,
    )
    res = await router.route(group_at)
    assert res is not None and res.text.startswith("AI:")
    assert ai_called == 1

    # 3. Group message with wake word -> AI triggered
    group_wake = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g1",
        user_id="u1",
        raw_text="ggmate 今天抽卡运势如何",
    )
    res2 = await router.route(group_wake)
    assert res2 is not None and res2.text.startswith("AI:")
    assert ai_called == 2

    # 4. Private-only /bind rejected in group chat
    group_bind = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g1",
        user_id="u1",
        raw_text="/bind genshin 100012345 secret_cookie",
    )
    bind_reply = await router.route(group_bind)
    assert bind_reply is not None
    assert "private chat" in bind_reply.text.lower()

    # 5. Fast-path /ping with # prefix works with zero AI calls
    hash_ping = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g1",
        user_id="u1",
        raw_text="#ping",
    )
    ping_reply = await router.route(hash_ping)
    assert ping_reply is not None and ping_reply.text == "pong"
    assert ai_called == 2

    await db.close()


def test_deterministic_dps_formulas() -> None:
    # Genshin Vaporize Pyro test
    gi = compute_dps(
        DPSCalcInput(
            game="genshin",
            base_stat=2200,
            skill_multiplier=3.5,
            dmg_bonus=0.9,
            crit_rate=0.75,
            crit_dmg=1.8,
            char_level=90,
            enemy_level=90,
            def_shred=0.0,
            enemy_res=0.1,
            reaction="vaporize_pyro",
            em=120,
            rotation_seconds=2.0,
        )
    )
    # DEF mult at 90 vs 90 = 190 / 380 = 0.5; RES mult at 10% = 0.9
    assert gi["multipliers"]["def_mult"] == 0.5
    assert gi["multipliers"]["res_mult"] == 0.9
    assert gi["crit"] > gi["expected_damage"] > gi["non_crit"]
    assert gi["dps"] == pytest.approx(gi["expected_damage"] / 2.0, abs=0.02)

    # HSR unbroken vs broken toughness test
    hsr_unbroken = compute_dps(
        DPSCalcInput(
            game="hsr",
            base_stat=3200,
            skill_multiplier=2.4,
            dmg_bonus=0.6,
            crit_rate=0.8,
            crit_dmg=1.6,
            char_level=80,
            enemy_level=80,
            enemy_res=0.0,
            enemy_broken=False,
            vulnerability=0.2,
        )
    )
    hsr_broken = compute_dps(
        DPSCalcInput(
            game="hsr",
            base_stat=3200,
            skill_multiplier=2.4,
            dmg_bonus=0.6,
            crit_rate=0.8,
            crit_dmg=1.6,
            char_level=80,
            enemy_level=80,
            enemy_res=0.0,
            enemy_broken=True,
            vulnerability=0.2,
        )
    )
    assert hsr_broken["expected_damage"] == pytest.approx(
        hsr_unbroken["expected_damage"] / 0.9, rel=1e-3
    )


async def test_hoyo_query_mocked_enka_mihomo_and_notes(tmp_path: Path) -> None:
    enka_fixture = {
        "ttl": 60,
        "playerInfo": {
            "nickname": "Traveler",
            "level": 60,
            "worldLevel": 8,
            "towerFloorIndex": 12,
            "towerLevelIndex": 3,
        },
        "avatarInfoList": [
            {
                "avatarId": 10000089,
                "propMap": {"4001": {"val": "90"}},
                "fightPropMap": {
                    "2000": 41200.5,
                    "2001": 1350.0,
                    "2002": 720.0,
                    "20": 0.78,
                    "22": 1.85,
                    "28": 40.0,
                    "23": 1.65,
                },
            }
        ],
    }
    mihomo_fixture = {
        "player": {"nickname": "Trailblazer", "level": 70, "signature": "Hi"},
        "characters": [
            {
                "id": "1308",
                "name": "Acheron",
                "level": 80,
                "attributes": [
                    {"field": "hp", "value": 3100},
                    {"field": "atk", "value": 3850},
                    {"field": "def", "value": 980},
                    {"field": "spd", "value": 101},
                    {"field": "crit_rate", "value": 0.82},
                    {"field": "crit_dmg", "value": 2.15},
                ],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "enka.network" in str(request.url):
            return httpx.Response(200, json=enka_fixture)
        return httpx.Response(200, json=mihomo_fixture)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'q.db').as_posix()}")
        await db.init_db()
        store = AccountStore(db, "secret")
        await store.bind_account(
            platform="mock_cli",
            user_id="u1",
            game="genshin",
            uid="100012345",
            cookie="ltuid_v2=1; ltoken_v2=abc",
        )

        async def fake_note(uid: str, cookie: str, game: str, region: str) -> dict[str, Any]:
            return {
                "game": game,
                "uid": uid,
                "resin": 140,
                "max_resin": 200,
                "completed_commissions": "4/4",
            }

        registry = PluginRegistry(services={"account_store": store})
        plugin = HoyoQueryPlugin(
            registry=registry,
            enka_client=EnkaGenshinClient(http_client=client),
            mihomo_client=MihomoHSRClient(http_client=client),
            note_fetcher=fake_note,
        )
        registry.register(plugin)

        ctx = ToolContext(
            platform=Platform.MOCK_CLI,
            chat_type=ChatType.PRIVATE,
            channel_id="c1",
            user_id="u1",
        )
        gi_panel = await registry.execute_tool(
            "query_player_panel", {"uid": "100012345", "game": "genshin"}, ctx
        )
        assert gi_panel["nickname"] == "Traveler"
        assert "Furina" in gi_panel["characters"][0]["name"]

        hsr_panel = await registry.execute_tool(
            "query_player_panel", {"uid": "800012345", "game": "hsr"}, ctx
        )
        assert hsr_panel["nickname"] == "Trailblazer"
        assert hsr_panel["characters"][0]["name"] == "Acheron"

        note = await registry.execute_tool("query_realtime_note", {"game": "genshin"}, ctx)
        assert note["resin"] == 140

        await db.close()


async def test_hoyo_checkin_idempotency_geetest_and_batch(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'ck.db').as_posix()}")
    await db.init_db()
    store = AccountStore(db, "secret")
    registry = PluginRegistry(services={"account_store": store})

    responses = [
        CheckinResult(game="genshin", uid="100012345", status="claimed", message="OK", reward="Primogems x20"),
        CheckinResult(game="genshin", uid="100012345", status="already_claimed", message="Already claimed"),
        CheckinResult(game="hsr", uid="800012345", status="geetest_required", message="Manual verification needed"),
    ]
    call_idx = 0

    async def fake_executor(rec: AccountRecord) -> CheckinResult:
        nonlocal call_idx
        res = responses[call_idx]
        call_idx += 1
        return res

    plugin = HoyoCheckinPlugin(registry=registry, executor=fake_executor)
    registry.register(plugin)

    ctx = ToolContext(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="c1",
        user_id="u1",
    )
    evt = MessageEvent(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="c1",
        user_id="u1",
        raw_text="/bind genshin 100012345 ltuid=1;ltoken=secret",
    )
    bind_out = await plugin.cmd_bind(evt, "genshin 100012345 ltuid=1;ltoken=secret", ctx)
    assert "Bound GENSHIN UID 100012345" in bind_out

    # First check-in -> claimed, streak = 1
    out1 = await registry.execute_tool("run_checkin", {"game": "genshin"}, ctx)
    assert out1["results"][0]["status"] == "claimed"
    assert out1["results"][0]["streak"] == 1

    # Second check-in same day -> already_claimed, streak stays 1
    out2 = await registry.execute_tool("run_checkin", {"game": "genshin"}, ctx)
    assert out2["results"][0]["status"] == "already_claimed"
    assert out2["results"][0]["streak"] == 1

    # Bind HSR account and test GeetestError handling in batch runner
    await store.bind_account(
        platform="mock_cli",
        user_id="u2",
        game="hsr",
        uid="800012345",
        cookie="ltuid=2;ltoken=secret2",
    )
    # Only run for u2 by checking geetest response
    u2_rec = await store.get_account(platform="mock_cli", user_id="u2", game="hsr")
    assert u2_rec is not None
    res3 = await plugin.execute_for_record(u2_rec)
    assert res3.status == "geetest_required"

    await db.close()


def test_end_to_end_mock_simulator_commands(tmp_path: Path) -> None:
    settings = Settings()
    settings.storage.database_url = f"sqlite+aiosqlite:///{(tmp_path / 'e2e.db').as_posix()}"
    app = create_app(settings)

    with TestClient(app) as client:
        # /help
        r_help = client.post("/api/v1/mock/message", json={"text": "/help", "user_id": "u1"})
        assert r_help.status_code == 200
        assert "/dps" in r_help.json()["reply"]["segments"][0]["text"]
        assert "/checkin" in r_help.json()["reply"]["segments"][0]["text"]

        # /dps
        r_dps = client.post(
            "/api/v1/mock/message",
            json={"text": "/dps atk=2000 mult=3.0 cr=70% cd=150% dmg=80%", "user_id": "u1"},
        )
        assert r_dps.status_code == 200
        assert "GENSHIN DPS Calc" in r_dps.json()["reply"]["segments"][0]["text"]

        # Verify all 4 @tools are registered with Pydantic JSON schemas
        tool_names = {t.name for t in app.state.registry.get_tools()}
        assert {"query_player_panel", "query_realtime_note", "calculate_dps", "run_checkin"} <= tool_names
