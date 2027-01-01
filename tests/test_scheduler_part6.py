"""Offline tests for Part 6: SchedulerEngine, auto check-in, reminders, and news feeds."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import select

from ggmate.adapters.base import BaseAdapter
from ggmate.config import GuardConfig, NewsFeedConfig, RouterConfig, SchedulerConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, Platform, ToolContext
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter
from ggmate.core.storage import AccountRecord, AccountStore, Database
from ggmate.plugins.hoyo_checkin.plugin import CheckinResult, HoyoCheckinPlugin
from ggmate.scheduler.engine import (
    ReminderRecord,
    SchedulerEngine,
    SchedulerPlugin,
    parse_duration,
)


class RecordingAdapter(BaseAdapter):
    platform = Platform.MOCK_CLI

    def __init__(self, platform: Platform = Platform.MOCK_CLI) -> None:
        self.platform = platform
        self.sent: list[OutboundMessage] = []

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        self.sent.append(msg)
        return {"ok": True, "count": len(self.sent)}


async def _make_db() -> Database:
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init_db()
    return db


def test_parse_duration() -> None:
    assert parse_duration("30m") == timedelta(minutes=30)
    assert parse_duration("2h") == timedelta(hours=2)
    assert parse_duration("1d") == timedelta(days=1)
    assert parse_duration("1h30m") == timedelta(hours=1, minutes=30)
    assert parse_duration("0m") is None
    assert parse_duration("abc") is None
    assert parse_duration("10x") is None


@pytest.mark.asyncio
async def test_auto_checkin_normal_and_failure_only_modes() -> None:
    db = await _make_db()
    try:
        store = AccountStore(db, secret_key="unit-test-secret")
        await store.bind_account(
            platform=Platform.MOCK_CLI.value,
            user_id="u_ok",
            game="genshin",
            uid="100000001",
            cookie="ltuid=1; ltoken=abc",
            channel_id="dm_ok",
            chat_type=ChatType.PRIVATE.value,
            auto_checkin=True,
        )
        await store.bind_account(
            platform=Platform.MOCK_CLI.value,
            user_id="u_fail",
            game="hsr",
            uid="800000002",
            cookie="ltuid=2; ltoken=bad",
            channel_id="dm_fail",
            chat_type=ChatType.PRIVATE.value,
            auto_checkin=True,
        )

        async def fake_executor(rec: AccountRecord) -> CheckinResult:
            if rec.user_id == "u_ok":
                return CheckinResult(
                    game=rec.game,
                    uid=rec.uid,
                    status="claimed",
                    message="Claimed Primogem x20",
                    reward="Primogem x20",
                )
            return CheckinResult(
                game=rec.game,
                uid=rec.uid,
                status="invalid_cookies",
                message="Cookie expired",
            )

        registry = PluginRegistry(services={"account_store": store})
        checkin_plugin = HoyoCheckinPlugin(registry=registry, executor=fake_executor)
        registry.register(checkin_plugin)

        adapter = RecordingAdapter(Platform.MOCK_CLI)
        bus = EventBus(Guard(GuardConfig()))
        bus.register_adapter(adapter)

        # 1) Normal mode: both success and failure are notified
        engine_all = SchedulerEngine(
            SchedulerConfig(notify_failure_only=False),
            db,
            bus,
            checkin_plugin=checkin_plugin,
        )
        summaries = await engine_all.run_auto_checkin_job(today="2026-05-01")
        assert len(summaries) == 2
        assert all(item["notified"] for item in summaries)
        assert len(adapter.sent) == 2
        assert any("Primogem x20" in m.text for m in adapter.sent)
        assert any("Cookie expired" in m.text for m in adapter.sent)

        # 2) notify_failure_only=True: only the failed account is notified
        adapter.sent.clear()
        engine_fail_only = SchedulerEngine(
            SchedulerConfig(notify_failure_only=True),
            db,
            bus,
            checkin_plugin=checkin_plugin,
        )
        summaries_fail = await engine_fail_only.run_auto_checkin_job(today="2026-05-02")
        assert len(summaries_fail) == 2
        by_user = {item["user_id"]: item for item in summaries_fail}
        assert by_user["u_ok"]["notified"] is False
        assert by_user["u_fail"]["notified"] is True
        assert len(adapter.sent) == 1
        assert adapter.sent[0].user_id == "u_fail"
        assert "invalid_cookies" in adapter.sent[0].text
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_reminder_tool_and_command_persist_and_fire() -> None:
    db = await _make_db()
    adapter = RecordingAdapter(Platform.MOCK_CLI)
    bus = EventBus(Guard(GuardConfig()))
    bus.register_adapter(adapter)
    engine = SchedulerEngine(SchedulerConfig(timezone="UTC"), db, bus)

    registry = PluginRegistry(services={"scheduler": engine})
    plugin = SchedulerPlugin(registry=registry, engine=engine)
    registry.register(plugin)
    router = HybridRouter(RouterConfig(), registry, Guard(GuardConfig()))

    try:
        # 1) Autonomous @tool set_reminder uses ToolContext strictly
        ctx = ToolContext(
            platform=Platform.MOCK_CLI,
            chat_type=ChatType.GROUP,
            channel_id="group_42",
            user_id="alice",
        )
        tool_res = await registry.execute_tool(
            "set_reminder",
            {"delay_minutes": 15, "message": "Check Parametric Transformer"},
            ctx=ctx,
        )
        assert "reminder_id" in tool_res
        tool_reminder_id = tool_res["reminder_id"]

        # 2) Fast-path @command /remind 10m ...
        event = MessageEvent(
            platform=Platform.MOCK_CLI,
            chat_type=ChatType.PRIVATE,
            channel_id="dm_bob",
            user_id="bob",
            raw_text="/remind 10m Resin is full",
        )
        reply = await router.route(event)
        assert reply is not None
        assert "Reminder #" in reply.text
        assert "Resin is full" in reply.text

        # Verify both reminders persisted in SQLAlchemy DB
        async with db.session_factory() as session:
            rows = (
                await session.execute(select(ReminderRecord).order_by(ReminderRecord.id))
            ).scalars().all()
        assert len(rows) == 2
        assert rows[0].user_id == "alice"
        assert rows[0].channel_id == "group_42"
        assert rows[0].fired is False
        assert rows[1].user_id == "bob"
        assert rows[1].message == "Resin is full"
        assert rows[1].fired is False

        # Fire both reminders via engine.fire_reminder
        fired_1 = await engine.fire_reminder(tool_reminder_id)
        fired_1_again = await engine.fire_reminder(tool_reminder_id)
        fired_2 = await engine.fire_reminder(rows[1].id)

        assert fired_1 is True
        assert fired_1_again is False  # Idempotent: cannot double-fire
        assert fired_2 is True
        assert len(adapter.sent) == 2
        assert adapter.sent[0].channel_id == "group_42"
        assert "Parametric Transformer" in adapter.sent[0].text
        assert adapter.sent[1].channel_id == "dm_bob"
        assert "Resin is full" in adapter.sent[1].text

        # Confirm DB rows marked fired=True
        async with db.session_factory() as session:
            rows_after = (await session.execute(select(ReminderRecord))).scalars().all()
        assert all(r.fired for r in rows_after)
    finally:
        await engine.stop()
        await db.close()


@pytest.mark.asyncio
async def test_news_feed_rss_and_json_polling_with_deduplication() -> None:
    db = await _make_db()
    adapter = RecordingAdapter(Platform.MOCK_CLI)
    bus = EventBus(Guard(GuardConfig()))
    bus.register_adapter(adapter)

    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Teyvat News</title>
        <item>
          <guid>rss-1</guid>
          <title>Version 5.6 Livestream</title>
          <link>https://example.com/news/1</link>
          <description>Redeem codes inside!</description>
        </item>
        <item>
          <guid>rss-2</guid>
          <title>Spiral Abyss Reset</title>
          <link>https://example.com/news/2</link>
          <description>New blessing active.</description>
        </item>
      </channel>
    </rss>"""

    json_payload = {
        "items": [
            {
                "id": "json-1",
                "title": "HSR 3.3 Banner Preview",
                "url": "https://example.com/hsr/1",
                "summary": "New 5-star character arrives.",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/rss.xml":
            return httpx.Response(
                200,
                text=rss_xml,
                headers={"content-type": "application/rss+xml"},
            )
        if request.url.path == "/feed.json":
            return httpx.Response(200, json=json_payload)
        return httpx.Response(404)

    async def fake_summarizer(title: str, body: str) -> str:
        return f"TL;DR: {title} - {body}"

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    engine = SchedulerEngine(
        SchedulerConfig(timezone="UTC"),
        db,
        bus,
        http_client=client,
        summarizer=fake_summarizer,
    )

    rss_feed = NewsFeedConfig(
        name="GenshinRSS",
        url="https://mock.local/rss.xml",
        interval_minutes=30,
        targets=[
            {
                "platform": Platform.MOCK_CLI.value,
                "chat_type": ChatType.GROUP.value,
                "channel_id": "news_group",
            }
        ],
        summarize=False,
    )
    json_feed = NewsFeedConfig(
        name="HSRJson",
        url="https://mock.local/feed.json",
        interval_minutes=30,
        targets=[
            {
                "platform": Platform.MOCK_CLI.value,
                "chat_type": ChatType.GROUP.value,
                "channel_id": "news_group",
            }
        ],
        summarize=True,
    )

    try:
        # First poll pushes 2 RSS items; second poll deduplicates and pushes 0
        count_rss_1 = await engine.poll_news_feed(rss_feed)
        count_rss_2 = await engine.poll_news_feed(rss_feed)
        assert count_rss_1 == 2
        assert count_rss_2 == 0

        # First poll pushes 1 JSON item with summarizer; second poll pushes 0
        count_json_1 = await engine.poll_news_feed(json_feed)
        count_json_2 = await engine.poll_news_feed(json_feed)
        assert count_json_1 == 1
        assert count_json_2 == 0

        assert len(adapter.sent) == 3
        assert "[GenshinRSS] Version 5.6 Livestream" in adapter.sent[0].text
        assert "[HSRJson] HSR 3.3 Banner Preview" in adapter.sent[2].text
        assert "TL;DR: HSR 3.3 Banner Preview" in adapter.sent[2].text
    finally:
        await client.aclose()
        await engine.stop()
        await db.close()


@pytest.mark.asyncio
async def test_scheduler_start_stop_registers_jobs() -> None:
    db = await _make_db()
    bus = EventBus(Guard(GuardConfig()))
    cfg = SchedulerConfig(
        enabled=True,
        timezone="Asia/Shanghai",
        auto_checkin_cron="0 8 * * *",
        news_feeds=[
            NewsFeedConfig(
                name="DemoFeed",
                url="https://mock.local/rss.xml",
                interval_minutes=15,
            )
        ],
    )
    engine = SchedulerEngine(cfg, db, bus)
    try:
        await engine.schedule_reminder(
            platform=Platform.MOCK_CLI,
            chat_type=ChatType.PRIVATE,
            channel_id="dm_1",
            user_id="u1",
            message="Future reminder",
            trigger_at=datetime.now(UTC) + timedelta(hours=2),
        )
        await engine.start()
        assert engine.running is True
        job_ids = {job.id for job in engine.scheduler.get_jobs()}
        assert "auto_checkin" in job_ids
        assert "news_feed:DemoFeed" in job_ids
        assert any(jid.startswith("reminder:") for jid in job_ids)
    finally:
        await engine.stop()
        await db.close()
