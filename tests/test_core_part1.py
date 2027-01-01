"""Part 1 offline unit & integration tests: config, events, guard, storage, bus, mock simulator."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ggmate.adapters.mock_cli import MockCLIAdapter
from ggmate.config import GuardConfig, RateLimitConfig, Settings, load_settings
from ggmate.core.bus import EventBus
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
    ToolContext,
)
from ggmate.core.guard import Guard
from ggmate.core.storage import AccountStore, Database, detect_region_from_uid
from ggmate.main import create_app


def test_load_settings_yaml_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "app:\n  name: TestBot\n  port: 9001\nguard:\n  owner_ids: ['u_admin']\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv("GGMATE_SECRET_KEY", "super-secret-passphrase")

    settings = load_settings(config_path=cfg_file, dotenv_path=None)
    assert settings.app.name == "TestBot"
    assert settings.app.port == 9001
    assert settings.guard.owner_ids == ["u_admin"]
    assert settings.storage.database_url == "sqlite+aiosqlite:///:memory:"
    assert settings.storage.secret_key == "super-secret-passphrase"


def test_events_and_tool_context_models() -> None:
    evt = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g_100",
        user_id="u_1",
        raw_text="  /ping  ",
    )
    assert evt.clean_text == "/ping"
    assert len(evt.segments) == 1
    assert evt.segments[0].type == "text"

    reply = OutboundMessage.reply_text(evt, "pong")
    assert reply.platform == Platform.ONEBOT_V11
    assert reply.reply_to_id == evt.event_id
    assert reply.text == "pong"

    ctx = ToolContext(
        platform=evt.platform,
        chat_type=evt.chat_type,
        channel_id=evt.channel_id,
        user_id=evt.user_id,
        is_owner=True,
    )
    assert ctx.user_id == "u_1"
    assert ctx.is_owner is True


def test_guard_ignore_and_rate_limit() -> None:
    guard = Guard(
        GuardConfig(
            owner_ids=["owner_1"],
            ignored_groups=["g_ban"],
            ignored_users=["u_ban"],
            rate_limit=RateLimitConfig(max_requests=2, window_seconds=60),
        )
    )

    banned_user_evt = MessageEvent(
        platform=Platform.MOCK_CLI, channel_id="c1", user_id="u_ban", raw_text="hi"
    )
    assert guard.check(banned_user_evt).reason == "ignored_user"

    banned_group_evt = MessageEvent(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.GROUP,
        channel_id="g_ban",
        user_id="u_ok",
        raw_text="hi",
    )
    assert guard.check(banned_group_evt).reason == "ignored_group"

    normal_evt = MessageEvent(
        platform=Platform.MOCK_CLI, channel_id="c1", user_id="u_ok", raw_text="hi"
    )
    assert guard.check(normal_evt, now=100.0).allowed is True
    assert guard.check(normal_evt, now=101.0).allowed is True
    assert guard.check(normal_evt, now=102.0).reason == "rate_limited"
    # Window expired
    assert guard.check(normal_evt, now=161.0).allowed is True

    # Owner bypasses rate limit
    owner_evt = MessageEvent(
        platform=Platform.MOCK_CLI, channel_id="c1", user_id="owner_1", raw_text="hi"
    )
    for t in range(5):
        assert guard.check(owner_evt, now=200.0 + t).allowed is True


async def test_storage_encrypted_account_store(tmp_path: Path) -> None:
    db_file = tmp_path / "ggmate_test.db"
    db = Database(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    await db.init_db()
    store = AccountStore(db, secret_key="my-test-secret-key")

    assert detect_region_from_uid("100012345") == "cn"
    assert detect_region_from_uid("600012345") == "os"

    cookie_raw = "ltuid_v2=123456; ltoken_v2=v2_secret_token"
    rec = await store.bind_account(
        platform="mock_cli",
        user_id="u_1",
        game="genshin",
        uid="100012345",
        cookie=cookie_raw,
        channel_id="c_1",
    )
    assert rec.region == "cn"
    assert rec.cookie == cookie_raw

    # Verify stored value in DB is encrypted, not plaintext
    encrypted = store.encrypt_cookie(cookie_raw)
    assert cookie_raw not in encrypted
    assert store.decrypt_cookie(encrypted) == cookie_raw

    fetched = await store.get_account(platform="mock_cli", user_id="u_1", game="genshin")
    assert fetched is not None
    assert fetched.uid == "100012345"
    assert fetched.cookie == cookie_raw

    auto_list = await store.list_auto_checkin_accounts()
    assert len(auto_list) == 1

    await store.update_checkin_status(
        platform="mock_cli", user_id="u_1", game="genshin", checkin_date="2027-01-01", streak=3
    )
    updated = await store.get_account(platform="mock_cli", user_id="u_1", game="genshin")
    assert updated is not None
    assert updated.checkin_streak == 3
    assert updated.last_checkin_date == "2027-01-01"

    assert await store.unbind_account(platform="mock_cli", user_id="u_1", game="genshin") is True
    assert await store.get_account(platform="mock_cli", user_id="u_1", game="genshin") is None

    await db.close()


async def test_event_bus_and_mock_adapter() -> None:
    guard = Guard(GuardConfig())
    bus = EventBus(guard=guard)
    adapter = MockCLIAdapter()
    bus.register_adapter(adapter)
    await bus.start_adapters()

    evt = MessageEvent(
        platform=Platform.MOCK_CLI,
        channel_id="c1",
        user_id="u1",
        segments=[MediaSegment.from_text("hello")],
    )
    reply = await bus.publish(evt)
    assert reply is not None
    assert reply.text == "Echo: hello"
    assert len(adapter.sent_messages) == 1
    await bus.stop_adapters()


def test_fastapi_health_and_mock_endpoint(tmp_path: Path) -> None:
    db_file = tmp_path / "api_test.db"
    settings = Settings()
    settings.storage.database_url = f"sqlite+aiosqlite:///{db_file.as_posix()}"

    app = create_app(settings)
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        msg_resp = client.post(
            "/api/v1/mock/message",
            json={"text": "/ping", "user_id": "u1", "channel_id": "c1"},
        )
        assert msg_resp.status_code == 200
        payload = msg_resp.json()
        assert payload["handled"] is True
        assert payload["reply"]["segments"][0]["text"] == "pong"
