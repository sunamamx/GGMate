"""Unit tests for WeChatPadProAdapter (personal WeChat iPad protocol)."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ggmate.adapters.wechat_padpro import (
    WeChatPadProAdapter,
    _chunk_text,
    _parse_at_user_list,
    _parse_quote_xml,
    _strip_bot_mention,
)
from ggmate.config import GuardConfig, WeChatPadProAdapterConfig, load_settings
from ggmate.core.bus import EventBus
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, Platform
from ggmate.core.guard import Guard
from ggmate.main import create_app


def _make_config(**overrides: Any) -> WeChatPadProAdapterConfig:
    defaults: dict[str, Any] = {
        "enabled": True,
        "mode": "ws",
        "api_base_url": "http://127.0.0.1:1239",
        "auth_key": "test-auth-key",
        "self_wxid": "wxid_bot_001",
        "self_nickname": "派蒙",
        "min_send_interval_seconds": 0.0,
        "max_send_interval_seconds": 0.0,
        "max_message_age_seconds": 120,
    }
    defaults.update(overrides)
    return WeChatPadProAdapterConfig(**defaults)


def test_parse_helpers() -> None:
    assert _parse_at_user_list("<msgsource><atuserlist>wxid_a, wxid_bot_001</atuserlist></msgsource>") == [
        "wxid_a",
        "wxid_bot_001",
    ]
    cleaned, matched = _strip_bot_mention("@派蒙\u2005火神怎么配队", "派蒙")
    assert matched is True
    assert cleaned == "火神怎么配队"

    quote_xml = (
        "<msg><appmsg><title>那这个圣遗物能用吗</title><type>57</type>"
        "<refermsg><displayname>派蒙</displayname><chatusr>wxid_bot_001</chatusr>"
        "<content>黑曜秘典四件套</content></refermsg></appmsg></msg>"
    )
    quote = _parse_quote_xml(quote_xml)
    assert quote is not None
    assert quote["title"] == "那这个圣遗物能用吗"
    assert quote["refer_chatusr"] == "wxid_bot_001"

    chunks = _chunk_text("A" * 100 + "\n\n" + "B" * 100, 120)
    assert chunks == ["A" * 100, "B" * 100]


def test_build_ws_url_derivation() -> None:
    adapter = WeChatPadProAdapter(_make_config(api_base_url="http://127.0.0.1:1239", auth_key="k1"))
    assert adapter.build_ws_url() == "ws://127.0.0.1:1239/ws/GetSyncMsg?key=k1"

    https_adapter = WeChatPadProAdapter(
        _make_config(api_base_url="https://wx.example.com/", auth_key="k2")
    )
    assert https_adapter.build_ws_url() == "wss://wx.example.com/ws/GetSyncMsg?key=k2"


def test_parse_private_and_group_messages_and_dedupe() -> None:
    now_ts = 1_750_000_000.0
    adapter = WeChatPadProAdapter(_make_config(), clock=lambda: now_ts)

    # 1. Private message with protobuf-style {"string": ...} fields
    priv = adapter.parse_event(
        {
            "msg_id": 1001,
            "new_msg_id": "900001",
            "msg_type": 1,
            "create_time": int(now_ts - 5),
            "from_user_name": {"string": "wxid_player_1"},
            "to_user_name": {"string": "wxid_bot_001"},
            "content": {"string": "查一下我的树脂"},
        }
    )
    assert priv is not None
    assert priv.platform == Platform.WECHAT_PADPRO
    assert priv.chat_type == ChatType.PRIVATE
    assert priv.channel_id == "wxid_player_1"
    assert priv.user_id == "wxid_player_1"
    assert priv.clean_text == "查一下我的树脂"
    assert priv.is_mentioned is False

    # Duplicate new_msg_id is dropped
    assert (
        adapter.parse_event(
            {
                "new_msg_id": "900001",
                "msg_type": 1,
                "create_time": int(now_ts - 4),
                "from_user_name": "wxid_player_1",
                "content": "查一下我的树脂",
            }
        )
        is None
    )

    # 2. Group message with sender prefix + @mention in msg_source and text
    grp = adapter.parse_event(
        {
            "NewMsgId": "900002",
            "MsgType": 1,
            "CreateTime": int(now_ts - 2),
            "FromUserName": {"string": "123456@chatroom"},
            "ToUserName": {"string": "wxid_bot_001"},
            "Content": {"string": "wxid_member_9:\n@派蒙\u2005今日天赋本"},
            "MsgSource": "<msgsource><atuserlist>wxid_bot_001</atuserlist></msgsource>",
        }
    )
    assert grp is not None
    assert grp.chat_type == ChatType.GROUP
    assert grp.channel_id == "123456@chatroom"
    assert grp.user_id == "wxid_member_9"
    assert grp.is_mentioned is True
    assert grp.clean_text == "今日天赋本"

    # 3. Stale message is dropped
    assert (
        adapter.parse_event(
            {
                "new_msg_id": "900003",
                "msg_type": 1,
                "create_time": int(now_ts - 300),
                "from_user_name": "wxid_player_1",
                "content": "old backlog message",
            }
        )
        is None
    )

    # 4. Self message & official account are ignored
    assert (
        adapter.parse_event(
            {
                "new_msg_id": "900004",
                "msg_type": 1,
                "create_time": int(now_ts),
                "from_user_name": "wxid_bot_001",
                "content": "self echo",
            }
        )
        is None
    )
    assert (
        adapter.parse_event(
            {
                "new_msg_id": "900005",
                "msg_type": 1,
                "create_time": int(now_ts),
                "from_user_name": "gh_official_news",
                "content": "newsletter",
            }
        )
        is None
    )


def test_parse_group_quote_reply_triggers_mention() -> None:
    now_ts = 1_750_000_000.0
    adapter = WeChatPadProAdapter(_make_config(), clock=lambda: now_ts)
    xml_body = (
        "wxid_member_2:\n"
        "<msg><appmsg><title>这个词条够不够？</title><type>57</type>"
        "<refermsg><displayname>派蒙</displayname><chatusr>wxid_bot_001</chatusr>"
        "<content>暴击率建议堆到 70% 以上</content></refermsg></appmsg></msg>"
    )
    evt = adapter.parse_event(
        {
            "new_msg_id": "900010",
            "msg_type": 49,
            "create_time": int(now_ts),
            "from_user_name": "999@chatroom",
            "content": xml_body,
        }
    )
    assert evt is not None
    assert evt.chat_type == ChatType.GROUP
    assert evt.user_id == "wxid_member_2"
    assert evt.is_mentioned is True
    assert evt.clean_text == "[引用 派蒙: 暴击率建议堆到 70% 以上] 这个词条够不够？"


@pytest.mark.asyncio
async def test_send_text_and_image_with_fallback() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append((request.url.path, body))
        if request.url.path == "/message/SendImageNewMessage":
            return httpx.Response(500, json={"Code": 500, "Text": "unavailable"})
        return httpx.Response(200, json={"Code": 200, "Text": "ok"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = WeChatPadProAdapter(_make_config(), http_client=client)

    fake_png = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
    msg = OutboundMessage(
        platform=Platform.WECHAT_PADPRO,
        chat_type=ChatType.GROUP,
        channel_id="123456@chatroom",
        segments=[
            MediaSegment.from_text("火神面板来啦"),
            MediaSegment.from_image(base64_data=f"data:image/png;base64,{fake_png}"),
        ],
    )
    res = await adapter.send(msg)
    await client.aclose()

    assert res["status"] == "ok"
    assert [path for path, _ in calls] == [
        "/message/SendTextMessage",
        "/message/SendImageNewMessage",
        "/message/SendImageMessage",
    ]
    text_item = calls[0][1]["MsgItem"][0]
    assert text_item["ToUserName"] == "123456@chatroom"
    assert text_item["MsgType"] == 1
    assert text_item["TextContent"] == "火神面板来啦"

    img_item = calls[2][1]["MsgItem"][0]
    assert img_item["MsgType"] == 2
    assert img_item["ImageContent"] == fake_png


@pytest.mark.asyncio
async def test_hydrate_resolves_group_member_nickname_and_image() -> None:
    now_ts = 1_750_000_000.0
    fake_jpg = base64.b64encode(b"\xff\xd8\xff\xe0").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/group/GetChatroomMemberDetail":
            return httpx.Response(
                200,
                json={
                    "Code": 200,
                    "Data": {
                        "NewChatroomData": {
                            "chatroom_member_list": [
                                {"user_name": "wxid_member_7", "display_name": "旅行者小王"}
                            ]
                        }
                    },
                },
            )
        if request.url.path == "/message/GetMsgBigImg":
            return httpx.Response(200, json={"Code": 200, "Data": {"Data": {"buffer": fake_jpg}}})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = WeChatPadProAdapter(_make_config(), http_client=client, clock=lambda: now_ts)

    evt = adapter.parse_event(
        {
            "msg_id": 42,
            "new_msg_id": "900020",
            "msg_type": 3,
            "create_time": int(now_ts),
            "from_user_name": "room_1@chatroom",
            "to_user_name": "wxid_bot_001",
            "content": 'wxid_member_7:\n<msg><img length="1234" /></msg>',
        }
    )
    assert evt is not None
    evt = await adapter.hydrate_event(evt)
    await client.aclose()

    assert evt.user_name == "旅行者小王"
    assert evt.segments[0].type == "image"
    assert evt.segments[0].base64_data == fake_jpg


def test_webhook_router_and_secret_verification() -> None:
    now_ts = 1_750_000_000.0
    received: list[MessageEvent] = []

    async def fake_handler(event: MessageEvent) -> OutboundMessage | None:
        received.append(event)
        return None

    bus = EventBus(guard=Guard(GuardConfig()), handler=fake_handler)
    adapter = WeChatPadProAdapter(
        _make_config(mode="webhook", webhook_secret="top-secret"),
        clock=lambda: now_ts,
    )
    bus.register_adapter(adapter)

    app = FastAPI()
    app.include_router(adapter.build_router(bus))
    client = TestClient(app)

    payload = {
        "Data": {
            "AddMsgs": [
                {
                    "new_msg_id": "900030",
                    "msg_type": 1,
                    "create_time": int(now_ts),
                    "from_user_name": "wxid_u1",
                    "content": "hello",
                }
            ]
        }
    }

    r_unauth = client.post("/webhook/wechat-padpro", json=payload)
    assert r_unauth.status_code == 401

    r_ok = client.post(
        "/webhook/wechat-padpro",
        json=payload,
        headers={"X-Webhook-Secret": "top-secret"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["dispatched"] == 1
    assert len(received) == 1
    assert received[0].clean_text == "hello"


def test_env_override_and_app_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    monkeypatch.setenv("WECHAT_PADPRO_AUTH_KEY", "env-auth-key")
    monkeypatch.setenv("WECHAT_PADPRO_SELF_NICKNAME", "派蒙Bot")
    cfg = load_settings(config_path=tmp_path / "nonexistent.yaml", dotenv_path=None)
    assert cfg.adapters.wechat_padpro.auth_key == "env-auth-key"
    assert cfg.adapters.wechat_padpro.self_nickname == "派蒙Bot"

    cfg.storage.database_url = f"sqlite+aiosqlite:///{tmp_path / 'test.db'}"
    cfg.rag.enabled = False
    cfg.scheduler.enabled = False
    cfg.adapters.wechat_padpro.enabled = True
    cfg.adapters.wechat_padpro.mode = "webhook"
    app = create_app(cfg)
    assert app.state.wechat_padpro_adapter is not None
    assert Platform.WECHAT_PADPRO in app.state.bus.adapters
