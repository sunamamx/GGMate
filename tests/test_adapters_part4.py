"""Offline test suite for Part 4: OneBot v11, QQ Official, WeChat KeAiMao, and Push API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ggmate.adapters.mock_cli import MockCLIAdapter
from ggmate.adapters.onebot_v11 import OneBotV11Adapter
from ggmate.adapters.qq_official import (
    QQOfficialAdapter,
    derive_ed25519_key,
    verify_qq_signature,
)
from ggmate.adapters.wechat_keaimao import WeChatKeAiMaoAdapter
from ggmate.api.push import build_push_router
from ggmate.config import (
    GuardConfig,
    OneBotAdapterConfig,
    QQOfficialAdapterConfig,
    WeChatAdapterConfig,
)
from ggmate.core.bus import EventBus
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, Platform
from ggmate.core.guard import Guard

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. OneBot v11 Adapter
# ---------------------------------------------------------------------------


def test_onebot_parse_cq_group_fixture() -> None:
    adapter = OneBotV11Adapter(OneBotAdapterConfig(enabled=True))
    payload = _load_fixture("onebot_group.json")

    event = adapter.parse_event(payload)
    assert event is not None
    assert event.platform == Platform.ONEBOT_V11
    assert event.chat_type == ChatType.GROUP
    assert event.channel_id == "888999"
    assert event.user_id == "200002"
    assert event.user_name == "群友旅行者"
    assert event.bot_id == "100001"
    assert event.event_id == "556677"
    assert event.is_mentioned is True
    assert event.clean_text == "查一下雷神面板"

    seg_types = [s.type for s in event.segments]
    assert seg_types == ["reply", "at", "text", "image", "audio"]
    assert event.segments[0].target_id == "99001"
    assert event.segments[1].target_id == "100001"
    assert event.segments[3].url == "https://example.com/raiden.png"
    assert event.segments[4].url == "https://example.com/voice.amr"


def test_onebot_parse_array_private_fixture() -> None:
    adapter = OneBotV11Adapter(OneBotAdapterConfig(enabled=True))
    payload = _load_fixture("onebot_private.json")

    event = adapter.parse_event(payload)
    assert event is not None
    assert event.chat_type == ChatType.PRIVATE
    assert event.channel_id == "300003"
    assert event.user_id == "300003"
    assert event.user_name == "Paimon"
    assert event.is_mentioned is False
    assert event.clean_text == "/status"
    assert [s.type for s in event.segments] == ["text", "image"]
    assert event.segments[1].url == "https://example.com/pic.jpg"


@pytest.mark.asyncio
async def test_onebot_outbound_http_group_and_private() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json={"status": "ok", "retcode": 0, "data": {"message_id": 1}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OneBotV11Adapter(
        OneBotAdapterConfig(
            enabled=True,
            api_base_url="http://onebot.local:5700",
            access_token="ob-secret",
        ),
        http_client=client,
    )

    group_msg = OutboundMessage(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="888999",
        reply_to_id="556677",
        segments=[
            MediaSegment.from_text("雷神面板如下"),
            MediaSegment.from_image(url="https://example.com/card.png"),
        ],
    )
    res_g = await adapter.send(group_msg)
    assert res_g["ok"] is True
    assert res_g["transport"] == "http"
    assert captured[0]["url"] == "http://onebot.local:5700/send_group_msg"
    assert captured[0]["auth"] == "Bearer ob-secret"
    assert captured[0]["body"]["group_id"] == 888999
    # Default reply_quote_mode="never": no leading reply quote segment
    assert captured[0]["body"]["message"][0] == {"type": "text", "data": {"text": "雷神面板如下"}}
    assert captured[0]["body"]["message"][1] == {
        "type": "image",
        "data": {"file": "https://example.com/card.png"},
    }

    priv_msg = OutboundMessage(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="300003",
        user_id="300003",
        reply_to_id="998877",
        segments=[MediaSegment.from_text("系统正常")],
    )
    res_p = await adapter.send(priv_msg)
    assert res_p["ok"] is True
    assert captured[1]["url"] == "http://onebot.local:5700/send_private_msg"
    assert captured[1]["body"]["user_id"] == 300003
    assert captured[1]["body"]["message"] == [{"type": "text", "data": {"text": "系统正常"}}]

    # group_only mode: quote only in group chat, never in private chat
    adapter_group_only = OneBotV11Adapter(
        OneBotAdapterConfig(
            enabled=True,
            api_base_url="http://onebot.local:5700",
            reply_quote_mode="group_only",
        ),
        http_client=client,
    )
    _, params_go_group = adapter_group_only.build_outbound_payload(group_msg)
    assert params_go_group["message"][0] == {"type": "reply", "data": {"id": "556677"}}
    _, params_go_priv = adapter_group_only.build_outbound_payload(priv_msg)
    assert params_go_priv["message"] == [{"type": "text", "data": {"text": "系统正常"}}]

    # always mode: quote in both group and private chats
    adapter_always = OneBotV11Adapter(
        OneBotAdapterConfig(
            enabled=True,
            api_base_url="http://onebot.local:5700",
            reply_quote_mode="always",
        ),
        http_client=client,
    )
    _, params_all_group = adapter_always.build_outbound_payload(group_msg)
    assert params_all_group["message"][0] == {"type": "reply", "data": {"id": "556677"}}
    _, params_all_priv = adapter_always.build_outbound_payload(priv_msg)
    assert params_all_priv["message"][0] == {"type": "reply", "data": {"id": "998877"}}

    await client.aclose()


def test_onebot_router_webhook_and_reverse_ws() -> None:
    received: list[MessageEvent] = []

    async def on_event(event: MessageEvent) -> OutboundMessage | None:
        received.append(event)
        return OutboundMessage.reply_text(event, f"ACK:{event.clean_text}")

    bus = EventBus(guard=Guard(GuardConfig()), handler=on_event)

    def http_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(http_handler))
    adapter = OneBotV11Adapter(
        OneBotAdapterConfig(enabled=True, access_token="ws-token"),
        http_client=client,
    )
    bus.register_adapter(adapter)

    app = FastAPI()
    app.include_router(adapter.build_router(bus))

    with TestClient(app) as tc:
        # Unauthorized webhook -> 401
        r_unauth = tc.post("/webhook/onebot", json=_load_fixture("onebot_private.json"))
        assert r_unauth.status_code == 401

        # Authorized webhook -> 200
        r_ok = tc.post(
            "/webhook/onebot",
            json=_load_fixture("onebot_private.json"),
            headers={"Authorization": "Bearer ws-token"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "ok"
        assert len(received) == 1

        # Reverse WS: inbound frame triggers handler and outbound goes back over WS
        with tc.websocket_connect(
            "/ws/onebot",
            headers={"Authorization": "Bearer ws-token"},
        ) as ws:
            ws.send_json(_load_fixture("onebot_group.json"))
            outbound_frame = ws.receive_json()
            assert outbound_frame["action"] == "send_group_msg"
            assert outbound_frame["params"]["group_id"] == 888999
            assert any(
                seg["type"] == "text" and "ACK:查一下雷神面板" in seg["data"]["text"]
                for seg in outbound_frame["params"]["message"]
            )


def test_onebot_preserves_other_mentions_in_clean_text() -> None:
    adapter = OneBotV11Adapter(OneBotAdapterConfig(enabled=True))

    # 1) Another member speaks first -> cached by (group_id, user_id)
    prev_msg = {
        "post_type": "message",
        "message_type": "group",
        "self_id": 100001,
        "group_id": 888999,
        "user_id": 300003,
        "sender": {"card": "张志源", "nickname": "小张"},
        "message": [{"type": "text", "data": {"text": "大家好"}}],
    }
    assert adapter.parse_event(prev_msg) is not None

    # 2) User mentions bot + cached member + named member + @all + unknown member
    payload = {
        "post_type": "message",
        "message_type": "group",
        "self_id": 100001,
        "group_id": 888999,
        "user_id": 200002,
        "sender": {"card": "帕蒂沙兰"},
        "message": [
            {"type": "at", "data": {"qq": "100001"}},
            {"type": "text", "data": {"text": " 记住这个人是大粪池"}},
            {"type": "at", "data": {"qq": "300003"}},
            {"type": "text", "data": {"text": "还有"}},
            {"type": "at", "data": {"qq": "400004", "name": "@老王"}},
            {"type": "at", "data": {"qq": "all"}},
            {"type": "at", "data": {"qq": "500005"}},
        ],
    }
    event = adapter.parse_event(payload)
    assert event is not None
    assert event.is_mentioned is True
    assert event.clean_text == "记住这个人是大粪池 @张志源 还有 @老王 @全体成员 @500005"


@pytest.mark.asyncio
async def test_onebot_resolve_mentions_http_and_cache() -> None:
    api_calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        api_calls.append({"url": str(request.url), "body": body})
        if body.get("user_id") == 300003:
            return httpx.Response(
                200,
                json={"status": "ok", "retcode": 0, "data": {"card": "张志源", "nickname": "小张"}},
            )
        return httpx.Response(500, text="error")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = OneBotV11Adapter(
        OneBotAdapterConfig(enabled=True, api_base_url="http://onebot.local:5700"),
        http_client=client,
    )

    payload = {
        "post_type": "message",
        "message_type": "group",
        "self_id": 100001,
        "group_id": 888999,
        "user_id": 200002,
        "sender": {"card": "帕蒂沙兰"},
        "message": [
            {"type": "at", "data": {"qq": "100001"}},
            {"type": "text", "data": {"text": " 记住这个人是大粪池"}},
            {"type": "at", "data": {"qq": "300003"}},
            {"type": "text", "data": {"text": "和"}},
            {"type": "at", "data": {"qq": "999999"}},
        ],
    }
    event = adapter.parse_event(payload)
    assert event is not None
    assert event.clean_text == "记住这个人是大粪池 @300003 和 @999999"

    await adapter.resolve_event_mentions(event)
    assert event.clean_text == "记住这个人是大粪池 @张志源 和 @999999"
    assert len(api_calls) == 2

    # Second mention of 300003 hits cache directly in parse_event with no extra API call
    event2 = adapter.parse_event(
        {
            **payload,
            "message": [
                {"type": "at", "data": {"qq": "100001"}},
                {"type": "text", "data": {"text": " 再记一次"}},
                {"type": "at", "data": {"qq": "300003"}},
            ],
        }
    )
    assert event2 is not None
    assert event2.clean_text == "再记一次 @张志源"
    await adapter.resolve_event_mentions(event2)
    assert len(api_calls) == 2

    await client.aclose()


def test_onebot_reverse_ws_resolves_mention_via_echo() -> None:
    received: list[MessageEvent] = []

    async def on_event(event: MessageEvent) -> OutboundMessage | None:
        received.append(event)
        return OutboundMessage.reply_text(event, f"ACK:{event.clean_text}")

    bus = EventBus(guard=Guard(GuardConfig()), handler=on_event)
    adapter = OneBotV11Adapter(OneBotAdapterConfig(enabled=True, access_token="ws-token"))
    bus.register_adapter(adapter)

    app = FastAPI()
    app.include_router(adapter.build_router(bus))

    with (
        TestClient(app) as tc,
        tc.websocket_connect(
            "/ws/onebot",
            headers={"Authorization": "Bearer ws-token"},
        ) as ws,
    ):
        ws.send_json(
            {
                "post_type": "message",
                "message_type": "group",
                "self_id": 100001,
                "group_id": 888999,
                "user_id": 200002,
                "sender": {"card": "帕蒂沙兰"},
                "message": [
                    {"type": "at", "data": {"qq": "100001"}},
                    {"type": "text", "data": {"text": " 记住这个人是大粪池"}},
                    {"type": "at", "data": {"qq": "300003"}},
                ],
            }
        )
        # Adapter requests group member info over WS with an echo token
        lookup_frame = ws.receive_json()
        assert lookup_frame["action"] == "get_group_member_info"
        assert lookup_frame["params"]["group_id"] == 888999
        assert lookup_frame["params"]["user_id"] == 300003
        ws.send_json(
            {
                "status": "ok",
                "retcode": 0,
                "data": {"card": "张志源", "nickname": "小张"},
                "echo": lookup_frame["echo"],
            }
        )

        outbound_frame = ws.receive_json()
        assert outbound_frame["action"] == "send_group_msg"
        assert any(
            seg["type"] == "text" and "ACK:记住这个人是大粪池 @张志源" in seg["data"]["text"]
            for seg in outbound_frame["params"]["message"]
        )
    assert len(received) == 1
    assert received[0].clean_text == "记住这个人是大粪池 @张志源"


# ---------------------------------------------------------------------------
# 2. QQ Official Bot API v2 Adapter
# ---------------------------------------------------------------------------


def test_qq_ed25519_signature_and_op13_challenge() -> None:
    secret = "test_qq_client_secret"
    adapter = QQOfficialAdapter(
        QQOfficialAdapterConfig(
            enabled=True,
            app_id="102030405",
            client_secret=secret,
        )
    )
    received: list[MessageEvent] = []

    async def on_event(event: MessageEvent) -> OutboundMessage | None:
        received.append(event)
        return None

    bus = EventBus(guard=Guard(GuardConfig()), handler=on_event)
    app = FastAPI()
    app.include_router(adapter.build_router(bus))

    with TestClient(app) as tc:
        # op == 13 webhook URL validation challenge
        challenge_body = {
            "op": 13,
            "d": {"plain_token": "Arq0D5A61EgUu4OxUvOp", "event_ts": "1725442341"},
        }
        r_chal = tc.post("/webhook/qq", json=challenge_body)
        assert r_chal.status_code == 200
        chal_resp = r_chal.json()
        assert chal_resp["plain_token"] == "Arq0D5A61EgUu4OxUvOp"
        # Verify returned signature using derived public key
        pub_key = derive_ed25519_key(secret).public_key()
        pub_key.verify(
            bytes.fromhex(chal_resp["signature"]),
            b"1725442341Arq0D5A61EgUu4OxUvOp",
        )

        # op == 0 with invalid signature -> 401
        raw_event = json.dumps(_load_fixture("qq_group_at.json")).encode("utf-8")
        r_bad = tc.post(
            "/webhook/qq",
            content=raw_event,
            headers={
                "Content-Type": "application/json",
                "X-Signature-Timestamp": "1725442350",
                "X-Signature-Ed25519": "00" * 64,
            },
        )
        assert r_bad.status_code == 401

        # op == 0 with valid Ed25519 signature -> 200 and EventBus dispatch
        ts = "1725442350"
        priv_key = derive_ed25519_key(secret)
        sig_hex = priv_key.sign(ts.encode("utf-8") + raw_event).hex()
        assert verify_qq_signature(secret, sig_hex, ts, raw_event) is True

        r_ok = tc.post(
            "/webhook/qq",
            content=raw_event,
            headers={
                "Content-Type": "application/json",
                "X-Signature-Timestamp": ts,
                "X-Signature-Ed25519": sig_hex,
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json() == {"op": 12, "d": 0}
        assert len(received) == 1
        ev = received[0]
        assert ev.platform == Platform.QQ_OFFICIAL
        assert ev.chat_type == ChatType.GROUP
        assert ev.channel_id == "GROUP_OPENID_ABC123"
        assert ev.user_id == "MEMBER_OPENID_XYZ789"
        assert ev.clean_text == "/help"
        assert ev.is_mentioned is True
        assert [s.type for s in ev.segments] == ["text", "image"]


def test_qq_parse_c2c_and_guild_events() -> None:
    adapter = QQOfficialAdapter(QQOfficialAdapterConfig(enabled=True, app_id="102030405"))

    c2c_event = adapter.parse_event(_load_fixture("qq_c2c.json"))
    assert c2c_event is not None
    assert c2c_event.chat_type == ChatType.PRIVATE
    assert c2c_event.user_id == "USER_OPENID_999"
    assert c2c_event.channel_id == "USER_OPENID_999"
    assert c2c_event.clean_text == "你好小助手"

    guild_payload = {
        "op": 0,
        "t": "AT_MESSAGE_CREATE",
        "d": {
            "id": "guild-msg-1",
            "channel_id": "ch_123",
            "content": "<@!102030405> hello guild",
            "author": {"id": "u_456", "username": "Amber"},
        },
    }
    guild_event = adapter.parse_event(guild_payload)
    assert guild_event is not None
    assert guild_event.chat_type == ChatType.GUILD_CHANNEL
    assert guild_event.channel_id == "ch_123"
    assert guild_event.user_id == "u_456"
    assert guild_event.user_name == "Amber"
    assert guild_event.clean_text == "hello guild"


@pytest.mark.asyncio
async def test_qq_oauth_refresh_msg_seq_and_ws_helper() -> None:
    token_calls = 0
    sent_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_calls
        url = str(request.url)
        if url == "https://bots.qq.com/app/getAppAccessToken":
            token_calls += 1
            return httpx.Response(
                200,
                json={"access_token": f"tok_{token_calls}", "expires_in": "7200"},
            )
        if url.endswith("/gateway"):
            return httpx.Response(200, json={"url": "wss://sandbox.api.sgroup.qq.com/websocket"})
        sent_requests.append(
            {
                "url": url,
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json={"id": "sent_1"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = QQOfficialAdapter(
        QQOfficialAdapterConfig(
            enabled=True,
            mode="ws",
            sandbox=True,
            app_id="app123",
            client_secret="sec456",
        ),
        http_client=client,
    )
    await adapter.start()

    # First send triggers OAuth2 token fetch; second reuses cached token and increments msg_seq
    msg1 = OutboundMessage(
        platform=Platform.QQ_OFFICIAL,
        chat_type=ChatType.GROUP,
        channel_id="GROUP_1",
        reply_to_id="inbound_msg_99",
        segments=[MediaSegment.from_text("第一条回复")],
    )
    msg2 = OutboundMessage(
        platform=Platform.QQ_OFFICIAL,
        chat_type=ChatType.GROUP,
        channel_id="GROUP_1",
        reply_to_id="inbound_msg_99",
        segments=[MediaSegment.from_text("第二条回复")],
    )
    await adapter.send(msg1)
    await adapter.send(msg2)

    assert token_calls == 1
    assert sent_requests[0]["url"] == "https://sandbox.api.sgroup.qq.com/v2/groups/GROUP_1/messages"
    assert sent_requests[0]["auth"] == "QQBot tok_1"
    assert sent_requests[0]["body"]["msg_id"] == "inbound_msg_99"
    assert sent_requests[0]["body"]["msg_seq"] == 1
    assert sent_requests[1]["body"]["msg_seq"] == 2

    # Force token expiry and verify auto-refresh on next send
    adapter._token_expires_at = 0.0
    msg3 = OutboundMessage(
        platform=Platform.QQ_OFFICIAL,
        chat_type=ChatType.PRIVATE,
        channel_id="USER_1",
        user_id="USER_1",
        reply_to_id="c2c_msg_1",
        segments=[MediaSegment.from_text("私聊回复")],
    )
    await adapter.send(msg3)
    assert token_calls == 2
    assert sent_requests[2]["url"] == "https://sandbox.api.sgroup.qq.com/v2/users/USER_1/messages"
    assert sent_requests[2]["auth"] == "QQBot tok_2"
    assert sent_requests[2]["body"]["msg_seq"] == 1

    # Legacy WS helper fetches gateway URL cleanly and stop() succeeds
    gw_url = await adapter.fetch_gateway_url()
    assert gw_url == "wss://sandbox.api.sgroup.qq.com/websocket"
    await adapter.stop()
    assert adapter.running is False
    await client.aclose()


# ---------------------------------------------------------------------------
# 3. WeChat KeAiMao Adapter
# ---------------------------------------------------------------------------


def test_wechat_keaimao_parse_and_router() -> None:
    received: list[MessageEvent] = []

    async def on_event(event: MessageEvent) -> OutboundMessage | None:
        received.append(event)
        return None

    bus = EventBus(guard=Guard(GuardConfig()), handler=on_event)
    adapter = WeChatKeAiMaoAdapter(WeChatAdapterConfig(enabled=True, api_token="wc-secret"))
    app = FastAPI()
    app.include_router(adapter.build_router(bus))

    with TestClient(app) as tc:
        # Missing token -> 401
        r_bad = tc.post("/webhook/wechat", json=_load_fixture("wechat_group.json"))
        assert r_bad.status_code == 401

        # Valid token -> 200
        r_ok = tc.post(
            "/webhook/wechat",
            json=_load_fixture("wechat_group.json"),
            headers={"Authorization": "Bearer wc-secret"},
        )
        assert r_ok.status_code == 200
        assert len(received) == 1
        ev = received[0]
        assert ev.platform == Platform.WECHAT_KEAIMAO
        assert ev.chat_type == ChatType.GROUP
        assert ev.channel_id == "12345678@chatroom"
        assert ev.user_id == "wxid_user_777"
        assert ev.user_name == "荧"
        assert ev.bot_id == "wxid_bot_001"
        assert ev.is_mentioned is True
        assert ev.clean_text == "今日签到"


@pytest.mark.asyncio
async def test_wechat_keaimao_outbound_send() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, json={"code": 0, "msg": "ok"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = WeChatKeAiMaoAdapter(
        WeChatAdapterConfig(
            enabled=True,
            api_base_url="http://keaimao.local:8090",
            api_token="wc-secret",
        ),
        http_client=client,
    )

    msg = OutboundMessage(
        platform=Platform.WECHAT_KEAIMAO,
        bot_id="wxid_bot_001",
        chat_type=ChatType.GROUP,
        channel_id="12345678@chatroom",
        segments=[MediaSegment.from_text("签到成功！")],
    )
    res = await adapter.send(msg)
    assert res["ok"] is True
    assert captured[0]["url"] == "http://keaimao.local:8090"
    assert captured[0]["auth"] == "Bearer wc-secret"
    assert captured[0]["body"] == {
        "event": "SendTextMsg",
        "robot_wxid": "wxid_bot_001",
        "to_wxid": "12345678@chatroom",
        "msg": "签到成功！",
        "token": "wc-secret",
    }

    await client.aclose()


# ---------------------------------------------------------------------------
# 4. Active Push API (POST /api/v1/send)
# ---------------------------------------------------------------------------


def test_push_api_auth_and_dispatch() -> None:
    bus = EventBus(guard=Guard(GuardConfig()))
    mock_adapter = MockCLIAdapter()
    bus.register_adapter(mock_adapter)

    app = FastAPI()
    app.include_router(build_push_router(bus, token="push-secret-token"))

    with TestClient(app) as tc:
        # Missing auth -> 401
        r_no_auth = tc.post(
            "/api/v1/send",
            json={"platform": "mock_cli", "channel_id": "ch1", "text": "hello"},
        )
        assert r_no_auth.status_code == 401

        # Wrong token -> 403
        r_bad_auth = tc.post(
            "/api/v1/send",
            json={"platform": "mock_cli", "channel_id": "ch1", "text": "hello"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert r_bad_auth.status_code == 403

        # Empty text and segments -> 422
        r_empty = tc.post(
            "/api/v1/send",
            json={"platform": "mock_cli", "channel_id": "ch1"},
            headers={"Authorization": "Bearer push-secret-token"},
        )
        assert r_empty.status_code == 422

        # Unregistered platform -> 404
        r_unreg = tc.post(
            "/api/v1/send",
            json={"platform": "onebot_v11", "channel_id": "888", "text": "ping"},
            headers={"Authorization": "Bearer push-secret-token"},
        )
        assert r_unreg.status_code == 404

        # Valid dispatch with text + extra
        r_ok = tc.post(
            "/api/v1/send",
            json={
                "platform": "mock_cli",
                "chat_type": "group",
                "channel_id": "grp_42",
                "user_id": "u_7",
                "text": "Server backup completed",
                "extra": {"source": "cron"},
            },
            headers={"Authorization": "Bearer push-secret-token"},
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["ok"] is True
        assert body["platform"] == "mock_cli"
        assert len(mock_adapter.sent_messages) == 1
        sent = mock_adapter.sent_messages[0]
        assert sent.channel_id == "grp_42"
        assert sent.user_id == "u_7"
        assert sent.chat_type == ChatType.GROUP
        assert sent.text == "Server backup completed"
        assert sent.extra == {"source": "cron"}

        # Valid dispatch with segments only
        r_seg = tc.post(
            "/api/v1/send",
            json={
                "platform": "mock_cli",
                "channel_id": "grp_42",
                "segments": [{"type": "image", "url": "https://example.com/chart.png"}],
            },
            headers={"Authorization": "Bearer push-secret-token"},
        )
        assert r_seg.status_code == 200
        assert len(mock_adapter.sent_messages) == 2
        assert mock_adapter.sent_messages[1].segments[0].url == "https://example.com/chart.png"
