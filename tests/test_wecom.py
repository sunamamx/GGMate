"""Unit and integration tests for the WeCom (Enterprise WeChat) adapter."""

from __future__ import annotations

import base64
import time
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ggmate.adapters.wecom import WeComAdapter, WeComCrypto, WeComCryptoError, _split_utf8_chunks
from ggmate.config import GuardConfig, WeComAdapterConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, Platform
from ggmate.core.guard import Guard

_TEST_CORP_ID = "ww1234567890abcdef"
_TEST_TOKEN = "ggmate_wecom_token_2027"
_TEST_AES_KEY = base64.b64encode(bytes(range(32))).decode("ascii").rstrip("=")


def _make_config(**overrides: Any) -> WeComAdapterConfig:
    defaults: dict[str, Any] = {
        "enabled": True,
        "webhook_path": "/webhook/wecom",
        "corp_id": _TEST_CORP_ID,
        "agent_id": 1000002,
        "secret": "test_corp_secret",
        "token": _TEST_TOKEN,
        "encoding_aes_key": _TEST_AES_KEY,
        "api_base_url": "https://wecom.test.local",
        "proxy_token": "proxy-secret-xyz",
    }
    defaults.update(overrides)
    return WeComAdapterConfig(**defaults)


def test_wecom_crypto_roundtrip_and_corp_id_check() -> None:
    crypto = WeComCrypto(
        token=_TEST_TOKEN,
        encoding_aes_key=_TEST_AES_KEY,
        corp_id=_TEST_CORP_ID,
    )
    plain = b"<xml><Content><![CDATA[hello ggmate]]></Content></xml>"
    encrypted = crypto.encrypt(plain)
    sig = crypto.compute_signature("1700000000", "nonce123", encrypted)

    assert crypto.verify_signature(sig, "1700000000", "nonce123", encrypted)
    assert not crypto.verify_signature("bad_sig", "1700000000", "nonce123", encrypted)
    assert crypto.decrypt(encrypted) == plain

    other_crypto = WeComCrypto(
        token=_TEST_TOKEN,
        encoding_aes_key=_TEST_AES_KEY,
        corp_id="ww_other_corp",
    )
    with pytest.raises(WeComCryptoError, match="CorpID mismatch"):
        other_crypto.decrypt(encrypted)


def test_split_utf8_chunks_respects_byte_limit() -> None:
    # Each Chinese character is 3 UTF-8 bytes
    text = ("原神攻略测试内容" * 100) + "\n" + ("星铁配队建议" * 100)
    chunks = _split_utf8_chunks(text, max_bytes=300)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.encode("utf-8")) <= 300
    assert "".join(chunks).replace("\n", "") == text.replace("\n", "")


def test_webhook_get_verify_and_post_async_dispatch() -> None:
    adapter = WeComAdapter(_make_config())
    crypto = WeComCrypto(
        token=_TEST_TOKEN,
        encoding_aes_key=_TEST_AES_KEY,
        corp_id=_TEST_CORP_ID,
    )

    received: list[MessageEvent] = []

    async def handler(event: MessageEvent) -> OutboundMessage | None:
        received.append(event)
        return None

    bus = EventBus(guard=Guard(GuardConfig()), handler=handler)
    bus.register_adapter(adapter)

    app = FastAPI()
    app.include_router(adapter.build_router(bus))

    with TestClient(app) as client:
        # 1. GET URL verification
        echostr = crypto.encrypt(b"echo_hello_123")
        ts = str(int(time.time()))
        nonce = "abc999"
        sig = crypto.compute_signature(ts, nonce, echostr)

        resp = client.get(
            "/webhook/wecom",
            params={
                "msg_signature": sig,
                "timestamp": ts,
                "nonce": nonce,
                "echostr": echostr,
            },
        )
        assert resp.status_code == 200
        assert resp.text == "echo_hello_123"

        # Invalid signature rejected
        bad_resp = client.get(
            "/webhook/wecom",
            params={
                "msg_signature": "deadbeef",
                "timestamp": ts,
                "nonce": nonce,
                "echostr": echostr,
            },
        )
        assert bad_resp.status_code == 403

        # 2. POST encrypted text message
        inner_xml = f"""<xml>
<ToUserName><![CDATA[{_TEST_CORP_ID}]]></ToUserName>
<FromUserName><![CDATA[ZhangSan]]></FromUserName>
<CreateTime>{ts}</CreateTime>
<MsgType><![CDATA[text]]></MsgType>
<Content><![CDATA[查询芙宁娜面板]]></Content>
<MsgId>9001002003</MsgId>
<AgentID>1000002</AgentID>
</xml>""".encode()
        enc_xml = crypto.encrypt(inner_xml)
        post_sig = crypto.compute_signature(ts, nonce, enc_xml)
        outer_xml = f"<xml><ToUserName><![CDATA[{_TEST_CORP_ID}]]></ToUserName><Encrypt><![CDATA[{enc_xml}]]></Encrypt></xml>"

        post_resp = client.post(
            "/webhook/wecom",
            params={"msg_signature": post_sig, "timestamp": ts, "nonce": nonce},
            content=outer_xml.encode("utf-8"),
        )
        assert post_resp.status_code == 200
        assert post_resp.text == "success"

        # Duplicate MsgId is ignored
        dup_resp = client.post(
            "/webhook/wecom",
            params={"msg_signature": post_sig, "timestamp": ts, "nonce": nonce},
            content=outer_xml.encode("utf-8"),
        )
        assert dup_resp.status_code == 200

    assert len(received) == 1
    assert received[0].platform == Platform.WECOM
    assert received[0].user_id == "ZhangSan"
    assert received[0].channel_id == "ZhangSan"
    assert received[0].clean_text == "查询芙宁娜面板"
    assert received[0].is_mentioned is True


@pytest.mark.asyncio
async def test_parse_xml_ignores_events_and_stale_messages() -> None:
    adapter = WeComAdapter(_make_config(max_message_age_seconds=60))
    now_ts = int(time.time())

    event_xml = f"""<xml>
<FromUserName><![CDATA[UserA]]></FromUserName>
<CreateTime>{now_ts}</CreateTime>
<MsgType><![CDATA[event]]></MsgType>
<Event><![CDATA[enter_agent]]></Event>
</xml>""".encode()
    ev, _ = adapter.parse_xml_event(event_xml)
    assert ev is None

    stale_xml = f"""<xml>
<FromUserName><![CDATA[UserA]]></FromUserName>
<CreateTime>{now_ts - 600}</CreateTime>
<MsgType><![CDATA[text]]></MsgType>
<Content><![CDATA[old message]]></Content>
<MsgId>old_1</MsgId>
</xml>""".encode()
    ev2, _ = adapter.parse_xml_event(stale_xml)
    assert ev2 is None


@pytest.mark.asyncio
async def test_send_text_and_image_with_token_refresh_and_proxy_header() -> None:
    calls: list[tuple[str, str, dict[str, str], Any]] = []
    token_count = 0
    send_attempts = 0

    def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal token_count, send_attempts
        calls.append((request.method, request.url.path, dict(request.headers), request.url.params))

        if request.url.path == "/cgi-bin/gettoken":
            token_count += 1
            return httpx.Response(
                200,
                json={"errcode": 0, "errmsg": "ok", "access_token": f"tok_{token_count}", "expires_in": 7200},
            )
        if request.url.path == "/cgi-bin/message/send":
            send_attempts += 1
            if send_attempts == 1:
                return httpx.Response(200, json={"errcode": 42001, "errmsg": "access_token expired"})
            return httpx.Response(200, json={"errcode": 0, "errmsg": "ok", "msgid": "m1"})
        if request.url.path == "/cgi-bin/media/upload":
            return httpx.Response(200, json={"errcode": 0, "errmsg": "ok", "media_id": "MEDIA_IMG_99"})
        return httpx.Response(404)

    adapter = WeComAdapter(_make_config())
    adapter._http = httpx.AsyncClient(
        transport=httpx.MockTransport(mock_handler),
        headers={"X-Proxy-Token": "proxy-secret-xyz"},
    )

    sample_png = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode("ascii")
    msg = OutboundMessage(
        platform=Platform.WECOM,
        chat_type=ChatType.PRIVATE,
        channel_id="ZhangSan",
        user_id="ZhangSan",
        segments=[
            MediaSegment.from_text("面板渲染完成"),
            MediaSegment.from_image(base64_data=f"data:image/png;base64,{sample_png}"),
        ],
    )
    res = await adapter.send(msg)
    await adapter.stop()

    assert res["ok"] is True
    assert token_count == 2  # initial + 1 automatic refresh on 42001
    assert any(path == "/cgi-bin/media/upload" for _, path, _, _ in calls)
    for _, _, hdrs, _ in calls:
        assert hdrs.get("x-proxy-token") == "proxy-secret-xyz"


@pytest.mark.asyncio
async def test_inbound_image_downloads_via_media_get() -> None:
    fake_img = b"\xff\xd8\xff\xe0fakejpeg"

    def mock_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/cgi-bin/gettoken":
            return httpx.Response(200, json={"errcode": 0, "access_token": "tok_img", "expires_in": 7200})
        if request.url.path == "/cgi-bin/media/get":
            return httpx.Response(200, content=fake_img, headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    adapter = WeComAdapter(_make_config())
    adapter._http = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))

    now_ts = int(time.time())
    img_xml = f"""<xml>
<FromUserName><![CDATA[ZhangSan]]></FromUserName>
<CreateTime>{now_ts}</CreateTime>
<MsgType><![CDATA[image]]></MsgType>
<PicUrl><![CDATA[https://pic.example/1.jpg]]></PicUrl>
<MediaId><![CDATA[MEDIA_IN_1]]></MediaId>
<MsgId>img_101</MsgId>
</xml>""".encode()

    event, media_id = adapter.parse_xml_event(img_xml)
    assert event is not None
    assert media_id == "MEDIA_IN_1"

    dispatched: list[MessageEvent] = []

    async def handler(ev: MessageEvent) -> OutboundMessage | None:
        dispatched.append(ev)
        return None

    bus = EventBus(guard=Guard(GuardConfig()), handler=handler)
    bus.register_adapter(adapter)

    await adapter._dispatch_async(bus, event, media_id)
    await adapter.stop()

    assert len(dispatched) == 1
    assert dispatched[0].segments[0].type == "image"
    assert dispatched[0].segments[0].base64_data == base64.b64encode(fake_img).decode("ascii")
    assert dispatched[0].segments[0].mime_type == "image/jpeg"
