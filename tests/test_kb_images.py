"""Tests for KBImageStore, WikiRAGPlugin image commands/tools, Agent image replies, QQ upload, and sync CLI."""

from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ggmate.adapters.qq_official import QQOfficialAdapter
from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import BaseLLMClient, LLMResponse, ToolCallRequest
from ggmate.agent.memory import LongTermMemory, MemoryManager, ShortTermMemory
from ggmate.agent.rag import KnowledgeBase, WikiRAGPlugin
from ggmate.config import QQOfficialAdapterConfig
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
    ToolContext,
)
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.storage import AccountStore, Database, KBImageStore

FAKE_PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes-1234"
FAKE_PNG_B64 = base64.b64encode(FAKE_PNG).decode("ascii")


def _load_ingest_images_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ingest_images.py"
    spec = importlib.util.spec_from_file_location("ingest_images", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _ScriptedImageLLM(BaseLLMClient):
    """Calls `kb_find_image` on turn 1, then replies with text on turn 2."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        del tools
        self.calls.append(messages)
        if len(self.calls) == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_img_1",
                        name="kb_find_image",
                        arguments={"query": "冰神", "game": "genshin"},
                    )
                ],
            )
        return LLMResponse(content="这是安娜丝塔夏的一图流培养参考。")


@pytest.mark.asyncio
async def test_kb_image_store_crud_and_alias_search(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await db.init_db()
    store = KBImageStore(db)
    try:
        img_file = tmp_path / "anastasia.jpg"
        img_file.write_bytes(FAKE_PNG)

        rec = await store.upsert_image(
            image_id="genshin/安娜丝塔夏_西风驿站",
            title="安娜丝塔夏 一图流",
            file_path=str(img_file),
            game="genshin",
            entity_name="安娜丝塔夏",
            aliases=["冰神", "安娜"],
            source="西风驿站",
            version="7.3",
            mime_type="image/png",
            file_hash="abc123",
        )
        assert rec.entity_name == "安娜丝塔夏"
        assert rec.aliases == ["冰神", "安娜"]

        # Exact alias search
        hits = await store.search_images("冰神", game="genshin")
        assert len(hits) == 1
        assert hits[0].image_id == "genshin/安娜丝塔夏_西风驿站"

        # Wrong game filter returns empty
        assert await store.search_images("冰神", game="hsr") == []

        # Delete
        assert await store.delete_image("genshin/安娜丝塔夏_西风驿站") is True
        assert await store.get_image("genshin/安娜丝塔夏_西风驿站") is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_wiki_rag_plugin_addimg_and_cmd_img(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await db.init_db()
    store = KBImageStore(db)
    image_dir = tmp_path / "kb_images"
    plugin = WikiRAGPlugin(kb=KnowledgeBase(), image_store=store, image_dir=image_dir)
    ctx = ToolContext(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="1001",
        user_id="1001",
        is_owner=True,
    )
    try:
        add_event = MessageEvent(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.PRIVATE,
            channel_id="1001",
            user_id="1001",
            raw_text="/kb addimg 原神 安娜丝塔夏 西风驿站 7.3 别名=冰神",
            segments=[
                MediaSegment.from_text("/kb addimg 原神 安娜丝塔夏 西风驿站 7.3 别名=冰神"),
                MediaSegment.from_image(base64_data=FAKE_PNG_B64, mime_type="image/png"),
            ],
        )
        res = await plugin.cmd_kb(
            add_event,
            "addimg 原神 安娜丝塔夏 西风驿站 7.3 别名=冰神",
            ctx,
        )
        assert "Saved image" in res
        assert (image_dir / "genshin" / "安娜丝塔夏_西风驿站.png").is_file()

        list_res = await plugin.cmd_kb(add_event, "imgs", ctx)
        assert "安娜丝塔夏" in list_res
        assert "西风驿站" in list_res

        img_reply = await plugin.cmd_img(add_event, "冰神", ctx)
        assert isinstance(img_reply, OutboundMessage)
        assert any(s.type == "text" and "安娜丝塔夏" in (s.text or "") for s in img_reply.segments)
        img_segs = [s for s in img_reply.segments if s.type == "image"]
        assert len(img_segs) == 1
        assert img_segs[0].base64_data == FAKE_PNG_B64

        # Delete removes both DB record and local file inside image_dir
        del_res = await plugin.cmd_kb(add_event, "delimg genshin/安娜丝塔夏_西风驿站", ctx)
        assert "Deleted image" in del_res
        assert not (image_dir / "genshin" / "安娜丝塔夏_西风驿站.png").exists()

        # Unsupported URL scheme returns friendly error instead of crashing
        bad_url_event = MessageEvent(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.PRIVATE,
            channel_id="1001",
            user_id="1001",
            raw_text="/kb addimg 原神 芙宁娜",
            segments=[
                MediaSegment.from_text("/kb addimg 原神 芙宁娜"),
                MediaSegment.from_image(url="local_only_file.jpg"),
            ],
        )
        bad_res = await plugin.cmd_kb(bad_url_event, "addimg 原神 芙宁娜", ctx)
        assert "Unsupported image URL scheme" in bad_res
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_agent_attaches_image_without_leaking_base64_to_llm(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await db.init_db()
    store = KBImageStore(db)
    image_dir = tmp_path / "kb_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    img_path = image_dir / "anastasia.png"
    img_path.write_bytes(FAKE_PNG)
    await store.upsert_image(
        image_id="genshin/安娜丝塔夏",
        title="安娜丝塔夏 一图流",
        file_path=str(img_path),
        game="genshin",
        entity_name="安娜丝塔夏",
        aliases=["冰神"],
        mime_type="image/png",
    )

    registry = PluginRegistry()
    registry.register(WikiRAGPlugin(kb=KnowledgeBase(), image_store=store, image_dir=image_dir))
    llm = _ScriptedImageLLM()
    memory = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=LongTermMemory(db=db, account_store=AccountStore(db, "test-secret")),
    )
    agent = AutonomousAgent(llm=llm, registry=registry, memory=memory)

    event = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
        raw_text="发一下冰神的一图流",
    )
    ctx = ToolContext(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
    )
    try:
        out = await agent.handle(event, ctx)
        assert out is not None
        assert "安娜丝塔夏" in out.text
        img_segs = [s for s in out.segments if s.type == "image"]
        assert len(img_segs) == 1
        assert img_segs[0].base64_data == FAKE_PNG_B64

        # Ensure base64 payload was stripped before sending tool output back to LLM
        tool_msgs = [m for m in llm.calls[1] if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "_outbound_images" not in tool_msgs[0]["content"]
        assert FAKE_PNG_B64 not in tool_msgs[0]["content"]
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_qq_official_send_uploads_image_and_falls_back_on_error() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        calls.append((str(request.url), body))
        if request.url.path.endswith("/getAppAccessToken"):
            return httpx.Response(200, json={"access_token": "tok_123", "expires_in": 7200})
        if request.url.path.endswith("/files"):
            return httpx.Response(200, json={"file_info": "qq_media_file_info_xyz"})
        return httpx.Response(200, json={"id": "msg_ok"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter = QQOfficialAdapter(
        QQOfficialAdapterConfig(enabled=True, app_id="app1", client_secret="sec1"),
        http_client=client,
    )
    msg = OutboundMessage(
        platform=Platform.QQ_OFFICIAL,
        chat_type=ChatType.PRIVATE,
        channel_id="openid_1",
        user_id="openid_1",
        reply_to_id="in_1",
        segments=[
            MediaSegment.from_text("安娜丝塔夏 一图流"),
            MediaSegment.from_image(base64_data=FAKE_PNG_B64, mime_type="image/png"),
        ],
    )
    try:
        res = await adapter.send(msg)
        assert res["ok"] is True
        assert res["payload"]["msg_type"] == 7
        assert res["payload"]["media"] == {"file_info": "qq_media_file_info_xyz"}
        upload_calls = [c for c in calls if c[0].endswith("/v2/users/openid_1/files")]
        assert len(upload_calls) == 1
        assert upload_calls[0][1]["file_data"] == FAKE_PNG_B64
    finally:
        await client.aclose()

    # Verify fallback to plain text (msg_type=0) when /files upload fails
    def failing_upload_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/getAppAccessToken"):
            return httpx.Response(200, json={"access_token": "tok_123", "expires_in": 7200})
        if request.url.path.endswith("/files"):
            return httpx.Response(400, json={"message": "file_data not supported"})
        return httpx.Response(200, json={"id": "msg_fallback_ok"})

    fb_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_upload_handler))
    fb_adapter = QQOfficialAdapter(
        QQOfficialAdapterConfig(enabled=True, app_id="app1", client_secret="sec1"),
        http_client=fb_client,
    )
    try:
        fb_res = await fb_adapter.send(msg)
        assert fb_res["ok"] is True
        assert fb_res["payload"]["msg_type"] == 0
        assert "media" not in fb_res["payload"]
    finally:
        await fb_client.aclose()


@pytest.mark.asyncio
async def test_ingest_images_sync_skip_update_prune(tmp_path: Path) -> None:
    mod = _load_ingest_images_module()
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    await db.init_db()
    store = KBImageStore(db)
    img_root = tmp_path / "kb_images"
    genshin_dir = img_root / "genshin"
    genshin_dir.mkdir(parents=True)

    img_file = genshin_dir / "安娜丝塔夏_西风驿站_7.3.jpg"
    img_file.write_bytes(FAKE_PNG)
    (genshin_dir / "安娜丝塔夏_西风驿站_7.3.json").write_text(
        json.dumps({"aliases": ["冰神", "安娜"], "summary": "7.3 冰神一图流"}, ensure_ascii=False),
        encoding="utf-8",
    )

    try:
        s1 = await mod.sync_images(img_root, store)
        assert s1 == {"scanned": 1, "added": 1, "updated": 0, "skipped": 0, "pruned": 0, "failed": 0}
        rec = await store.get_image("genshin/安娜丝塔夏_西风驿站_7.3")
        assert rec is not None
        assert rec.entity_name == "安娜丝塔夏"
        assert rec.source == "西风驿站"
        assert rec.version == "7.3"
        assert rec.aliases == ["冰神", "安娜"]

        # Second sync skips unchanged
        s2 = await mod.sync_images(img_root, store)
        assert s2["skipped"] == 1 and s2["added"] == 0

        # Modify file -> updates
        img_file.write_bytes(FAKE_PNG + b"v2")
        s3 = await mod.sync_images(img_root, store)
        assert s3["updated"] == 1

        # Remove file + prune -> prunes
        img_file.unlink()
        s4 = await mod.sync_images(img_root, store, prune=True)
        assert s4["pruned"] == 1
        assert await store.list_images() == []
    finally:
        await db.close()
