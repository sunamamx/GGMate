"""Tests for Redis TTL memory, rolling summary compression, media indexing, group dedup, and OneBot forward."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from ggmate.adapters.onebot_v11 import OneBotV11Adapter
from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import BaseLLMClient, LLMResponse
from ggmate.agent.memory import (
    LongTermMemory,
    MemoryManager,
    ShortTermMemory,
    format_media_index_text,
)
from ggmate.config import GuardConfig, OneBotAdapterConfig, ProactiveChatConfig, RouterConfig
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
    ToolContext,
)
from ggmate.core.group_chat import GroupChatManager
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter
from ggmate.core.storage import Database
from ggmate.plugins.system.plugin import SessionResetPlugin


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeAsyncRedis:
    """Minimal in-memory async Redis double for testing list/string/TTL ops."""

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.strings: dict[str, str] = {}
        self.ttls: dict[str, int] = {}

    async def rpush(self, key: str, value: str) -> int:
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    async def ltrim(self, key: str, start: int, end: int) -> None:
        items = self.lists.get(key, [])
        n = len(items)
        s = max(0, n + start) if start < 0 else start
        e = (n + end) if end < 0 else end
        self.lists[key] = items[s : e + 1]

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.lists.get(key, [])
        n = len(items)
        s = max(0, n + start) if start < 0 else start
        e = (n + end) if end < 0 else end
        return list(items[s : e + 1])

    async def get(self, key: str) -> str | None:
        return self.strings.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.strings[key] = value
        if ex is not None:
            self.ttls[key] = ex

    async def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = seconds
        return True

    async def exists(self, key: str) -> int:
        return 1 if (key in self.strings or key in self.lists) else 0

    async def delete(self, key: str) -> int:
        removed = 0
        if key in self.lists:
            del self.lists[key]
            removed += 1
        if key in self.strings:
            del self.strings[key]
            removed += 1
        self.ttls.pop(key, None)
        return removed


class StubLLM(BaseLLMClient):
    def __init__(self, reply: str = "收到啦！") -> None:
        self.reply = reply
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.seen_messages.append(messages)
        return LLMResponse(content=self.reply)


@pytest.mark.asyncio
async def test_short_term_memory_redis_sliding_ttl_and_in_memory_expiry() -> None:
    fake_redis = FakeAsyncRedis()
    stm = ShortTermMemory(window_size=20, ttl_seconds=43200, redis_client=fake_redis)
    key = ("onebot_v11", "private", "u1", "u1")

    await stm.append_turn(key, "你好", "你好呀")
    await stm.set_summary(key, "之前聊过芙宁娜配队")

    rkey = stm._redis_key(key)
    skey = stm._redis_summary_key(key)
    assert fake_redis.ttls[rkey] == 43200
    assert fake_redis.ttls[skey] == 43200
    assert len(await stm.get_history(key)) == 2
    assert await stm.get_summary(key) == "之前聊过芙宁娜配队"

    # In-memory TTL expiry after 12 hours
    clock = FakeClock(1000.0)
    mem_stm = ShortTermMemory(window_size=20, ttl_seconds=43200, clock=clock)
    await mem_stm.append_turn(key, "早安", "早安！")
    await mem_stm.set_summary(key, "旧摘要")
    clock.advance(43100.0)
    assert len(await mem_stm.get_history(key)) == 2
    clock.advance(200.0)
    assert await mem_stm.get_history(key) == []
    assert await mem_stm.get_summary(key) == ""


@pytest.mark.asyncio
async def test_rolling_compression_keeps_recent_10_and_summarizes_long_reply(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'mem.db').as_posix()}")
    await db.init_db()

    summary_calls: list[str] = []

    async def fake_summarizer(prompt: str) -> str:
        summary_calls.append(prompt)
        if "机器人长回复" in prompt:
            return "芙宁娜推荐黄金剧团4件套+灰河渡手，配群奶。"
        return "历史摘要：用户讨论了芙宁娜配队与抽卡规划，含图片索引。"

    stm = ShortTermMemory(window_size=100, ttl_seconds=43200)
    mgr = MemoryManager(
        short_term=stm,
        long_term=LongTermMemory(db=db),
        summarizer=fake_summarizer,
        compress_threshold_tokens=1200,
        keep_recent_messages=10,
        assistant_summary_threshold_chars=600,
    )

    # First turn with an image + long assistant reply (>600 chars)
    long_reply = "芙宁娜配队攻略详情：" + ("黄金剧团四件套配合群奶快速叠层。" * 45)
    await mgr.save_turn(
        platform="onebot_v11",
        chat_type="private",
        channel_id="u1",
        user_id="u1",
        user_text="帮我看这张面板图",
        assistant_text=long_reply,
        user_segments=[MediaSegment.from_image(url="https://example.com/ganyu_panel.png")],
    )
    await mgr.wait_background_tasks()

    hist_after_first, _ = await mgr.load_context(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    assert "[图片索引:ganyu_panel.png]" in hist_after_first[0]["content"]
    assert hist_after_first[1]["content"].startswith("[长回复摘要]")

    # Add enough turns to exceed compress_threshold_tokens=1200
    for i in range(8):
        await mgr.save_turn(
            platform="onebot_v11",
            chat_type="private",
            channel_id="u1",
            user_id="u1",
            user_text=f"第{i}轮问题：" + ("测试上下文长度填充内容。" * 8),
            assistant_text=f"第{i}轮回复：" + ("这是一段中等长度的游戏建议回答。" * 8),
        )
    await mgr.wait_background_tasks()

    history, mem_ctx = await mgr.load_context(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    assert len(history) == 10
    assert "[Earlier Conversation Summary]" in mem_ctx
    assert "历史摘要" in mem_ctx

    await db.close()


def test_format_media_index_text() -> None:
    res = format_media_index_text(
        "看看这两个",
        [
            MediaSegment.from_image(url="https://cdn.example.com/abc/build.jpg"),
            MediaSegment(type="file", url="https://cdn.example.com/guide.md"),
        ],
    )
    assert res == "看看这两个 [图片索引:build.jpg] [文件索引:guide.md]"

    img_only = format_media_index_text("[image]", [MediaSegment.from_image(base64_data="AAAA")])
    assert img_only == "[图片索引:inline#1]"


@pytest.mark.asyncio
async def test_group_timeline_dedup_and_redis_hydrate(tmp_path: Path) -> None:
    fake_redis = FakeAsyncRedis()
    cfg = ProactiveChatConfig(enabled=True, ambient_window_size=20)
    gc1 = GroupChatManager(cfg, ttl_seconds=43200, redis_client=fake_redis)

    ev1 = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g100",
        user_id="u1",
        user_name="小明",
        raw_text="水神怎么配队",
        clean_text="水神怎么配队",
        segments=[
            MediaSegment.from_text("水神怎么配队"),
            MediaSegment.from_image(url="https://img.test/furina.png"),
        ],
    )
    gc1.record_user_message(ev1)
    gc1.record_bot_reply("onebot_v11", "g100", "配白术和那维莱特最省心")
    await gc1.wait_background_tasks()

    # Simulate service restart with fresh GroupChatManager instance backed by the same Redis
    gc2 = GroupChatManager(cfg, ttl_seconds=43200, redis_client=fake_redis)
    await gc2.hydrate_ambient("onebot_v11", "g100")
    ambient_text = gc2.format_ambient_context("onebot_v11", "g100", exclude_latest=False)
    assert "小明: 水神怎么配队 [图片索引:furina.png]" in ambient_text
    assert "GGMate(我): 配白术和那维莱特最省心" in ambient_text

    # Verify AutonomousAgent deduplicates group history (does not write duplicate turn to ShortTermMemory)
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'group.db').as_posix()}")
    await db.init_db()
    stm = ShortTermMemory()
    memory = MemoryManager(short_term=stm, long_term=LongTermMemory(db=db))
    llm = StubLLM(reply="对的，龙芙万白很稳！")
    agent = AutonomousAgent(
        llm=llm,
        registry=PluginRegistry(),
        memory=memory,
        group_chat=gc2,
    )

    ev2 = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g100",
        user_id="u1",
        user_name="小明",
        raw_text="那白术能换琴吗",
        clean_text="那白术能换琴吗",
    )
    gc2.record_user_message(ev2)
    ctx2 = ToolContext(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g100",
        user_id="u1",
    )
    out = await agent.handle(ev2, ctx2)
    assert out is not None and out.text == "对的，龙芙万白很稳！"
    # Personal ShortTermMemory must remain empty for group chats when group timeline is active
    personal_key = memory.make_session_key(
        platform="onebot_v11", chat_type="group", channel_id="g100", user_id="u1"
    )
    assert await stm.get_history(personal_key) == []
    # Only system + current user message (no duplicated personal history)
    assert len(llm.seen_messages[0]) == 2
    assert "配白术和那维莱特最省心" in llm.seen_messages[0][0]["content"]

    await db.close()


@pytest.mark.asyncio
async def test_onebot_forward_threshold_and_fallback() -> None:
    adapter = OneBotV11Adapter(
        OneBotAdapterConfig(
            enabled=True,
            api_base_url="http://onebot.local",
            forward_threshold_chars=320,
            forward_sender_name="GGMate",
            forward_sender_uin="123456",
        )
    )

    short_msg = OutboundMessage(
        platform=Platform.ONEBOT_V11,
        bot_id="888888",
        chat_type=ChatType.GROUP,
        channel_id="999",
        segments=[MediaSegment.from_text("这是一条短回复" * 20)],
    )
    action, params = adapter.build_outbound_payload(short_msg)
    assert action == "send_group_msg"
    assert params["group_id"] == 999

    long_text = ("一、核心机制\n" + "芙宁娜配队说明。" * 25) + "\n\n" + ("二、圣遗物\n" + "黄金剧团四件套。" * 25)
    long_group_msg = OutboundMessage(
        platform=Platform.ONEBOT_V11,
        bot_id="888888",
        chat_type=ChatType.GROUP,
        channel_id="999",
        segments=[
            MediaSegment.from_text(long_text),
            MediaSegment.from_image(url="https://img.test/card.png"),
        ],
    )
    f_action, f_params = adapter.build_outbound_payload(long_group_msg)
    assert f_action == "send_group_forward_msg"
    assert f_params["group_id"] == 999
    assert len(f_params["messages"]) >= 2
    assert f_params["messages"][0]["type"] == "node"
    assert f_params["messages"][0]["data"]["uin"] == "888888"
    assert f_params["messages"][-1]["data"]["content"][0]["type"] == "image"

    long_private_msg = OutboundMessage(
        platform=Platform.ONEBOT_V11,
        bot_id="888888",
        chat_type=ChatType.PRIVATE,
        channel_id="777",
        user_id="777",
        segments=[MediaSegment.from_text(long_text)],
    )
    pf_action, pf_params = adapter.build_outbound_payload(long_private_msg)
    assert pf_action == "send_private_forward_msg"
    assert pf_params["user_id"] == 777

    # Fallback to normal message if forward API returns HTTP error
    called_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_paths.append(request.url.path)
        if request.url.path.endswith("/send_group_forward_msg"):
            return httpx.Response(500, json={"status": "failed"})
        return httpx.Response(200, json={"status": "ok", "retcode": 0})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter_with_client = OneBotV11Adapter(
        OneBotAdapterConfig(enabled=True, api_base_url="http://onebot.local", forward_threshold_chars=320),
        http_client=http_client,
    )
    res = await adapter_with_client.send(long_group_msg)
    assert res["ok"] is True
    assert res["action"] == "send_group_msg"
    assert called_paths == ["/send_group_forward_msg", "/send_group_msg"]
    await http_client.aclose()


@pytest.mark.asyncio
async def test_group_long_bot_reply_async_summary_and_no_restart_duplication() -> None:
    from ggmate.config import GuardConfig, RouterConfig
    from ggmate.core.guard import Guard
    from ggmate.core.router import HybridRouter

    fake_redis = FakeAsyncRedis()
    cfg = ProactiveChatConfig(enabled=True, ambient_window_size=20)

    # Pre-populate Redis with 1 old message before simulated restart
    gc_before = GroupChatManager(cfg, ttl_seconds=43200, redis_client=fake_redis)
    gc_before.record_user_message(
        MessageEvent(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="g200",
            user_id="u1",
            user_name="甲",
            raw_text="重启前的聊天",
            clean_text="重启前的聊天",
        )
    )
    await gc_before.wait_background_tasks()

    async def fake_summarizer(prompt: str) -> str:
        return "精简摘要：龙芙万白最佳，充能160%。"

    # Simulated restart: fresh GroupChatManager wired into HybridRouter
    gc_after = GroupChatManager(
        cfg,
        ttl_seconds=43200,
        redis_client=fake_redis,
        summarizer=fake_summarizer,
        assistant_summary_threshold_chars=100,
    )
    long_reply = "详细攻略：" + ("那维莱特配芙宁娜万叶白术循环非常顺畅。" * 10)

    async def fake_ai(event: MessageEvent, ctx: ToolContext) -> OutboundMessage:
        # Must NOT contain the current incoming message duplicated in ambient context
        ambient = gc_after.format_ambient_context("onebot_v11", "g200", exclude_latest=True)
        assert "重启前的聊天" in ambient
        assert "重启后的第一条" not in ambient
        return OutboundMessage.reply_text(event, long_reply)

    router = HybridRouter(
        config=RouterConfig(proactive_chat=cfg),
        registry=PluginRegistry(),
        guard=Guard(GuardConfig()),
        ai_fallback_handler=fake_ai,
        group_chat=gc_after,
    )

    ev_new = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.GROUP,
        channel_id="g200",
        user_id="u2",
        user_name="乙",
        raw_text="重启后的第一条",
        clean_text="重启后的第一条",
        is_mentioned=True,
    )
    reply = await router.route(ev_new)
    assert reply is not None
    await gc_after.wait_background_tasks()

    # Bot's long reply in group ambient timeline should be asynchronously compressed
    ambient_after = gc_after.format_ambient_context("onebot_v11", "g200", exclude_latest=False)
    assert "[长回复摘要] 精简摘要：龙芙万白最佳，充能160%。" in ambient_after
    assert long_reply not in ambient_after


@pytest.mark.asyncio
async def test_new_command_clears_private_context_but_keeps_long_term_profile(
    tmp_path: Path,
) -> None:
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'reset.db').as_posix()}")
    await db.init_db()
    stm = ShortTermMemory(window_size=20, ttl_seconds=43200)
    memory = MemoryManager(short_term=stm, long_term=LongTermMemory(db=db))
    await memory.long_term.upsert_profile(
        platform="onebot_v11", user_id="u1", favorite_character="芙宁娜"
    )
    await memory.save_turn(
        platform="onebot_v11",
        chat_type="private",
        channel_id="u1",
        user_id="u1",
        user_text="水神怎么配队",
        assistant_text="配白术和那维莱特。",
    )
    key = memory.make_session_key(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    await stm.set_summary(key, "旧摘要：聊过水神配队")
    await memory.wait_background_tasks()

    registry = PluginRegistry()
    registry.register(SessionResetPlugin(memory=memory))
    router = HybridRouter(
        config=RouterConfig(),
        registry=registry,
        guard=Guard(GuardConfig()),
    )
    event = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
        raw_text="/new",
        clean_text="/new",
    )
    reply = await router.route(event)
    assert reply is not None and "新对话" in reply.text

    history, mem_ctx = await memory.load_context(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    assert history == []
    assert "[Earlier Conversation Summary]" not in mem_ctx
    # Long-term profile (bound accounts/preferences) is intentionally preserved
    assert "Favorite character: 芙宁娜" in mem_ctx
    await db.close()


@pytest.mark.asyncio
async def test_new_command_aborts_stale_background_compression(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'reset_race.db').as_posix()}")
    await db.init_db()
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking_summarizer(prompt: str) -> str:
        started.set()
        await release.wait()
        return "旧摘要不该复活"

    stm = ShortTermMemory(window_size=100, ttl_seconds=43200)
    mgr = MemoryManager(
        short_term=stm,
        long_term=LongTermMemory(db=db),
        summarizer=blocking_summarizer,
        compress_threshold_tokens=1000,
        keep_recent_messages=2,
    )
    key = mgr.make_session_key(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    for i in range(6):
        await stm.append_turn(
            key,
            f"第{i}轮问题：" + "上下文填充内容。" * 30,
            f"第{i}轮回复：" + "上下文填充内容。" * 30,
        )

    await mgr.save_turn(
        platform="onebot_v11",
        chat_type="private",
        channel_id="u1",
        user_id="u1",
        user_text="还有呢",
        assistant_text="稍等",
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    await mgr.clear_context(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    release.set()
    await mgr.wait_background_tasks()

    history, mem_ctx = await mgr.load_context(
        platform="onebot_v11", chat_type="private", channel_id="u1", user_id="u1"
    )
    assert history == []
    assert mem_ctx == ""
    await db.close()


@pytest.mark.asyncio
async def test_new_command_in_group_clears_ambient_timeline(tmp_path: Path) -> None:
    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'reset_group.db').as_posix()}")
    await db.init_db()
    fake_redis = FakeAsyncRedis()
    cfg = ProactiveChatConfig(enabled=True, ambient_window_size=20)
    gc = GroupChatManager(cfg, ttl_seconds=43200, redis_client=fake_redis)
    memory = MemoryManager(short_term=ShortTermMemory(), long_term=LongTermMemory(db=db))

    gc.record_user_message(
        MessageEvent(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="g300",
            user_id="u1",
            user_name="甲",
            raw_text="晚上打深渊吗",
            clean_text="晚上打深渊吗",
        )
    )
    gc.record_bot_reply("onebot_v11", "g300", "八点集合！")
    await gc.wait_background_tasks()
    ambient_key = "ggmate:ambient:onebot_v11:g300"
    assert "晚上打深渊吗" in gc.format_ambient_context("onebot_v11", "g300", exclude_latest=False)
    assert len(fake_redis.lists.get(ambient_key, [])) == 2

    registry = PluginRegistry()
    registry.register(SessionResetPlugin(memory=memory, group_chat=gc))
    router = HybridRouter(
        config=RouterConfig(proactive_chat=cfg),
        registry=registry,
        guard=Guard(GuardConfig()),
        group_chat=gc,
    )
    reply = await router.route(
        MessageEvent(
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="g300",
            user_id="u2",
            user_name="乙",
            raw_text="/new",
            clean_text="/new",
        )
    )
    assert reply is not None and "本群" in reply.text
    assert gc.format_ambient_context("onebot_v11", "g300", exclude_latest=False) == ""
    assert ambient_key not in fake_redis.lists
    await db.close()

