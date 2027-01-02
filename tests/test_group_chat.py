"""Tests for group ambient memory, 3-state proactive chat, guardrails, and #chat plugin."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import BaseLLMClient, LLMResponse
from ggmate.agent.memory import LongTermMemory, MemoryManager, ShortTermMemory
from ggmate.config import GuardConfig, ProactiveChatConfig, RouterConfig
from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, Platform
from ggmate.core.group_chat import GroupChatManager, GroupChatPlugin
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter
from ggmate.core.storage import Database


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class SequencedRNG:
    def __init__(self, values: list[float]) -> None:
        self._values = list(values)

    def __call__(self) -> float:
        return self._values.pop(0) if self._values else 0.99


class StubLLM(BaseLLMClient):
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        del tools
        self.seen_messages.append(messages)
        text = self._replies.pop(0) if self._replies else "ok"
        return LLMResponse(content=text)


def _group_event(
    text: str,
    *,
    platform: Platform = Platform.ONEBOT_V11,
    channel_id: str = "g100",
    user_id: str = "u1",
    user_name: str = "群友A",
    is_mentioned: bool = False,
) -> MessageEvent:
    return MessageEvent(
        platform=platform,
        chat_type=ChatType.GROUP,
        channel_id=channel_id,
        user_id=user_id,
        user_name=user_name,
        raw_text=text,
        clean_text=text,
        is_mentioned=is_mentioned,
    )


def test_three_state_machine_idle_active_cooldown_cycle() -> None:
    clock = FakeClock()
    # First roll 0.5 (>=0.3 -> skip), second roll 0.2 (<0.3 -> enter ACTIVE), third roll 0.1 after cooldown
    rng = SequencedRNG([0.5, 0.2, 0.1])
    cfg = ProactiveChatConfig(
        enabled=True,
        platforms=["onebot_v11"],
        allowed_groups=["g100"],
        trigger_probability=0.3,
        active_duration_seconds=300,
    )
    mgr = GroupChatManager(cfg, clock=clock, rng=rng)

    # 1. IDLE miss (0.5 >= 0.3)
    d1 = mgr.evaluate(_group_event("今天深渊好难"), explicitly_triggered=False)
    assert not d1.should_reply
    assert d1.state == "idle"

    # 2. IDLE hit (0.2 < 0.3) -> ACTIVE for 300s
    d2 = mgr.evaluate(_group_event("新版本抽谁好"), explicitly_triggered=False)
    assert d2.should_reply
    assert d2.mode == "proactive"
    assert d2.state == "active"

    # 3. Within 5-min ACTIVE window -> replies freely without rolling
    clock.advance(120)
    d3 = mgr.evaluate(_group_event("我也想抽"), explicitly_triggered=False)
    assert d3.should_reply
    assert d3.mode == "active_chat"
    assert d3.state == "active"

    # 4. After 300s -> enters a random 50~70s COOLDOWN and skips proactive messages
    clock.advance(181)
    d4 = mgr.evaluate(_group_event("刚刚聊完"), explicitly_triggered=False)
    assert not d4.should_reply
    assert d4.state == "cooldown"
    assert d4.reason == "cooldown"
    remaining = mgr.get_status("onebot_v11", "g100")["remaining_seconds"]
    assert 50 <= remaining <= 70

    # 5. Still in cooldown after 40s (shorter than the 50s lower bound)
    clock.advance(40)
    d5 = mgr.evaluate(_group_event("还在冷却吗"), explicitly_triggered=False)
    assert not d5.should_reply
    assert d5.state == "cooldown"

    # 6. After the 50~70s cooldown (81s elapsed) -> returns to IDLE and rolls (0.1 < 0.3 -> ACTIVE again)
    clock.advance(41)
    d6 = mgr.evaluate(_group_event("又开始聊了"), explicitly_triggered=False)
    assert d6.should_reply
    assert d6.mode == "proactive"
    assert d6.state == "active"


def test_mention_overrides_cooldown_and_activates_free_chat() -> None:
    clock = FakeClock()
    rng = SequencedRNG([0.1])
    cfg = ProactiveChatConfig(
        enabled=True,
        platforms=["onebot_v11"],
        allowed_groups=["g100"],
        trigger_probability=0.3,
        active_duration_seconds=300,
        activate_on_mention=True,
    )
    mgr = GroupChatManager(cfg, clock=clock, rng=rng)

    # Trigger ACTIVE then expire into COOLDOWN
    assert mgr.evaluate(_group_event("hi"), explicitly_triggered=False).should_reply
    clock.advance(301)
    assert mgr.evaluate(_group_event("wait"), explicitly_triggered=False).state == "cooldown"

    # Explicit @mention during cooldown must still reply and re-enter ACTIVE
    dm = mgr.evaluate(_group_event("帮我看看配队", is_mentioned=True), explicitly_triggered=True)
    assert dm.should_reply
    assert dm.mode == "explicit"
    assert dm.state == "active"

    # Follow-up message without @ should now be handled in ACTIVE free chat
    clock.advance(30)
    df = mgr.evaluate(_group_event("圣遗物带什么"), explicitly_triggered=False)
    assert df.should_reply
    assert df.mode == "active_chat"


def test_platform_and_group_whitelist_and_safety_guardrail() -> None:
    clock = FakeClock()
    rng = SequencedRNG([0.0, 0.0, 0.0])
    cfg = ProactiveChatConfig(
        enabled=True,
        platforms=["onebot_v11"],
        allowed_groups=["g100"],
        trigger_probability=1.0,
        blocked_keywords=["自定义敏感词"],
    )
    mgr = GroupChatManager(cfg, clock=clock, rng=rng)

    # Disallowed platform (QQ Official) is skipped
    d_qq = mgr.evaluate(
        _group_event("聊聊原神", platform=Platform.QQ_OFFICIAL, channel_id="g100"),
        explicitly_triggered=False,
    )
    assert not d_qq.should_reply
    assert d_qq.reason == "proactive_disabled"

    # Disallowed group ID is skipped
    d_other = mgr.evaluate(_group_event("聊聊原神", channel_id="g999"), explicitly_triggered=False)
    assert not d_other.should_reply
    assert d_other.reason == "proactive_disabled"

    # Built-in political keyword is hard-blocked (both proactive and explicit)
    d_pol = mgr.evaluate(_group_event("我们来键政吧"), explicitly_triggered=False)
    assert not d_pol.should_reply
    assert d_pol.reason == "safety_blocked"

    d_pol_mention = mgr.evaluate(
        _group_event("你怎么看政治体制", is_mentioned=True), explicitly_triggered=True
    )
    assert not d_pol_mention.should_reply
    assert d_pol_mention.reason == "safety_blocked"

    # Custom blocked keyword in recent ambient context also blocks proactive chime-in
    # AND is stripped from formatted ambient context passed to LLM
    mgr.record_user_message(_group_event("刚才提到了自定义敏感词"))
    mgr.record_user_message(_group_event("正常聊一句原神"))
    d_ctx = mgr.evaluate(_group_event("哈哈真的吗"), explicitly_triggered=False)
    assert not d_ctx.should_reply
    assert d_ctx.reason == "safety_blocked"
    formatted = mgr.format_ambient_context("onebot_v11", "g100", exclude_latest=False)
    assert "自定义敏感词" not in formatted
    assert "正常聊一句原神" in formatted

    # Nested busy_guard uses reference counting so inner @mention release doesn't clear outer lock
    with mgr.busy_guard("onebot_v11", "g100"):
        with mgr.busy_guard("onebot_v11", "g100"):
            assert mgr.evaluate(_group_event("忙1"), explicitly_triggered=False).reason == "in_flight_busy"
        assert mgr.evaluate(_group_event("忙2"), explicitly_triggered=False).reason == "in_flight_busy"


@pytest.mark.asyncio
async def test_router_busy_guard_ambient_context_skip_and_chat_command() -> None:
    clock = FakeClock()
    rng = SequencedRNG([0.1])
    proactive_cfg = ProactiveChatConfig(
        enabled=True,
        platforms=["onebot_v11"],
        allowed_groups=["g100"],
        trigger_probability=0.3,
        active_duration_seconds=300,
    )
    router_cfg = RouterConfig(proactive_chat=proactive_cfg)
    mgr = GroupChatManager(proactive_cfg, clock=clock, rng=rng)
    registry = PluginRegistry()
    registry.register(GroupChatPlugin(manager=mgr))
    guard = Guard(GuardConfig(owner_ids=["owner_1"]))

    started = asyncio.Event()
    release = asyncio.Event()
    handled_texts: list[str] = []

    async def slow_ai(event: MessageEvent, ctx: Any) -> OutboundMessage | None:
        del ctx
        handled_texts.append(event.clean_text)
        started.set()
        await release.wait()
        return OutboundMessage.reply_text(event, "我也觉得不错！")

    router = HybridRouter(
        config=router_cfg,
        registry=registry,
        guard=guard,
        ai_fallback_handler=slow_ai,
        group_chat=mgr,
    )

    # Start first proactive reply (holds busy_guard)
    t1 = asyncio.create_task(router.route(_group_event("今天抽卡欧了", user_name="小明")))
    await started.wait()

    # Second message arrives while bot is still thinking -> skipped, but recorded in ambient buffer
    r2 = await router.route(_group_event("我也出金了", user_name="小红"))
    assert r2 is None

    release.set()
    r1 = await t1
    assert r1 is not None
    assert handled_texts == ["今天抽卡欧了"]

    ambient = mgr.format_ambient_context("onebot_v11", "g100", exclude_latest=False)
    assert "小明: 今天抽卡欧了" in ambient
    assert "小红: 我也出金了" in ambient
    assert "GGMate(我): 我也觉得不错！" in ambient

    # Owner #chat off disables proactive chat; #chat status reports status
    off_reply = await router.route(_group_event("#chat off", user_id="owner_1"))
    assert off_reply is not None and "已关闭" in off_reply.text
    assert not mgr.is_proactive_enabled("onebot_v11", "g100")

    status_reply = await router.route(_group_event("#chat status", user_id="owner_1"))
    assert status_reply is not None and "关闭" in status_reply.text

    on_reply = await router.route(_group_event("#chat on", user_id="owner_1"))
    assert on_reply is not None and "已开启" in on_reply.text
    assert mgr.is_proactive_enabled("onebot_v11", "g100")


@pytest.mark.asyncio
async def test_agent_injects_ambient_context_and_honors_skip(tmp_path: Path) -> None:
    cfg = ProactiveChatConfig(enabled=True, platforms=["onebot_v11"], allowed_groups=["g100"])
    mgr = GroupChatManager(cfg, rng=SequencedRNG([0.0]))
    mgr.record_user_message(_group_event("大家觉得飞霄配队怎么带", user_name="张三"))

    db = Database(f"sqlite+aiosqlite:///{(tmp_path / 'gc.db').as_posix()}")
    await db.init_db()
    try:
        llm = StubLLM(["[SKIP] 话题不相关，保持沉默", "飞霄配知更鸟和砂金很稳！"])
        registry = PluginRegistry()
        memory = MemoryManager(short_term=ShortTermMemory(), long_term=LongTermMemory(db=db))
        agent = AutonomousAgent(llm=llm, registry=registry, memory=memory, group_chat=mgr)
        router = HybridRouter(
            config=RouterConfig(proactive_chat=cfg),
            registry=registry,
            guard=Guard(GuardConfig()),
            ai_fallback_handler=agent.handle,
            group_chat=mgr,
        )

        # First proactive reply returns [SKIP] -> suppressed (None)
        r_skip = await router.route(_group_event("随便聊聊别的", user_name="李四"))
        assert r_skip is None
        assert "张三: 大家觉得飞霄配队怎么带" in llm.seen_messages[0][0]["content"]
        assert "Safety guardrail" in llm.seen_messages[0][0]["content"]

        # Second reply in ACTIVE state returns normal text without forcing quote reply_to_id
        r_ok = await router.route(_group_event("飞霄光锥带什么", user_name="李四"))
        assert r_ok is not None
        assert "飞霄配知更鸟" in r_ok.text
        assert r_ok.reply_to_id is None
    finally:
        await db.close()
