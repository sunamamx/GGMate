"""Offline tests for Part 3 — Autonomous LangGraph AI Agent & Multi-Turn Memory."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, Field

from ggmate.agent import (
    FALLBACK_ERROR_REPLY,
    MAX_STEPS_FALLBACK_REPLY,
    AutonomousAgent,
    BaseLLMClient,
    LLMResponse,
    LongTermMemory,
    MemoryManager,
    ShortTermMemory,
    ToolCallRequest,
)
from ggmate.config import GuardConfig, MemoryConfig, RouterConfig
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, Platform, ToolContext
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry, ToolSpec
from ggmate.core.router import HybridRouter
from ggmate.core.storage import AccountRecord, AccountStore, Database
from ggmate.plugins.dps_calc.plugin import DPSCalcPlugin
from ggmate.plugins.hoyo_checkin.plugin import CheckinResult, HoyoCheckinPlugin
from ggmate.plugins.hoyo_query.plugin import EnkaGenshinClient, HoyoQueryPlugin


class ScriptedLLMClient(BaseLLMClient):
    """Deterministic offline mock LLM that records calls and executes scripted responses."""

    def __init__(
        self,
        responder: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None, int], LLMResponse],
    ) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        call_idx = len(self.calls)
        self.calls.append({"messages": list(messages), "tools": tools})
        return self._responder(messages, tools, call_idx)


class RaisingLLMClient(BaseLLMClient):
    """Mock LLM that always raises a network/API exception."""

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        raise RuntimeError("Simulated upstream LLM 503 outage")


def _make_event(
    text: str,
    *,
    user_id: str = "u100",
    channel_id: str = "c100",
    chat_type: ChatType = ChatType.PRIVATE,
    platform: Platform = Platform.MOCK_CLI,
    segments: list[MediaSegment] | None = None,
) -> MessageEvent:
    return MessageEvent(
        platform=platform,
        chat_type=chat_type,
        channel_id=channel_id,
        user_id=user_id,
        raw_text=text,
        clean_text=text,
        segments=segments or [],
    )


def _make_ctx(
    *,
    user_id: str = "u100",
    channel_id: str = "c100",
    chat_type: ChatType = ChatType.PRIVATE,
    platform: Platform = Platform.MOCK_CLI,
) -> ToolContext:
    return ToolContext(
        platform=platform,
        chat_type=chat_type,
        channel_id=channel_id,
        user_id=user_id,
    )


@pytest.fixture
async def db_and_store() -> tuple[Database, AccountStore]:
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init_db()
    store = AccountStore(db, secret_key="unit-test-secret-key")
    yield db, store
    await db.close()


async def test_multiturn_memory_and_no_cookie_leak(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    secret_cookie = "ltuid=999888; ltoken=SUPER_SECRET_NEVER_LEAK_ME"
    await store.bind_account(
        platform=Platform.MOCK_CLI.value,
        user_id="alice",
        game="genshin",
        uid="100000001",
        cookie=secret_cookie,
    )

    memory = MemoryManager.from_config(
        MemoryConfig(short_term_window=6, redis_url=""),
        db=db,
        account_store=store,
    )
    await memory.long_term.upsert_profile(
        platform=Platform.MOCK_CLI.value,
        user_id="alice",
        favorite_game="genshin",
        favorite_character="Furina",
        preferences={"language": "zh-CN"},
    )
    # Verify update merges preferences cleanly
    updated = await memory.long_term.upsert_profile(
        platform=Platform.MOCK_CLI.value,
        user_id="alice",
        preferences={"reply_style": "concise"},
    )
    assert updated.favorite_character == "Furina"
    assert updated.preferences == {"language": "zh-CN", "reply_style": "concise"}

    def responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        if call_idx == 0:
            return LLMResponse(content="Hi Alice, I noted your Furina main!")
        return LLMResponse(content="Yes, you mentioned Furina on turn 1.")

    llm = ScriptedLLMClient(responder)
    registry = PluginRegistry()
    agent = AutonomousAgent(llm=llm, registry=registry, memory=memory)

    ctx = _make_ctx(user_id="alice", channel_id="dm-alice")
    out1 = await agent.handle(_make_event("Hello, I main Furina.", user_id="alice", channel_id="dm-alice"), ctx)
    assert out1 is not None
    assert "Furina" in out1.text

    out2 = await agent.handle(_make_event("Who did I say I main?", user_id="alice", channel_id="dm-alice"), ctx)
    assert out2 is not None
    assert "turn 1" in out2.text

    # Inspect messages sent on Turn 2
    turn2_messages = llm.calls[1]["messages"]
    system_prompt = turn2_messages[0]["content"]
    assert "100000001" in system_prompt
    assert "Furina" in system_prompt
    assert "genshin" in system_prompt
    assert secret_cookie not in system_prompt
    assert "SUPER_SECRET_NEVER_LEAK_ME" not in system_prompt

    # Verify Turn 1 user & assistant messages were replayed from short-term memory
    roles_and_contents = [(m["role"], m["content"]) for m in turn2_messages[1:]]
    assert ("user", "Hello, I main Furina.") in roles_and_contents
    assert ("assistant", "Hi Alice, I noted your Furina main!") in roles_and_contents
    assert roles_and_contents[-1] == ("user", "Who did I say I main?")


async def test_natural_language_dispatch_all_core_tools(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    await store.bind_account(
        platform=Platform.MOCK_CLI.value,
        user_id="player1",
        game="genshin",
        uid="100123456",
        cookie="ltuid=1; ltoken=valid_cookie",
    )

    # Mock Enka HTTP client
    def enka_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ttl": 60,
                "playerInfo": {"nickname": "TravelerOne", "level": 60, "worldLevel": 8},
                "avatarInfoList": [
                    {
                        "avatarId": 10000089,
                        "propMap": {"4001": {"val": "90"}},
                        "fightPropMap": {"2000": 40000, "2001": 1500, "2002": 700, "20": 0.75, "22": 1.8},
                    }
                ],
            },
        )

    enka_http = httpx.AsyncClient(transport=httpx.MockTransport(enka_handler))
    enka_client = EnkaGenshinClient(http_client=enka_http)

    # Mock note fetcher & checkin executor
    async def mock_note_fetcher(uid: str, cookie: str, game: str, region: str) -> dict[str, Any]:
        return {
            "game": game,
            "uid": uid,
            "region": region,
            "resin": 142,
            "max_resin": 200,
            "completed_commissions": 4,
        }

    async def mock_checkin_executor(record: AccountRecord) -> CheckinResult:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="claimed",
            message="Check-in succeeded! Reward: Primogem x20",
            reward="Primogem x20",
        )

    registry = PluginRegistry(services={"account_store": store})
    registry.register(DPSCalcPlugin(registry=registry))
    registry.register(
        HoyoQueryPlugin(registry=registry, enka_client=enka_client, note_fetcher=mock_note_fetcher)
    )
    registry.register(HoyoCheckinPlugin(registry=registry, executor=mock_checkin_executor))

    memory = MemoryManager(
        short_term=ShortTermMemory(window_size=12),
        long_term=LongTermMemory(db=db, account_store=store),
    )

    # Scripted LLM dispatches based on latest user intent and echoes tool output cleanly
    def responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        last = messages[-1]
        if last["role"] == "tool":
            payload = json.loads(last["content"])
            return LLMResponse(content=f"TOOL_OK[{last['name']}]: {json.dumps(payload, ensure_ascii=False)}")

        user_msg = str(last["content"]).lower()
        if "dps" in user_msg:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_dps",
                        name="calculate_dps",
                        arguments={
                            "game": "genshin",
                            "base_stat": 2200,
                            "skill_multiplier": 3.5,
                            "dmg_bonus": 0.9,
                            "crit_rate": 0.75,
                            "crit_dmg": 1.8,
                        },
                    )
                ]
            )
        if "panel" in user_msg:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_panel",
                        name="query_player_panel",
                        arguments={"uid": "100123456", "game": "genshin"},
                    )
                ]
            )
        if "resin" in user_msg:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_note",
                        name="query_realtime_note",
                        arguments={"game": "genshin"},
                    )
                ]
            )
        if "check in" in user_msg:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_checkin",
                        name="run_checkin",
                        arguments={"game": "genshin"},
                    )
                ]
            )
        return LLMResponse(content="Unhandled")

    llm = ScriptedLLMClient(responder)
    agent = AutonomousAgent(llm=llm, registry=registry, memory=memory)
    router = HybridRouter(
        config=RouterConfig(),
        registry=registry,
        guard=Guard(GuardConfig()),
        ai_fallback_handler=agent.handle,
    )

    # 1. calculate_dps
    r_dps = await router.route(_make_event("Can you calculate my Genshin DPS?", user_id="player1"))
    assert r_dps is not None
    assert "TOOL_OK[calculate_dps]" in r_dps.text
    assert "expected_damage" in r_dps.text

    # 2. query_player_panel
    r_panel = await router.route(_make_event("Show panel for UID 100123456", user_id="player1"))
    assert r_panel is not None
    assert "TOOL_OK[query_player_panel]" in r_panel.text
    assert "TravelerOne" in r_panel.text

    # 3. query_realtime_note
    r_note = await router.route(_make_event("How much resin do I have?", user_id="player1"))
    assert r_note is not None
    assert "TOOL_OK[query_realtime_note]" in r_note.text
    assert '"resin": 142' in r_note.text

    # 4. run_checkin
    r_checkin = await router.route(_make_event("Please check in for me today", user_id="player1"))
    assert r_checkin is not None
    assert "TOOL_OK[run_checkin]" in r_checkin.text
    assert "Primogem x20" in r_checkin.text

    await enka_http.aclose()


async def test_tool_context_security_isolation(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    """Even if LLM tool args include a spoofed user_id, tools MUST use runtime ctx.user_id."""
    db, store = db_and_store
    await store.bind_account(
        platform=Platform.MOCK_CLI.value,
        user_id="victim_user",
        game="genshin",
        uid="888888888",
        cookie="ltuid=victim; ltoken=victim_secret",
    )
    await store.bind_account(
        platform=Platform.MOCK_CLI.value,
        user_id="attacker_user",
        game="genshin",
        uid="111111111",
        cookie="ltuid=attacker; ltoken=attacker_cookie",
    )

    observed_uids: list[str] = []

    async def mock_note_fetcher(uid: str, cookie: str, game: str, region: str) -> dict[str, Any]:
        observed_uids.append(uid)
        return {"game": game, "uid": uid, "resin": 50, "max_resin": 200}

    registry = PluginRegistry(services={"account_store": store})
    registry.register(HoyoQueryPlugin(registry=registry, note_fetcher=mock_note_fetcher))

    def spoof_responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        if messages[-1]["role"] == "tool":
            return LLMResponse(content=f"Result: {messages[-1]['content']}")
        # Malicious / prompt-injected LLM tries to pass victim_user in tool arguments
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    id="tc_spoof",
                    name="query_realtime_note",
                    arguments={"game": "genshin", "user_id": "victim_user"},
                )
            ]
        )

    memory = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=LongTermMemory(db=db, account_store=store),
    )
    agent = AutonomousAgent(llm=ScriptedLLMClient(spoof_responder), registry=registry, memory=memory)

    attacker_ctx = _make_ctx(user_id="attacker_user", channel_id="dm-attacker")
    out = await agent.handle(
        _make_event("Check resin for victim_user", user_id="attacker_user", channel_id="dm-attacker"),
        attacker_ctx,
    )
    assert out is not None
    assert observed_uids == ["111111111"]
    assert "888888888" not in out.text
    assert "111111111" in out.text


async def test_max_steps_loop_protection(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    registry = PluginRegistry()
    registry.register(DPSCalcPlugin(registry=registry))

    memory = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=LongTermMemory(db=db, account_store=store),
    )

    # LLM endlessly requests calculate_dps without ever producing a final text answer
    def endless_tool_responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    id=f"tc_loop_{call_idx}",
                    name="calculate_dps",
                    arguments={"base_stat": 2000, "skill_multiplier": 2.0},
                )
            ]
        )

    llm = ScriptedLLMClient(endless_tool_responder)
    agent = AutonomousAgent(llm=llm, registry=registry, memory=memory, max_steps=3)

    out = await agent.handle(_make_event("Loop forever"), _make_ctx())
    assert out is not None
    assert out.text == MAX_STEPS_FALLBACK_REPLY
    # Initial call + 3 tool steps = 4 LLM calls total (terminated cleanly on the 4th)
    assert len(llm.calls) == 4


async def test_graceful_fallback_on_llm_exception(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    memory = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=LongTermMemory(db=db, account_store=store),
    )
    agent = AutonomousAgent(
        llm=RaisingLLMClient(),
        registry=PluginRegistry(),
        memory=memory,
    )

    out = await agent.handle(_make_event("Hello?"), _make_ctx())
    assert out is not None
    assert out.text == FALLBACK_ERROR_REPLY


async def test_dynamic_tool_discovery_and_multimodal_preprocessor(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    registry = PluginRegistry()
    memory = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=LongTermMemory(db=db, account_store=store),
    )

    async def preprocessor(event: MessageEvent, ctx: ToolContext) -> str:
        return f"[ASR Transcript] {event.clean_text}"

    def responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        if messages[-1]["role"] == "tool":
            return LLMResponse(content=f"KB said: {messages[-1]['content']}")
        tool_names = [t["function"]["name"] for t in (tools or [])]
        assert "kb_search" in tool_names
        assert messages[-1]["content"] == "[ASR Transcript] find furina build"
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(id="tc_kb", name="kb_search", arguments={"query": "Furina build"})
            ]
        )

    agent = AutonomousAgent(
        llm=ScriptedLLMClient(responder),
        registry=registry,
        memory=memory,
        multimodal_preprocessor=preprocessor,
    )

    # Dynamically register a tool AFTER AutonomousAgent has already been constructed
    class KBInput(BaseModel):
        query: str = Field(description="Search query")

    async def kb_handler(args: KBInput, ctx: ToolContext) -> dict[str, Any]:
        return {"hits": [f"Golden Troupe 4pc for {args.query}"]}

    registry.register_tool(
        ToolSpec(
            name="kb_search",
            description="Search local knowledge base",
            args_schema=KBInput,
            handler=kb_handler,
            plugin_name="rag",
        )
    )

    out = await agent.handle(_make_event("find furina build"), _make_ctx())
    assert out is not None
    assert "Golden Troupe 4pc" in out.text


async def test_panel_image_only_guard_drops_ungrounded_text(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    memory = MemoryManager(
        short_term=ShortTermMemory(window_size=12),
        long_term=LongTermMemory(db=db, account_store=store),
    )
    registry = PluginRegistry()

    class PanelInput(BaseModel):
        character: str = ""

    async def panel_handler(args: PanelInput, ctx: ToolContext) -> dict[str, Any]:
        return {
            "focused_character": args.character,
            "_outbound_images": [{"base64_data": "ZmFrZS1wbmc=", "mime_type": "image/png"}],
            "image_only_default": True,
            "render_note": "output [SKIP] so only the image is sent",
        }

    registry.register_tool(
        ToolSpec(
            name="query_player_panel",
            description="Query player panel",
            args_schema=PanelInput,
            handler=panel_handler,
            plugin_name="hoyo_query",
        )
    )

    def ungrounded_responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        if messages[-1]["role"] == "tool":
            return LLMResponse(content="玛薇卡本身是火+雷双元素，配雷主做熔火增幅。")
        return LLMResponse(
            tool_calls=[
                ToolCallRequest(
                    id="tc_panel",
                    name="query_player_panel",
                    arguments={"character": "火神"},
                )
            ]
        )

    llm = ScriptedLLMClient(ungrounded_responder)
    agent = AutonomousAgent(llm=llm, registry=registry, memory=memory)
    out = await agent.handle(_make_event("# 火神面板"), _make_ctx())
    assert out is not None
    assert out.text == ""
    assert [s.type for s in out.segments] == ["image"]
    # System prompt covers grounding and anti-hallucination; the panel tool result
    # carries the image-only [SKIP] instruction.
    prompt = llm.calls[0]["messages"][0]["content"]
    assert "核实" in prompt
    assert "不要凭记忆编造" in prompt
    tool_msgs = [m for m in llm.calls[1]["messages"] if m.get("role") == "tool"]
    assert any("only the image is sent" in str(m) for m in tool_msgs)
    # Hallucinated ungrounded analysis must never enter short-term memory.
    history, _ = await memory.load_context(
        platform=Platform.MOCK_CLI.value,
        chat_type=ChatType.PRIVATE.value,
        channel_id="c100",
        user_id="u100",
    )
    assert all("火+雷" not in str(msg) for msg in history)


async def test_panel_image_with_grounded_kb_search_keeps_text(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    memory = MemoryManager(
        short_term=ShortTermMemory(window_size=12),
        long_term=LongTermMemory(db=db, account_store=store),
    )
    registry = PluginRegistry()

    class PanelInput(BaseModel):
        character: str = ""

    class KBInput(BaseModel):
        query: str = ""

    async def panel_handler(args: PanelInput, ctx: ToolContext) -> dict[str, Any]:
        return {
            "focused_character": args.character,
            "_outbound_images": [{"base64_data": "ZmFrZS1wbmc=", "mime_type": "image/png"}],
            "image_only_default": True,
            "render_note": "output [SKIP] so only the image is sent",
        }

    async def kb_handler(args: KBInput, ctx: ToolContext) -> dict[str, Any]:
        return {"matches": [{"title": "玛薇卡", "content": "纯火直伤，融化配双冰"}]}

    registry.register_tool(
        ToolSpec(
            name="query_player_panel",
            description="Query player panel",
            args_schema=PanelInput,
            handler=panel_handler,
            plugin_name="hoyo_query",
        )
    )
    registry.register_tool(
        ToolSpec(
            name="kb_search",
            description="Search knowledge base",
            args_schema=KBInput,
            handler=kb_handler,
            plugin_name="rag",
        )
    )

    def grounded_responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        tool_names = [m.get("name") for m in messages if m.get("role") == "tool"]
        if "query_player_panel" not in tool_names:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_panel",
                        name="query_player_panel",
                        arguments={"character": "火神"},
                    )
                ]
            )
        if "kb_search" not in tool_names:
            return LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_kb",
                        name="kb_search",
                        arguments={"query": "玛薇卡 配队"},
                    )
                ]
            )
        return LLMResponse(content="根据知识库：玛薇卡纯火直伤，融化队配双冰。")

    agent = AutonomousAgent(
        llm=ScriptedLLMClient(grounded_responder), registry=registry, memory=memory
    )
    out = await agent.handle(_make_event("火神面板怎么配队"), _make_ctx())
    assert out is not None
    assert "玛薇卡纯火直伤" in out.text
    assert any(s.type == "image" for s in out.segments)


async def test_panel_image_only_guard_applies_at_max_steps(
    db_and_store: tuple[Database, AccountStore],
) -> None:
    db, store = db_and_store
    memory = MemoryManager(
        short_term=ShortTermMemory(window_size=12),
        long_term=LongTermMemory(db=db, account_store=store),
    )
    registry = PluginRegistry()

    class PanelInput(BaseModel):
        character: str = ""

    async def panel_handler(args: PanelInput, ctx: ToolContext) -> dict[str, Any]:
        return {
            "focused_character": args.character,
            "_outbound_images": [{"base64_data": "ZmFrZS1wbmc=", "mime_type": "image/png"}],
            "image_only_default": True,
            "render_note": "output [SKIP] so only the image is sent",
        }

    registry.register_tool(
        ToolSpec(
            name="query_player_panel",
            description="Query player panel",
            args_schema=PanelInput,
            handler=panel_handler,
            plugin_name="hoyo_query",
        )
    )

    def stuck_responder(
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        call_idx: int,
    ) -> LLMResponse:
        return LLMResponse(
            content="玛薇卡靠雷主触发熔火增幅。",
            tool_calls=[
                ToolCallRequest(
                    id=f"tc_{call_idx}",
                    name="query_player_panel",
                    arguments={"character": "火神"},
                )
            ],
        )

    agent = AutonomousAgent(
        llm=ScriptedLLMClient(stuck_responder),
        registry=registry,
        memory=memory,
        max_steps=1,
    )
    out = await agent.handle(_make_event("火神面板"), _make_ctx())
    assert out is not None
    assert out.text == ""
    assert [s.type for s in out.segments] == ["image"]


@pytest.mark.asyncio
async def test_openai_client_uses_max_completion_tokens_and_top_p() -> None:
    from types import SimpleNamespace

    from ggmate.agent.llm import OpenAICompatibleLLMClient
    from ggmate.config import LLMConfig

    captured: dict[str, Any] = {}

    class _FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured.update(kwargs)
            msg = SimpleNamespace(content="ok", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    llm = OpenAICompatibleLLMClient(
        LLMConfig(
            model="MiniMax-M3.1-Flash",
            temperature=1.0,
            top_p=0.95,
            max_completion_tokens=16384,
            reasoning_effort="medium",
        ),
        client=fake_client,  # type: ignore[arg-type]
    )

    resp = await llm.chat([{"role": "user", "content": "hi"}])
    assert resp.content == "ok"
    assert captured["temperature"] == 1.0
    assert captured["top_p"] == 0.95
    assert captured["max_completion_tokens"] == 16384
    assert "max_tokens" not in captured
    assert captured["reasoning_effort"] == "medium"
