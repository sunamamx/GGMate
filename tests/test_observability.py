"""Offline unit & integration tests for Langfuse v3+ observability across all GGMate pipelines."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import BaseLLMClient, LLMResponse, LLMUsage, ToolCallRequest, _extract_usage
from ggmate.agent.memory import LongTermMemory, MemoryManager, ShortTermMemory
from ggmate.agent.rag import KnowledgeBase, WikiRAGPlugin
from ggmate.config import (
    GuardConfig,
    LangfuseConfig,
    ProactiveChatConfig,
    RAGConfig,
    RouterConfig,
)
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, Platform, ToolContext
from ggmate.core.group_chat import GroupChatManager
from ggmate.core.guard import Guard
from ggmate.core.observability import ObservabilityManager, sanitize_payload
from ggmate.core.plugin_sdk import BasePlugin, PluginRegistry, command
from ggmate.core.router import HybridRouter
from ggmate.core.storage import Database


@dataclass
class RecordedObs:
    name: str
    as_type: str
    trace_id: str
    parent_name: str | None = None
    trace_context: dict[str, Any] | None = None
    input: Any = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    model_parameters: dict[str, Any] | None = None
    usage_details: dict[str, int] | None = None
    level: str | None = None
    status_message: str | None = None
    propagated: dict[str, Any] = field(default_factory=dict)


class FakeLangfuseSpan:
    def __init__(self, record: RecordedObs) -> None:
        self._rec = record
        self.trace_id = record.trace_id

    def update(self, **kwargs: Any) -> None:
        if "output" in kwargs:
            self._rec.output = kwargs["output"]
        if "metadata" in kwargs and isinstance(kwargs["metadata"], dict):
            self._rec.metadata.update(kwargs["metadata"])
        if "model" in kwargs:
            self._rec.model = kwargs["model"]
        if "usage_details" in kwargs:
            self._rec.usage_details = kwargs["usage_details"]
        if "level" in kwargs:
            self._rec.level = kwargs["level"]
        if "status_message" in kwargs:
            self._rec.status_message = kwargs["status_message"]


class FakeLangfuseClient:
    """In-memory stub mirroring Langfuse v3/v5 `start_as_current_observation` + `propagate_attributes`."""

    def __init__(self) -> None:
        self.records: list[RecordedObs] = []
        self._stack: list[RecordedObs] = []
        self._trace_counter = 0
        self.flushed = False
        self.shutdown_called = False

    def create_trace_id(self) -> str:
        self._trace_counter += 1
        return f"trace-{self._trace_counter:04d}"

    def get_current_trace_id(self) -> str | None:
        return self._stack[-1].trace_id if self._stack else None

    @contextmanager
    def start_as_current_observation(
        self,
        *,
        name: str,
        as_type: str = "span",
        trace_context: dict[str, Any] | None = None,
        input: Any = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        model_parameters: dict[str, Any] | None = None,
        **_: Any,
    ) -> Iterator[FakeLangfuseSpan]:
        if trace_context and trace_context.get("trace_id"):
            tid = str(trace_context["trace_id"])
            parent_name = None
        elif self._stack:
            tid = self._stack[-1].trace_id
            parent_name = self._stack[-1].name
        else:
            tid = self.create_trace_id()
            parent_name = None

        rec = RecordedObs(
            name=name,
            as_type=as_type,
            trace_id=tid,
            parent_name=parent_name,
            trace_context=trace_context,
            input=input,
            metadata=dict(metadata or {}),
            model=model,
            model_parameters=model_parameters,
        )
        self.records.append(rec)
        self._stack.append(rec)
        try:
            yield FakeLangfuseSpan(rec)
        finally:
            self._stack.pop()

    @contextmanager
    def propagate_attributes(self, **kwargs: Any) -> Iterator[None]:
        if self._stack:
            self._stack[-1].propagated.update(kwargs)
        yield

    def flush(self) -> None:
        self.flushed = True

    def shutdown(self) -> None:
        self.shutdown_called = True


class BrokenLangfuseClient:
    """Stub whose every method raises to verify complete fault isolation."""

    def create_trace_id(self) -> str:
        raise RuntimeError("langfuse down")

    def get_current_trace_id(self) -> str:
        raise RuntimeError("langfuse down")

    @contextmanager
    def start_as_current_observation(self, **_: Any) -> Iterator[Any]:
        raise RuntimeError("langfuse down")
        yield  # pragma: no cover

    def flush(self) -> None:
        raise RuntimeError("flush failed")

    def shutdown(self) -> None:
        raise RuntimeError("shutdown failed")


class SequenceLLM(BaseLLMClient):
    """Deterministic fake LLM returning a scripted sequence of LLMResponses."""

    def __init__(self, responses: list[LLMResponse], model: str = "MiniMax-M2.5") -> None:
        self.model = model
        self.temperature = 0.5
        self.top_p = None
        self.max_tokens = 2048
        self.reasoning_effort = "medium"
        self._responses = list(responses)

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        del messages, tools, temperature, max_tokens
        return self._responses.pop(0)


class PingPlugin(BasePlugin):
    name = "ping_test"

    @command("ping", help="Simple ping command")
    async def cmd_ping(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        del event, ctx
        return f"pong:{args}"


def test_sanitize_payload_redacts_secrets_strips_base64_and_truncates() -> None:
    payload = {
        "cookie": "ltuid=123; ltoken=abc",
        "nested": {"stoken_v2": "secret_val", "safe": "ok"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 500},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/card.png"},
                    },
                ],
            }
        ],
        "_outbound_images": [{"base64_data": "BBBB"}, {"url": "https://a.com/1.png"}],
        "long_text": "x" * 1000,
    }
    cleaned = sanitize_payload(payload, max_chars=200)
    assert cleaned["cookie"] == "***REDACTED***"
    assert cleaned["nested"]["stoken_v2"] == "***REDACTED***"
    assert cleaned["nested"]["safe"] == "ok"
    assert cleaned["messages"][0]["content"][1]["image_url"]["url"].startswith(
        "[base64_media mime=image/png"
    )
    assert cleaned["messages"][0]["content"][2]["image_url"]["url"] == "https://example.com/card.png"
    assert "_outbound_images" not in cleaned
    assert cleaned["_outbound_images_count"] == 2
    assert "[truncated 800 chars]" in cleaned["long_text"]


def test_extract_usage_handles_openai_and_cached_reasoning_fields() -> None:
    completion = SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=1200,
            completion_tokens=300,
            total_tokens=1500,
            prompt_tokens_details=SimpleNamespace(cached_tokens=800),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=120),
        )
    )
    usage = _extract_usage(completion)
    assert usage is not None
    assert usage.to_langfuse_dict() == {
        "input": 1200,
        "output": 300,
        "total": 1500,
        "input_cache_read": 800,
        "output_reasoning": 120,
    }


@pytest.mark.asyncio
async def test_full_react_rag_and_async_summary_trace_hierarchy(tmp_path: Path) -> None:
    fake_lf = FakeLangfuseClient()
    obs = ObservabilityManager(
        LangfuseConfig(enabled=True, sample_rate=1.0),
        client=fake_lf,
        propagate_fn=fake_lf.propagate_attributes,
    )

    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'obs.db'}")
    await db.init_db()
    try:
        kb = KnowledgeBase(config=RAGConfig(parent_child_enabled=True), observability=obs)
        await kb.add_text(
            title="火神玛薇卡攻略",
            content="## 配队推荐\n" + ("玛薇卡与希诺宁、茜特菈莉组成融化队伤害极高。" * 20),
            metadata={"game": "genshin", "category": "guide"},
        )

        registry = PluginRegistry()
        registry.register(WikiRAGPlugin(registry=registry, kb=kb))

        async def _summarizer(prompt: str) -> str:
            with obs.generation("llm.summarize", model="MiniMax-M2.5", input=prompt) as g:
                g.update(
                    output={"content": "精炼摘要：玛薇卡融化队推荐希诺宁+茜特菈莉。"},
                    usage_details={"input": 200, "output": 30, "total": 230},
                )
            return "精炼摘要：玛薇卡融化队推荐希诺宁+茜特菈莉。"

        memory = MemoryManager(
            short_term=ShortTermMemory(window_size=20),
            long_term=LongTermMemory(db=db),
            summarizer=_summarizer,
            assistant_summary_threshold_chars=80,
            observability=obs,
        )

        long_final_reply = "玛薇卡配队详解：" + ("希诺宁减抗增伤、茜特菈莉挂冰触发融化。" * 10)
        llm = SequenceLLM(
            [
                LLMResponse(
                    content="",
                    tool_calls=[
                        ToolCallRequest(
                            id="call_1",
                            name="kb_search",
                            arguments={"query": "玛薇卡配队", "game": "genshin"},
                        )
                    ],
                    model="MiniMax-M2.5",
                    usage=LLMUsage(prompt_tokens=500, completion_tokens=40, total_tokens=540),
                ),
                LLMResponse(
                    content=long_final_reply,
                    model="MiniMax-M2.5",
                    usage=LLMUsage(
                        prompt_tokens=900,
                        completion_tokens=180,
                        total_tokens=1080,
                        cached_tokens=400,
                    ),
                ),
            ]
        )
        agent = AutonomousAgent(
            llm=llm,
            registry=registry,
            memory=memory,
            observability=obs,
        )
        router = HybridRouter(
            config=RouterConfig(),
            registry=registry,
            guard=Guard(GuardConfig()),
            ai_fallback_handler=agent.handle,
            observability=obs,
        )

        event = MessageEvent(
            event_id="evt-1",
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.PRIVATE,
            channel_id="u1",
            user_id="u1",
            raw_text="玛薇卡怎么配队",
            clean_text="玛薇卡怎么配队",
        )
        reply = await router.route(event)
        await memory.wait_background_tasks()
        assert reply is not None
        assert "玛薇卡" in reply.text

        names = [r.name for r in fake_lf.records]
        assert "ggmate.turn" in names
        assert "agent.load_memory" in names
        assert names.count("llm.chat") == 2
        assert "tool.kb_search" in names
        assert "rag.search" in names
        assert "agent.save_memory" in names
        assert "ggmate.memory.summarize_reply" in names
        assert "llm.summarize" in names

        turn_rec = next(r for r in fake_lf.records if r.name == "ggmate.turn")
        assert turn_rec.propagated["session_id"] == "onebot_v11:private:u1"
        assert turn_rec.propagated["user_id"] == "onebot_v11:u1"
        assert "private" in turn_rec.propagated["tags"]

        rag_rec = next(r for r in fake_lf.records if r.name == "rag.search")
        assert rag_rec.as_type == "retriever"
        assert rag_rec.parent_name == "tool.kb_search"
        assert rag_rec.output["returned_count"] >= 1
        assert "embed_ms" in rag_rec.output and "store_search_ms" in rag_rec.output

        gen_recs = [r for r in fake_lf.records if r.name == "llm.chat"]
        assert gen_recs[1].usage_details == {
            "input": 900,
            "output": 180,
            "total": 1080,
            "input_cache_read": 400,
        }

        bg_rec = next(r for r in fake_lf.records if r.name == "ggmate.memory.summarize_reply")
        assert bg_rec.trace_id != turn_rec.trace_id
        assert bg_rec.metadata["parent_trace_id"] == turn_rec.trace_id
        assert bg_rec.propagated["session_id"] == "onebot_v11:private:u1"

        await obs.aclose()
        assert fake_lf.flushed is True
        assert fake_lf.shutdown_called is True
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_group_noise_filtering_proactive_skip_and_group_summary(tmp_path: Path) -> None:
    fake_lf = FakeLangfuseClient()
    obs = ObservabilityManager(
        LangfuseConfig(enabled=True, trace_ignored_group_messages=False),
        client=fake_lf,
        propagate_fn=fake_lf.propagate_attributes,
    )
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'grp.db'}")
    await db.init_db()
    try:
        async def _summarizer(prompt: str) -> str:
            del prompt
            return "群长回复摘要"

        group_chat = GroupChatManager(
            ProactiveChatConfig(enabled=True, trigger_probability=0.0, ambient_window_size=10),
            rng=lambda: 0.99,
            summarizer=_summarizer,
            assistant_summary_threshold_chars=50,
            observability=obs,
        )
        registry = PluginRegistry()
        memory = MemoryManager(
            short_term=ShortTermMemory(window_size=10),
            long_term=LongTermMemory(db=db),
            observability=obs,
        )
        long_group_reply = "群聊详细攻略回复：" + ("推荐雷神国家队循环手法。" * 8)
        llm = SequenceLLM(
            [
                LLMResponse(content=long_group_reply, model="MiniMax-M2.5"),
            ]
        )
        agent = AutonomousAgent(
            llm=llm,
            registry=registry,
            memory=memory,
            group_chat=group_chat,
            observability=obs,
        )
        router = HybridRouter(
            config=RouterConfig(),
            registry=registry,
            guard=Guard(GuardConfig()),
            ai_fallback_handler=agent.handle,
            group_chat=group_chat,
            observability=obs,
        )

        # 1. Ignored ambient group message should create zero traces by default.
        ignored_evt = MessageEvent(
            event_id="g-1",
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="group-999",
            user_id="u2",
            raw_text="哈哈哈哈",
            clean_text="哈哈哈哈",
            is_mentioned=False,
        )
        assert await router.route(ignored_evt) is None
        assert fake_lf.records == []

        # 2. Mentioned message triggers trace + group_chat.evaluate + detached group reply summary.
        mentioned_evt = MessageEvent(
            event_id="g-2",
            platform=Platform.ONEBOT_V11,
            chat_type=ChatType.GROUP,
            channel_id="group-999",
            user_id="u2",
            raw_text="@纳西妲 雷神怎么配队",
            clean_text="雷神怎么配队",
            is_mentioned=True,
        )
        reply = await router.route(mentioned_evt)
        await group_chat.wait_background_tasks()
        assert reply is not None

        turn_rec = next(r for r in fake_lf.records if r.name == "ggmate.turn")
        assert turn_rec.propagated["session_id"] == "onebot_v11:group:group-999"
        assert any(r.name == "group_chat.evaluate" for r in fake_lf.records)

        bg_group_sum = next(r for r in fake_lf.records if r.name == "ggmate.group.summarize_reply")
        assert bg_group_sum.trace_id != turn_rec.trace_id
        assert bg_group_sum.metadata["parent_trace_id"] == turn_rec.trace_id
        assert bg_group_sum.propagated["session_id"] == "onebot_v11:group:group-999"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_fault_isolation_and_command_tracing() -> None:
    broken = BrokenLangfuseClient()
    obs = ObservabilityManager(
        LangfuseConfig(enabled=True, trace_commands=True),
        client=broken,
    )
    registry = PluginRegistry()
    registry.register(PingPlugin())
    router = HybridRouter(
        config=RouterConfig(),
        registry=registry,
        guard=Guard(GuardConfig()),
        observability=obs,
    )
    evt = MessageEvent(
        event_id="cmd-1",
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
        raw_text="#ping hello",
        clean_text="#ping hello",
        segments=[MediaSegment.from_text("#ping hello")],
    )
    reply = await router.route(evt)
    assert reply is not None
    assert reply.text == "pong:hello"
    await obs.aclose()


def test_sample_rate_zero_suppresses_trace_and_children() -> None:
    fake_lf = FakeLangfuseClient()
    obs = ObservabilityManager(
        LangfuseConfig(enabled=True, sample_rate=0.0),
        client=fake_lf,
        propagate_fn=fake_lf.propagate_attributes,
    )
    with (
        obs.trace("ggmate.turn", session_id="s1", user_id="u1"),
        obs.span("child.span"),
        obs.generation("child.gen", model="m1"),
    ):
        pass
    assert fake_lf.records == []


@pytest.mark.asyncio
async def test_memory_rolling_compression_emits_detached_trace(tmp_path: Path) -> None:
    fake_lf = FakeLangfuseClient()
    obs = ObservabilityManager(
        LangfuseConfig(enabled=True),
        client=fake_lf,
        propagate_fn=fake_lf.propagate_attributes,
    )
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'compress.db'}")
    await db.init_db()
    try:
        async def _summarizer(prompt: str) -> str:
            del prompt
            return "历史压缩摘要：用户咨询了雷神与草神配队。"

        memory = MemoryManager(
            short_term=ShortTermMemory(window_size=50),
            long_term=LongTermMemory(db=db),
            summarizer=_summarizer,
            compress_threshold_tokens=1000,
            keep_recent_messages=2,
            assistant_summary_threshold_chars=0,
            observability=obs,
        )
        with obs.trace("ggmate.turn", user_id="onebot_v11:u1", session_id="onebot_v11:private:u1") as t:
            parent_tid = t.trace_id
            for idx in range(3):
                await memory.save_turn(
                    platform="onebot_v11",
                    chat_type="private",
                    channel_id="u1",
                    user_id="u1",
                    user_text=f"第{idx}轮问题：" + ("详细描述" * 80),
                    assistant_text=f"第{idx}轮回复：" + ("详细回答" * 80),
                    parent_trace_id=parent_tid,
                )
        await memory.wait_background_tasks()

        comp_recs = [r for r in fake_lf.records if r.name == "ggmate.memory.compress_history"]
        assert len(comp_recs) >= 1
        assert comp_recs[0].trace_id != parent_tid
        assert comp_recs[0].metadata["parent_trace_id"] == parent_tid
        assert comp_recs[0].propagated["session_id"] == "onebot_v11:private:u1"
    finally:
        await db.close()


def test_real_langfuse_sdk_otel_detached_trace_isolation() -> None:
    """Smoke test against real langfuse v5 + OTel InMemorySpanExporter when installed."""
    langfuse_mod = pytest.importorskip("langfuse")
    otel_exp_mod = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    otel_ctx_mod = pytest.importorskip("opentelemetry.context")

    exporter = otel_exp_mod.InMemorySpanExporter()
    real_client = langfuse_mod.Langfuse(
        public_key="pk-test",
        secret_key="sk-test",
        host="http://127.0.0.1:3000",
        span_exporter=exporter,
    )
    obs = ObservabilityManager(
        LangfuseConfig(enabled=True),
        client=real_client,
        propagate_fn=langfuse_mod.propagate_attributes,
    )
    obs._otel_context_mod = otel_ctx_mod

    with obs.trace(
        "ggmate.turn",
        user_id="onebot_v11:u1",
        session_id="onebot_v11:private:u1",
        tags=["onebot_v11", "private"],
    ) as parent_t:
        parent_tid = parent_t.trace_id
        with obs.span("tool.kb_search", as_type="tool", input={"query": "芙宁娜"}):
            pass
        # Nested detached background trace must get a distinct OTel trace_id.
        with obs.trace(
            "ggmate.memory.summarize_reply",
            user_id="onebot_v11:u1",
            session_id="onebot_v11:private:u1",
            metadata={"parent_trace_id": parent_tid},
            detached=True,
        ):
            pass

    real_client.flush()
    spans = {sp.name: sp for sp in exporter.get_finished_spans()}
    assert "ggmate.turn" in spans
    assert "tool.kb_search" in spans
    assert "ggmate.memory.summarize_reply" in spans
    assert spans["ggmate.turn"].context.trace_id == spans["tool.kb_search"].context.trace_id
    assert (
        spans["ggmate.memory.summarize_reply"].context.trace_id
        != spans["ggmate.turn"].context.trace_id
    )
    assert spans["ggmate.turn"].attributes.get("session.id") == "onebot_v11:private:u1"
    assert spans["ggmate.turn"].attributes.get("user.id") == "onebot_v11:u1"

