"""Unit tests for RAG reranking, web_search tool, and agent max-steps synthesis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ggmate.agent.graph import (
    FINAL_STEP_SYNTHESIS_PROMPT,
    MAX_STEPS_FALLBACK_REPLY,
    AutonomousAgent,
)
from ggmate.agent.llm import BaseLLMClient, LLMResponse, ToolCallRequest
from ggmate.agent.memory import LongTermMemory, MemoryManager, ShortTermMemory
from ggmate.agent.rag import (
    BaseReranker,
    KnowledgeBase,
    OpenAICompatibleReranker,
    WikiRAGPlugin,
)
from ggmate.agent.web_search import WebSearchClient, WebSearchPlugin
from ggmate.config import RAGConfig, WebSearchConfig
from ggmate.core.events import ChatType, MessageEvent, Platform, ToolContext
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.storage import AccountStore, Database


class _StubReranker(BaseReranker):
    def __init__(self, scores: list[float] | None = None, *, fail: bool = False) -> None:
        self.scores = scores or []
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    async def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        self.calls.append((query, list(documents)))
        if self.fail:
            raise RuntimeError("rerank service unavailable")
        pairs = [
            (i, self.scores[i] if i < len(self.scores) else 0.0)
            for i in range(len(documents))
        ]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs


def test_reranker_auto_sigmoid_normalization() -> None:
    reranker = OpenAICompatibleReranker(
        base_url="http://127.0.0.1:8084/v1",
        score_mode="auto",
    )
    assert reranker.endpoint == "http://127.0.0.1:8084/v1/rerank"

    # Raw logits from llama.cpp bge-reranker-v2-m3 should be sigmoid-normalized to (0, 1)
    norm_logits = reranker._normalize_scores([(2, 3.7155), (1, -1.0679), (0, -3.6910)])
    scores_map = dict(norm_logits)
    assert scores_map[2] > 0.95
    assert 0.20 < scores_map[1] < 0.30
    assert scores_map[0] < 0.05

    # Already-normalized [0, 1] scores stay untouched in auto mode
    norm_probs = reranker._normalize_scores([(0, 0.85), (1, 0.12)])
    assert norm_probs == [(0, 0.85), (1, 0.12)]

    # Local loopback endpoint disables proxy env inheritance
    assert reranker._trust_env is False
    remote_reranker = OpenAICompatibleReranker(
        base_url="https://api.jina.ai/v1",
        score_mode="sigmoid",
    )
    assert remote_reranker._trust_env is True
    # Explicit sigmoid mode normalizes even when all logits fall inside [0, 1]
    forced = dict(remote_reranker._normalize_scores([(0, 0.2), (1, 0.5)]))
    assert 0.54 < forced[0] < 0.56
    assert 0.62 < forced[1] < 0.63


async def test_kb_search_rerank_filters_low_score_and_emits_miss_hint() -> None:
    cfg = RAGConfig(
        backend="memory",
        parent_child_enabled=False,
        rerank_enabled=True,
        rerank_min_score=0.35,
    )
    # Scores all below threshold -> should filter out everything
    reranker = _StubReranker(scores=[0.25, 0.05])
    kb = KnowledgeBase(config=cfg, reranker=reranker)
    await kb.add_text("那维莱特攻略", "那维莱特是枫丹最高审判官，水元素法器主C。")
    await kb.add_text("深渊剧情", "黑夜降临时神秘男子出现在遗迹门口。")

    registry = PluginRegistry()
    plugin = WikiRAGPlugin(registry=registry, kb=kb)
    registry.register(plugin)

    ctx = ToolContext(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
    )
    res = await registry.execute_tool("kb_search", {"query": "神秘怕黑男是谁"}, ctx)
    assert res["count"] == 0
    assert res["matched"] is False
    assert res["results"] == []
    assert "web_search" in res["hint"]
    assert len(reranker.calls) == 1


async def test_kb_search_rerank_promotes_top_hit_and_falls_back_on_error() -> None:
    cfg = RAGConfig(
        backend="memory",
        parent_child_enabled=False,
        rerank_enabled=True,
        rerank_min_score=0.35,
    )
    # First test: reranker promotes index 1 above index 0 and drops index 0
    reranker = _StubReranker(scores=[0.10, 0.92])
    kb = KnowledgeBase(config=cfg, reranker=reranker)
    await kb.add_text("文档A", "alpha beta gamma")
    await kb.add_text("文档B", "alpha beta delta")

    hits = await kb.search("alpha beta", top_k=4)
    assert len(hits) == 1
    assert hits[0].score == pytest.approx(0.92)

    # Second test: reranker error falls back gracefully to vector store hits
    kb.reranker = _StubReranker(fail=True)
    fallback_hits = await kb.search("alpha beta", top_k=4)
    assert len(fallback_hits) == 2


async def test_web_search_minimax_bocha_tavily_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    class _FakeResponse:
        def __init__(self, payload: dict[str, Any], status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeAsyncClient:
        def __init__(self, *, timeout: float) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def post(
            self,
            url: str,
            *,
            json: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None,
        ) -> _FakeResponse:
            del headers
            captured_requests.append((url, json or {}))
            if "coding_plan/search" in url:
                return _FakeResponse(
                    {
                        "organic": [
                            {
                                "title": "神秘怕黑男是谁 - B站",
                                "link": "https://bilibili.com/video/BV123",
                                "snippet": "玩家用来调侃某角色的社区热梗",
                                "date": "2026-12-01",
                            }
                        ]
                    }
                )
            if "bochaai.com" in url:
                return _FakeResponse(
                    {
                        "data": {
                            "webPages": {
                                "value": [
                                    {
                                        "name": "博查命中",
                                        "url": "https://nga.cn/1",
                                        "summary": "社区讨论摘要",
                                    }
                                ]
                            }
                        }
                    }
                )
            if "tavily.com" in url:
                return _FakeResponse(
                    {
                        "results": [
                            {
                                "title": "Tavily Hit",
                                "url": "https://example.com",
                                "content": "Detailed snippet",
                            }
                        ]
                    }
                )
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    # 1. MiniMax with fallback LLM key
    mm_client = WebSearchClient(
        WebSearchConfig(enabled=True, provider="minimax"),
        fallback_api_key="sk-mm-key",
    )
    mm_hits = await mm_client.search("神秘怕黑男是谁")
    assert len(mm_hits) == 1
    assert mm_hits[0].title == "神秘怕黑男是谁 - B站"
    assert captured_requests[-1][1] == {"q": "神秘怕黑男是谁"}

    # 2. Bocha
    bocha_client = WebSearchClient(
        WebSearchConfig(enabled=True, provider="bocha", api_key="bocha-key")
    )
    bocha_hits = await bocha_client.search("神秘怕黑男是谁", max_results=3)
    assert len(bocha_hits) == 1
    assert bocha_hits[0].snippet == "社区讨论摘要"

    # 3. Tavily
    tavily_client = WebSearchClient(
        WebSearchConfig(enabled=True, provider="tavily", api_key="tvly-key")
    )
    tavily_hits = await tavily_client.search("genshin meme")
    assert len(tavily_hits) == 1
    assert tavily_hits[0].title == "Tavily Hit"

    # 4. Plugin graceful degradation on timeout
    timeout_client = WebSearchClient(
        WebSearchConfig(
            enabled=True,
            provider="minimax",
            api_key="k",
            base_url="https://timeout.invalid/search",
        )
    )
    registry = PluginRegistry()
    registry.register(WebSearchPlugin(registry=registry, client=timeout_client))
    ctx = ToolContext(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
    )
    res = await registry.execute_tool("web_search", {"query": "test"}, ctx)
    assert res["count"] == 0
    assert "error" in res
    assert "hint" in res


class _RecordingLLM(BaseLLMClient):
    """Fake LLM that keeps requesting kb_search while tools are provided, then synthesizes."""

    def __init__(self, *, synthesize_when_no_tools: bool = True) -> None:
        self.synthesize_when_no_tools = synthesize_when_no_tools
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        self.calls.append((list(messages), tools))
        if tools is None:
            if self.synthesize_when_no_tools:
                return LLMResponse(content="查了一圈本地库没收录这个梗，大概率是社区外号。")
            return LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="c-extra", name="kb_search", arguments={"query": "x"})],
            )
        idx = len(self.calls)
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCallRequest(id=f"c-{idx}", name="kb_search", arguments={"query": f"q{idx}"})
            ],
        )


async def test_agent_final_step_forces_synthesis_without_tools_and_adds_kb_budget_notice(
    tmp_path: Path,
) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'agent_test.db'}")
    await db.init_db()
    store = AccountStore(db, secret_key="test-secret")
    kb = KnowledgeBase(config=RAGConfig(backend="memory", parent_child_enabled=False))
    registry = PluginRegistry()
    registry.register(WikiRAGPlugin(registry=registry, kb=kb))
    memory = MemoryManager(
        short_term=ShortTermMemory(),
        long_term=LongTermMemory(db=db, account_store=store),
    )

    llm = _RecordingLLM(synthesize_when_no_tools=True)
    agent = AutonomousAgent(llm=llm, registry=registry, memory=memory, max_steps=2)
    event = MessageEvent(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
        raw_text="神秘怕黑男是谁",
        clean_text="神秘怕黑男是谁",
    )
    ctx = ToolContext(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="u1",
        user_id="u1",
    )
    out = await agent.handle(event, ctx)
    assert out is not None
    assert out.text == "查了一圈本地库没收录这个梗，大概率是社区外号。"

    # Final LLM call must omit tools and append synthesis prompt
    final_messages, final_tools = llm.calls[-1]
    assert final_tools is None
    assert final_messages[-1]["role"] == "system"
    assert final_messages[-1]["content"] == FINAL_STEP_SYNTHESIS_PROMPT

    # Second kb_search tool output should include budget_notice
    tool_msgs = [m for m in final_messages if m.get("role") == "tool" and m.get("name") == "kb_search"]
    assert len(tool_msgs) == 2
    second_payload = json.loads(tool_msgs[1]["content"])
    assert "budget_notice" in second_payload

    # If a misbehaving model still emits tool_calls with empty content on final step, fallback cleanly
    llm_bad = _RecordingLLM(synthesize_when_no_tools=False)
    agent_bad = AutonomousAgent(
        llm=llm_bad,
        registry=registry,
        memory=MemoryManager(
            short_term=ShortTermMemory(),
            long_term=LongTermMemory(db=db, account_store=store),
        ),
        max_steps=1,
    )
    out_bad = await agent_bad.handle(event, ctx)
    assert out_bad is not None
    assert out_bad.text == MAX_STEPS_FALLBACK_REPLY
    await db.close()
