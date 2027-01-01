"""Part 5 tests: Game Wiki RAG & Multimodal (Vision Screenshot / Voice ASR & TTS)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import BaseLLMClient, LLMResponse, ToolCallRequest
from ggmate.agent.memory import MemoryManager
from ggmate.agent.multimodal import MultimodalPipeline
from ggmate.agent.rag import (
    HashEmbedder,
    InMemoryVectorStore,
    KnowledgeBase,
    MilvusVectorStore,
    WikiRAGPlugin,
    chunk_text,
    cosine_similarity,
    load_document,
)
from ggmate.config import GuardConfig, MemoryConfig, MultimodalConfig, RAGConfig, RouterConfig
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, Platform, ToolContext
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter
from ggmate.core.storage import Database
from ggmate.plugins.dps_calc.plugin import DPSCalcInput, DPSCalcPlugin, compute_dps


def _make_event(
    text: str = "",
    *,
    user_id: str = "user_1",
    chat_type: ChatType = ChatType.PRIVATE,
    segments: list[MediaSegment] | None = None,
) -> MessageEvent:
    return MessageEvent(
        platform=Platform.MOCK_CLI,
        chat_type=chat_type,
        channel_id="chan_1",
        user_id=user_id,
        raw_text=text,
        clean_text=text,
        segments=segments or [],
    )


def _make_ctx(*, user_id: str = "user_1", is_owner: bool = False) -> ToolContext:
    return ToolContext(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="chan_1",
        user_id=user_id,
        is_owner=is_owner,
    )


# ---------------------------------------------------------------------------
# 1. Game Wiki RAG Tests
# ---------------------------------------------------------------------------


def test_chunk_text_overlap_and_validation() -> None:
    text = " ".join(f"word{i}" for i in range(120))
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=25)
    assert len(chunks) >= 3
    assert all(len(c) <= 120 for c in chunks)
    # Overlap guarantees adjacent chunks share boundary content
    assert chunks[0][-15:].split()[-1] in chunks[1]

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=50, chunk_overlap=50)


@pytest.mark.asyncio
async def test_rag_ingest_md_list_search_and_delete(tmp_path: Path) -> None:
    guide_path = tmp_path / "furina_hu_tao_guide.md"
    guide_path.write_text(
        "# Furina & Hu Tao Vaporize Guide\n\n"
        "## Furina Build\n"
        "Furina's best-in-slot artifact set is Golden Troupe (4pc), which grants up to 70% "
        "Elemental Skill DMG when off-field. Aim for 40,000 HP and 160%-180% Energy Recharge "
        "in double Hydro teams.\n\n"
        "## Hu Tao + Furina Synergy\n"
        "When paired with Furina, Hu Tao switches from Crimson Witch of Flames to Marechaussee "
        "Hunter (4pc) for +36% Crit Rate, paired with Staff of Homa or Dragon's Bane and Yelan "
        "plus Xianyun or Jean as teamwide healer.\n\n"
        "## Honkai: Star Rail — Acheron Quick Notes\n"
        "Acheron uses Pioneer Diver of Dead Waters (4pc) and Izumo Gensei (2pc), needing two "
        "Nihility teammates at E0 to unlock her full Abyss trace multiplier.\n",
        encoding="utf-8",
    )

    title, loaded_text = load_document(guide_path)
    assert title == "Furina & Hu Tao Vaporize Guide"
    assert "Golden Troupe" in loaded_text

    kb = KnowledgeBase(
        store=InMemoryVectorStore(),
        embedder=HashEmbedder(dimension=256),
        config=RAGConfig(chunk_size=260, chunk_overlap=30, top_k=3),
    )
    doc_info = await kb.add_file(guide_path)
    assert doc_info.title == "Furina & Hu Tao Vaporize Guide"
    assert doc_info.chunk_count >= 2

    docs = await kb.list_documents()
    assert len(docs) == 1
    assert docs[0].doc_id == doc_info.doc_id
    assert docs[0].title == "Furina & Hu Tao Vaporize Guide"

    # Execute kb_search via PluginRegistry
    registry = PluginRegistry()
    registry.register(WikiRAGPlugin(kb=kb))
    result = await registry.execute_tool(
        "kb_search",
        {"query": "What artifact set does Furina use for off-field skill DMG?", "top_k": 2},
        _make_ctx(),
    )

    assert result["count"] >= 1
    top_hit = result["results"][0]
    assert top_hit["doc_id"] == doc_info.doc_id
    assert top_hit["title"] == "Furina & Hu Tao Vaporize Guide"
    assert "Golden Troupe" in top_hit["snippet"]
    assert doc_info.doc_id in result["context"]
    assert "Furina & Hu Tao Vaporize Guide" in result["context"]

    # Delete and confirm removal
    deleted = await kb.delete_document(doc_info.doc_id)
    assert deleted is True
    assert await kb.list_documents() == []
    empty_res = await registry.execute_tool(
        "kb_search",
        {"query": "Golden Troupe Furina", "top_k": 2},
        _make_ctx(),
    )
    assert empty_res["count"] == 0


@pytest.mark.asyncio
async def test_kb_command_owner_only_enforcement() -> None:
    kb = KnowledgeBase(store=InMemoryVectorStore(), embedder=HashEmbedder())
    registry = PluginRegistry()
    registry.register(WikiRAGPlugin(kb=kb))
    guard = Guard(GuardConfig(owner_ids=["owner_42"]))
    router = HybridRouter(RouterConfig(), registry, guard)

    # Non-owner must be rejected
    denied = await router.route(
        _make_event("/kb add Secret Guide | Hidden content", user_id="regular_user")
    )
    assert denied is not None
    assert "Permission denied" in denied.text
    assert await kb.list_documents() == []

    # Owner can add, list, search, and delete
    added = await router.route(
        _make_event(
            "/kb add Firefly HSR Guide | Firefly scales with Break Effect and uses Iron Cavalry (4pc).",
            user_id="owner_42",
        )
    )
    assert added is not None
    assert "Added document 'Firefly HSR Guide'" in added.text

    listed = await router.route(_make_event("/kb list", user_id="owner_42"))
    assert listed is not None
    assert "Firefly HSR Guide" in listed.text

    docs = await kb.list_documents()
    assert len(docs) == 1
    doc_id = docs[0].doc_id

    searched = await router.route(_make_event("/kb search Iron Cavalry Break Effect", user_id="owner_42"))
    assert searched is not None
    assert doc_id in searched.text
    assert "Iron Cavalry" in searched.text

    deleted = await router.route(_make_event(f"/kb delete {doc_id}", user_id="owner_42"))
    assert deleted is not None
    assert f"Deleted document '{doc_id}'" in deleted.text
    assert await kb.list_documents() == []


# ---------------------------------------------------------------------------
# 2. Vision Preprocessing & End-to-End AutonomousAgent + calculate_dps
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vision_preprocessing_url_and_base64() -> None:
    pipeline = MultimodalPipeline(MultimodalConfig(vision_enabled=True))
    fake_png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nfakedata").decode("ascii")
    event = _make_event(
        "Check my character panel",
        segments=[
            MediaSegment.from_text("Check my character panel"),
            MediaSegment.from_image(url="https://cdn.example/panel.png"),
            MediaSegment.from_image(base64_data=fake_png_b64, mime_type="image/png"),
        ],
    )

    blocks = await pipeline.preprocess_event(event)
    assert isinstance(blocks, list)
    assert blocks[0] == {"type": "text", "text": "Check my character panel"}
    assert blocks[1] == {
        "type": "image_url",
        "image_url": {"url": "https://cdn.example/panel.png"},
    }
    assert blocks[2] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{fake_png_b64}"},
    }

    # When vision is disabled, image blocks are omitted and plain text is returned
    disabled_pipeline = MultimodalPipeline(MultimodalConfig(vision_enabled=False))
    plain = await disabled_pipeline.preprocess_event(event)
    assert plain == "Check my character panel"


class _VisionDPSMockLLM(BaseLLMClient):
    """Offline mock LLM that verifies multimodal screenshot blocks and calls `calculate_dps`."""

    def __init__(self) -> None:
        self.calls: int = 0
        self.seen_messages: list[list[dict[str, Any]]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        del tools, temperature, max_tokens
        self.calls += 1
        self.seen_messages.append(messages)

        if self.calls == 1:
            # Verify the user message contains the vision image block from MultimodalPipeline
            user_msgs = [m for m in messages if m.get("role") == "user"]
            assert user_msgs
            content = user_msgs[-1]["content"]
            assert isinstance(content, list)
            image_parts = [b for b in content if b.get("type") == "image_url"]
            assert len(image_parts) == 1
            assert image_parts[0]["image_url"]["url"].startswith("data:image/png;base64,")

            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="call_dps_1",
                        name="calculate_dps",
                        arguments={
                            "game": "genshin",
                            "base_stat": 3200,
                            "skill_multiplier": 2.426,
                            "dmg_bonus": 0.946,
                            "crit_rate": 0.78,
                            "crit_dmg": 2.2,
                            "reaction": "vaporize_pyro",
                            "em": 200,
                            "rotation_seconds": 1.0,
                        },
                    )
                ],
            )

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert tool_msgs
        tool_payload = json.loads(tool_msgs[-1]["content"])
        return LLMResponse(
            content=(
                f"From your screenshot, Hu Tao Vaporize expected damage is "
                f"{tool_payload['expected_damage']} (DPS: {tool_payload['dps']})."
            )
        )


@pytest.mark.asyncio
async def test_e2e_agent_vision_screenshot_invokes_calculate_dps() -> None:
    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init_db()
    try:
        memory = MemoryManager.from_config(MemoryConfig(), db=db)
        registry = PluginRegistry()
        registry.register(DPSCalcPlugin())

        pipeline = MultimodalPipeline(MultimodalConfig(vision_enabled=True))
        mock_llm = _VisionDPSMockLLM()
        agent = AutonomousAgent(
            llm=mock_llm,
            registry=registry,
            memory=memory,
            multimodal_preprocessor=pipeline.preprocess_event,
        )

        screenshot_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\npanel_screenshot").decode("ascii")
        event = _make_event(
            "Calculate my Hu Tao vaporize DPS from this panel screenshot",
            segments=[
                MediaSegment.from_text(
                    "Calculate my Hu Tao vaporize DPS from this panel screenshot"
                ),
                MediaSegment.from_image(base64_data=screenshot_b64, mime_type="image/png"),
            ],
        )

        reply = await agent.handle(event, _make_ctx())
        assert reply is not None
        assert mock_llm.calls == 2

        expected = compute_dps(
            DPSCalcInput(
                game="genshin",
                base_stat=3200,
                skill_multiplier=2.426,
                dmg_bonus=0.946,
                crit_rate=0.78,
                crit_dmg=2.2,
                reaction="vaporize_pyro",
                em=200,
                rotation_seconds=1.0,
            )
        )
        assert str(expected["dps"]) in reply.text
        assert str(expected["expected_damage"]) in reply.text
    finally:
        await db.close()


# ---------------------------------------------------------------------------
# 3. Mocked ASR Transcription & TTS Synthesis (httpx.MockTransport)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_asr_transcription_and_tts_synthesis_with_mock_transport() -> None:
    fake_input_audio = b"ID3-fake-inbound-voice-bytes"
    fake_tts_audio = b"ID3-fake-synthesized-mp3-output"
    recorded_requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        recorded_requests.append((request.method, str(request.url)))

        if request.method == "GET" and str(request.url) == "https://cdn.example/voice.mp3":
            return httpx.Response(
                200,
                content=fake_input_audio,
                headers={"content-type": "audio/mpeg"},
            )

        if request.method == "POST" and str(request.url) == "https://mock.asr/v1/audio/transcriptions":
            assert request.headers.get("authorization") == "Bearer test-secret"
            body = request.read()
            assert b"whisper-1" in body
            assert fake_input_audio in body
            return httpx.Response(
                200,
                json={"text": "帮我查一下芙宁娜配队"},
                headers={"content-type": "application/json"},
            )

        if request.method == "POST" and str(request.url) == "https://mock.tts/v1/audio/speech":
            assert request.headers.get("authorization") == "Bearer test-secret"
            payload = json.loads(request.read().decode("utf-8"))
            assert payload["model"] == "tts-1"
            assert payload["voice"] == "nova"
            assert payload["input"] == "芙宁娜推荐搭配那维莱特或胡桃。"
            return httpx.Response(
                200,
                content=fake_tts_audio,
                headers={"content-type": "audio/mpeg"},
            )

        return httpx.Response(404, json={"error": "unexpected route"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        pipeline = MultimodalPipeline(
            MultimodalConfig(
                vision_enabled=True,
                asr_base_url="https://mock.asr/v1",
                asr_model="whisper-1",
                tts_base_url="https://mock.tts/v1",
                tts_model="tts-1",
                tts_voice="nova",
            ),
            api_key="test-secret",
            client=client,
        )

        # 1. ASR from base64 audio via preprocess_event
        b64_audio = base64.b64encode(fake_input_audio).decode("ascii")
        voice_event = _make_event(
            "",
            segments=[MediaSegment.from_audio(base64_data=b64_audio, mime_type="audio/mpeg")],
        )
        processed_text = await pipeline.preprocess_event(voice_event)
        assert processed_text == "帮我查一下芙宁娜配队"

        # 2. ASR from remote URL directly
        url_segment = MediaSegment.from_audio(url="https://cdn.example/voice.mp3")
        url_transcript = await pipeline.transcribe_audio(url_segment)
        assert url_transcript == "帮我查一下芙宁娜配队"

        # 3. TTS synthesis returns audio MediaSegment with base64 payload
        tts_segment = await pipeline.synthesize_speech("芙宁娜推荐搭配那维莱特或胡桃。")
        assert tts_segment.type == "audio"
        assert tts_segment.mime_type == "audio/mpeg"
        assert tts_segment.base64_data is not None
        assert base64.b64decode(tts_segment.base64_data) == fake_tts_audio

    assert ("POST", "https://mock.asr/v1/audio/transcriptions") in recorded_requests
    assert ("GET", "https://cdn.example/voice.mp3") in recorded_requests
    assert ("POST", "https://mock.tts/v1/audio/speech") in recorded_requests


# ---------------------------------------------------------------------------
# 4. MilvusVectorStore Unit Tests (Mocked MilvusClient)
# ---------------------------------------------------------------------------


class _FakeMilvusClient:
    """In-memory mock of pymilvus.MilvusClient for offline unit tests."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, dict[str, Any]]] = {}

    def has_collection(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, *, collection_name: str, **kwargs: Any) -> None:
        self.collections.setdefault(collection_name, {})

    def upsert(self, *, collection_name: str, data: list[dict[str, Any]]) -> None:
        col = self.collections.setdefault(collection_name, {})
        for row in data:
            col[row["chunk_id"]] = dict(row)

    def search(
        self,
        *,
        collection_name: str,
        data: list[list[float]],
        limit: int = 4,
        output_fields: list[str] | None = None,
        **kwargs: Any,
    ) -> list[list[dict[str, Any]]]:
        col = self.collections.get(collection_name, {})
        query_vec = data[0]
        scored: list[dict[str, Any]] = []
        for cid, row in col.items():
            sim = cosine_similarity(query_vec, row["vector"])
            entity = {k: row[k] for k in (output_fields or []) if k in row}
            scored.append({"id": cid, "distance": sim, "entity": entity})
        scored.sort(key=lambda item: item["distance"], reverse=True)
        return [scored[:limit]]

    def query(
        self,
        *,
        collection_name: str,
        filter: str,
        output_fields: list[str] | None = None,
        limit: int = 100,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        col = self.collections.get(collection_name, {})
        rows = list(col.values())
        if filter.startswith("doc_id == "):
            target = json.loads(filter.removeprefix("doc_id == "))
            rows = [r for r in rows if r.get("doc_id") == target]
        result: list[dict[str, Any]] = []
        for r in rows[:limit]:
            result.append({k: r[k] for k in (output_fields or []) if k in r})
        return result

    def delete(self, *, collection_name: str, filter: str) -> None:
        col = self.collections.get(collection_name, {})
        if filter.startswith("doc_id == "):
            target = json.loads(filter.removeprefix("doc_id == "))
            for cid in [k for k, v in col.items() if v.get("doc_id") == target]:
                col.pop(cid, None)


@pytest.mark.asyncio
async def test_milvus_vector_store_crud_and_search() -> None:
    fake_client = _FakeMilvusClient()
    store = MilvusVectorStore(collection_name="test_wiki", client=fake_client)
    kb = KnowledgeBase(
        store=store,
        embedder=HashEmbedder(),
        config=RAGConfig(backend="milvus", chunk_size=200, chunk_overlap=20, top_k=2),
    )

    # Empty collection behaves cleanly before any upsert
    assert await kb.list_documents() == []
    assert await kb.search("芙宁娜") == []
    assert await kb.delete_document("missing_doc") is False

    info = await kb.add_text(
        "Furina Build Guide",
        "Furina uses Golden Troupe artifacts and boosts team damage with Fanfare stacks.",
        source="furina.md",
        doc_id="doc_furina",
        metadata={"game": "genshin"},
    )
    assert info.doc_id == "doc_furina"
    assert fake_client.has_collection("test_wiki")
    stored_row = next(iter(fake_client.collections["test_wiki"].values()))
    assert "Furina Build Guide" in stored_row["search_text"]
    assert "Golden Troupe" in stored_row["search_text"]

    docs = await kb.list_documents()
    assert len(docs) == 1
    assert docs[0].doc_id == "doc_furina"
    assert docs[0].title == "Furina Build Guide"

    hits = await kb.search("Furina Golden Troupe Fanfare", top_k=2)
    assert len(hits) == 1
    assert hits[0].chunk.doc_id == "doc_furina"
    assert hits[0].chunk.metadata == {"game": "genshin"}

    assert await kb.delete_document("doc_furina") is True
    assert await kb.list_documents() == []


def test_knowledge_base_from_config_independent_embedding_endpoint() -> None:
    from ggmate.agent.rag import OpenAICompatibleEmbedder

    kb = KnowledgeBase.from_config(
        RAGConfig(
            backend="memory",
            embedding_base_url="http://127.0.0.1:8083/v1",
            embedding_model="bge-m3",
            embedding_dimension=1024,
        ),
        api_key="llm-secret-should-not-leak",
        base_url="https://api.minimaxi.com/v1",
    )
    assert isinstance(kb.embedder, OpenAICompatibleEmbedder)
    assert kb.embedder.model == "bge-m3"
    assert kb.embedder.dimension == 1024
    assert str(kb.embedder._client.base_url).rstrip("/") == "http://127.0.0.1:8083/v1"
    assert kb.embedder._client.api_key == "not-set"
