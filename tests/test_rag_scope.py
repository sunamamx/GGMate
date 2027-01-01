"""Tests for RAG domain/scope filtering, narrative chunking, and Genshin lore fetcher helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from ggmate.agent.rag import (
    HashEmbedder,
    InMemoryVectorStore,
    KBSearchInput,
    KnowledgeBase,
    MilvusVectorStore,
    WikiRAGPlugin,
    _build_milvus_filter,
)
from ggmate.config import RAGConfig
from ggmate.core.events import ToolContext


def _load_script_module(filename: str):
    import sys

    script_path = Path(__file__).resolve().parents[1] / "scripts" / filename
    mod_name = filename.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.asyncio
async def test_kb_scope_and_game_filtering_isolates_gameplay_and_lore() -> None:
    kb = KnowledgeBase(
        store=InMemoryVectorStore(),
        embedder=HashEmbedder(dimension=128),
        config=RAGConfig(
            chunk_size=300,
            chunk_overlap=30,
            parent_child_enabled=False,
            top_k=5,
        ),
    )

    await kb.add_text(
        "钟离配队攻略",
        "钟离推荐圣遗物千岩牢固四件套，堆生命值开护盾，常见配队胡行钟夜。",
        doc_id="genshin/zhongli_guide",
        metadata={"game": "genshin", "category": "guide"},
    )
    await kb.add_text(
        "日月前事",
        "白夜国馆藏之二，记载法涅斯降临提瓦特、创造四执政与人类以及原初之战。",
        doc_id="genshin_books/before_sun_and_moon",
        metadata={"game": "genshin", "category": "book"},
    )
    await kb.add_text(
        "钟离角色故事",
        "钟离是往生堂客卿，也是岩王帝君摩拉克斯，在璃月港经历三千七百年岁月。",
        doc_id="genshin_stories/zhongli_story",
        metadata={"game": "genshin", "category": "story"},
    )
    await kb.add_text(
        "飞霄配队攻略",
        "飞霄追击队搭配知更鸟与砂金，光锥推荐我将巡征追猎。",
        doc_id="hsr/feixiao_guide",
        metadata={"game": "hsr", "category": "guide"},
    )

    gameplay_hits = await kb.search("钟离", top_k=5, scope="gameplay", game="genshin")
    assert len(gameplay_hits) == 1
    assert gameplay_hits[0].chunk.doc_id == "genshin/zhongli_guide"

    lore_hits = await kb.search("钟离 法涅斯", top_k=5, scope="lore", game="genshin")
    lore_ids = {h.chunk.doc_id for h in lore_hits}
    assert lore_ids == {"genshin_books/before_sun_and_moon", "genshin_stories/zhongli_story"}

    hsr_hits = await kb.search("飞霄", top_k=5, scope="gameplay", game="星铁")
    assert len(hsr_hits) == 1
    assert hsr_hits[0].chunk.doc_id == "hsr/feixiao_guide"


@pytest.mark.asyncio
async def test_narrative_categories_use_larger_chunk_size_and_plugin_tags_analysis() -> None:
    kb = KnowledgeBase(
        store=InMemoryVectorStore(),
        embedder=HashEmbedder(dimension=128),
        config=RAGConfig(
            chunk_size=300,
            chunk_overlap=30,
            parent_child_enabled=False,
            top_k=5,
        ),
    )

    # 700-char narrative text fits in a single chunk (>= 850) for 'book',
    # while a 700-char 'guide' splits into multiple chunks (chunk_size=300).
    long_text = "提瓦特大陆的古老史诗记载着原初之神与七龙王的战争。" * 30  # ~720 chars
    book_info = await kb.add_text(
        "长篇古籍",
        long_text,
        doc_id="genshin_books/long_book",
        metadata={"game": "genshin", "category": "book"},
    )
    guide_info = await kb.add_text(
        "长篇攻略",
        long_text,
        doc_id="genshin/long_guide",
        metadata={"game": "genshin", "category": "guide"},
    )
    assert book_info.chunk_count == 1
    assert guide_info.chunk_count >= 2

    await kb.add_text(
        "天理与法涅斯玩家考据",
        "根据社区考据推测，天理维系者可能是空之执政阿斯莫代。",
        doc_id="genshin_analysis/celestia_theory",
        metadata={"game": "genshin", "category": "lore_analysis"},
    )
    plugin = WikiRAGPlugin(kb=kb)
    ctx = ToolContext(
        platform="mock_cli",
        bot_id="b1",
        chat_type="group",
        channel_id="c1",
        user_id="u1",
    )
    res = await plugin.kb_search(
        KBSearchInput(query="天理维系者", scope="lore", game="genshin", top_k=3),
        ctx,
    )
    assert res["scope"] == "lore"
    assert res["count"] >= 1
    assert "[社区考据/非官方实锤]" in res["context"]


def test_milvus_filter_expression_and_client_forwarding() -> None:
    expr = _build_milvus_filter({"game": "genshin", "categories": ["book", "story", "lore"]})
    assert expr == 'game == "genshin" and category in ["book", "story", "lore"]'
    assert _build_milvus_filter(None) == ""
    assert _build_milvus_filter({"game": "bad; drop"}) == ""

    captured: dict[str, Any] = {}

    class _FakeMilvusClient:
        def has_collection(self, name: str) -> bool:
            return True

        def search(self, **kwargs: Any) -> list[list[dict[str, Any]]]:
            captured.update(kwargs)
            return [[]]

    store = MilvusVectorStore(client=_FakeMilvusClient(), hybrid_bm25=False)
    import asyncio

    asyncio.run(
        store.search(
            [0.1, 0.2],
            top_k=3,
            query_text="坎瑞亚",
            filters={"game": "genshin", "categories": ["lore", "book"]},
        )
    )
    assert captured.get("filter") == 'game == "genshin" and category in ["lore", "book"]'


def test_fetch_genshin_lore_text_and_bwiki_cleaning() -> None:
    mod = _load_script_module("fetch_genshin_lore.py")

    raw = (
        "第一行\\n<color=#FFE14BFF>重点</color><i>斜体</i><br/>"
        "{NICKNAME}与{M#他}{F#她}同行{LAYOUT_MOBILE#点击}{LAYOUT_PC#按下}"
    )
    cleaned = mod.clean_game_text(raw)
    assert cleaned == "第一行\n重点斜体\n旅行者与他/她同行按下"

    html = (
        '<div class="toc">目录</div>'
        "<p>首页 > 北陆图书馆 > 坎瑞亚</p>"
        "<p>北陆图书馆</p><p>蒙德</p><p>璃月</p><p>稻妻</p><p>须弥</p><p>枫丹</p>"
        "<p>这是一段关于坎瑞亚历史与覆灭经过的完整导语介绍，超过二十个字。</p>"
        '<h2>历史<span class="mw-editsection">[编辑]</span></h2>'
        "<p>五百年前发生了灾变。</p>"
    )
    md = mod.bwiki_html_to_markdown(html)
    assert "首页 >" not in md
    assert "目录" not in md
    assert "蒙德" not in md
    assert "完整导语介绍" in md
    assert "## 历史" in md
    assert "[编辑]" not in md
    assert "五百年前发生了灾变。" in md


def test_fetch_miyoushe_lore_delta_and_filtering() -> None:
    import json
    from datetime import UTC, datetime

    mod = _load_script_module("fetch_miyoushe_lore.py")

    ops = [
        {"insert": "第一部分：赤月与黑日"},
        {"insert": "\n", "attributes": {"header": 2}},
        {"insert": "坎瑞亚曾经历赤月王朝与黑日王朝。\n"},
        {"insert": {"image": "https://example.com/a.png"}},
        {"insert": {"divider": "line_1"}},
        {"insert": "要点一"},
        {"insert": "\n", "attributes": {"list": "bullet"}},
    ]
    md = mod.quill_delta_to_markdown(json.dumps(ops, ensure_ascii=False))
    assert "## 第一部分：赤月与黑日" in md
    assert "坎瑞亚曾经历赤月王朝与黑日王朝。" in md
    assert "---" in md
    assert "- 要点一" in md
    assert "example.com" not in md

    ts_2025 = int(datetime(2025, 6, 1, tzinfo=UTC).timestamp())
    ts_2022 = int(datetime(2022, 6, 1, tzinfo=UTC).timestamp())
    cands = [
        mod.CandidatePost("1", "【原学考据】法涅斯与四执政", "作者A", ts_2025, 300, 120, 5000),
        mod.CandidatePost("1", "【原学考据】法涅斯与四执政", "作者A", ts_2025, 250, 100, 4000),
        mod.CandidatePost("2", "4.0晒卡抽奖互关", "作者B", ts_2025, 999, 500, 9999),
        mod.CandidatePost("3", "旧版本早期考据", "作者C", ts_2022, 500, 200, 8000),
        mod.CandidatePost("4", "低赞水帖", "作者D", ts_2025, 10, 2, 100),
        mod.CandidatePost("5", "深度原学收藏帖", "作者E", ts_2025, 60, 80, 3000),
    ]
    kept = mod.filter_candidates(cands, min_likes=100, min_bookmarks=30, since_year=2024)
    assert [c.post_id for c in kept] == ["1", "5"]
    assert kept[0].likes == 300


def test_fetch_genshin_mechanics_cleaning_and_filtering() -> None:
    from ggmate.agent.rag import GAMEPLAY_CATEGORIES, LORE_CATEGORIES

    assert "mechanics" in GAMEPLAY_CATEGORIES
    assert "mechanics" not in LORE_CATEGORIES

    mod = _load_script_module("fetch_genshin_mechanics.py")

    raw_mdx = (
        "---\n"
        'title: "Internal Cooldown"\n'
        "---\n"
        "import Tabs from '@theme/Tabs';\n"
        "<!-- comment -->\n"
        "<Tabs>\n"
        '<TabItem value="std" label="Standard ICD">\n'
        "Standard ICD is 2.5s or 3 hits.<br/>\n"
        ":::note Important\n"
        "Applies per target.\n"
        ":::\n"
        "![diagram](./icd.png)\n"
        "</TabItem>\n"
        "</Tabs>\n"
    )
    title, body = mod.clean_docusaurus_markdown(raw_mdx)
    assert title == "Internal Cooldown"
    assert "import Tabs" not in body
    assert "<!-- comment -->" not in body
    assert "### Standard ICD" in body
    assert "**[NOTE] Important**" in body
    assert "Standard ICD is 2.5s or 3 hits." in body
    assert "icd.png" not in body

    paths = [
        "docs/README.md",
        "docs/theorycrafting.md",
        "docs/combat-mechanics/icd.md",
        "docs/characters/pyro/hu-tao.md",
        "docs/evidence/characters/pyro/hu-tao.md",
        "static/img/logo.png",
    ]
    default_sel = mod.filter_kqm_tree_paths(paths, include_evidence=False)
    assert default_sel == [
        ("characters", "characters/pyro/hu-tao.md"),
        ("combat-mechanics", "combat-mechanics/icd.md"),
        ("general", "theorycrafting.md"),
    ]
    with_ev = mod.filter_kqm_tree_paths(paths, include_evidence=True)
    assert any(sec == "evidence" for sec, _ in with_ev)

    guide_html = (
        '<html><body><nav>Site Menu</nav>'
        '<article><h1 class="entry-title">Furina Quick Guide</h1>'
        '<div class="entry-content">'
        '<div class="ez-toc-container">Table of Contents</div>'
        '<h2>Artifacts</h2><p>4pc Golden Troupe is her best set.</p>'
        '<table><tr><th>Stat</th><th>Value</th></tr>'
        '<tr><td>ER</td><td>160-200%</td></tr></table>'
        '</div><footer>Footer noise</footer></article></body></html>'
    )
    g_title, g_body = mod.kqm_guide_html_to_markdown(guide_html)
    assert g_title == "Furina Quick Guide"
    assert "Site Menu" not in g_body
    assert "Table of Contents" not in g_body
    assert "Footer noise" not in g_body
    assert "## Artifacts" in g_body
    assert "4pc Golden Troupe is her best set." in g_body
    assert "| ER | 160-200% |" in g_body


@pytest.mark.asyncio
async def test_parent_child_chunking_promotion_and_dedup() -> None:
    cfg = RAGConfig(
        backend="memory",
        parent_child_enabled=True,
        parent_chunk_size=1000,
        parent_chunk_overlap=100,
        child_chunk_size=220,
        child_chunk_overlap=40,
        top_k=3,
    )
    kb = KnowledgeBase(store=InMemoryVectorStore(), embedder=HashEmbedder(), config=cfg)

    long_story = (
        "## 水仙十字结社起源\n"
        + ("雷内在自然哲学学院推导出世界式，预言第二次涨水期将吞没枫丹。" * 8)
        + "\n雅各布吸收了深渊与厄里那斯血肉获得了超越凡人的力量。\n"
        + ("阿兰与玛丽安走上了截然不同的道路，最终在废墟中留下了传奇。" * 8)
    )
    info = await kb.add_text(
        "水仙十字院秘史",
        long_story,
        doc_id="lore_narcissus",
        metadata={"game": "genshin", "category": "lore"},
    )
    # Single parent (~700-900 chars) split into multiple focused children
    assert info.chunk_count >= 3

    hits = await kb.search("雅各布 厄里那斯血肉", top_k=3, scope="lore", game="genshin")
    # Deduplicated to the single unique parent, promoted to full parent text
    assert len(hits) == 1
    assert "雷内在自然哲学学院推导出世界式" in hits[0].chunk.content
    assert "雅各布吸收了深渊与厄里那斯血肉" in hits[0].chunk.content
    assert "阿兰与玛丽安" in hits[0].chunk.content
    assert "matched_child" in hits[0].chunk.metadata
    assert "parent_content" not in hits[0].chunk.metadata




