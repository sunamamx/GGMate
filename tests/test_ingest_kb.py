"""Tests for heading-aware Markdown chunking, PG KBDocumentStore, and incremental ingestion."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from ggmate.agent.rag import (
    HashEmbedder,
    InMemoryVectorStore,
    KnowledgeBase,
    chunk_markdown,
    parse_markdown_frontmatter,
)
from ggmate.config import RAGConfig
from ggmate.core.storage import Database, KBDocumentStore


def _load_ingest_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "ingest_kb.py"
    spec = importlib.util.spec_from_file_location("ingest_kb", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ingest_kb"] = module
    spec.loader.exec_module(module)
    return module


def test_parse_markdown_frontmatter() -> None:
    raw = (
        "---\n"
        "game: genshin\n"
        "category: weapon\n"
        "name: 银昼\n"
        "source: https://wiki.biligame.com/ys/银昼\n"
        "---\n\n"
        "# 原神武器图鉴：银昼\n\n正文内容"
    )
    meta, body = parse_markdown_frontmatter(raw)
    assert meta["game"] == "genshin"
    assert meta["category"] == "weapon"
    assert meta["name"] == "银昼"
    assert body.startswith("# 原神武器图鉴：银昼")
    assert "---" not in body


def test_chunk_markdown_short_card_stays_single_chunk() -> None:
    card = "# 原神武器图鉴：银昼\n\n## 基础信息\n- 稀有度：5星\n\n## 武器特效\n攻击力提升40%。"
    chunks = chunk_markdown(card, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert chunks[0][0] == ""
    assert "攻击力提升40%" in chunks[0][1]


def test_chunk_markdown_splits_long_guide_by_headings() -> None:
    guide = (
        "# 角色攻略：飞霄\n\n"
        "## 角色行迹\n\n"
        "### 普攻：闪裂\n" + ("普攻说明内容。" * 40) + "\n\n"
        "### 终结技：凿破大荒\n" + ("终结技说明内容。" * 40) + "\n\n"
        "## 配队推荐\n" + ("飞霄托帕知更鸟砂金。" * 40)
    )
    chunks = chunk_markdown(guide, chunk_size=300, chunk_overlap=30)
    assert len(chunks) >= 3
    sections = [sec for sec, _ in chunks]
    assert "角色行迹 > 普攻：闪裂" in sections
    assert "角色行迹 > 终结技：凿破大荒" in sections
    assert "配队推荐" in sections
    assert all(content.startswith(f"【{sec}】\n") for sec, content in chunks if sec)


@pytest.mark.asyncio
async def test_incremental_sync_and_reindex_pg_plus_vector(tmp_path: Path) -> None:
    ingest = _load_ingest_module()
    kb_dir = tmp_path / "kb"
    (kb_dir / "genshin_weapons").mkdir(parents=True)
    (kb_dir / "hsr_miyoushe").mkdir(parents=True)

    weapon_file = kb_dir / "genshin_weapons" / "银昼.md"
    weapon_file.write_text(
        "---\ngame: genshin\ncategory: weapon\nname: 银昼\n---\n\n"
        "# 原神武器图鉴：银昼\n\n## 武器特效\n施放元素战技提升攻击力40%。\n",
        encoding="utf-8",
    )
    hsr_file = kb_dir / "hsr_miyoushe" / "飞霄.md"
    hsr_file.write_text(
        "---\ngame: hsr\ncharacter: 飞霄\n---\n\n"
        "# 崩坏：星穹铁道角色攻略：飞霄\n\n## 光锥推荐\n" + ("我将巡征追猎非常适合飞霄。" * 45) + "\n",
        encoding="utf-8",
    )

    db = Database("sqlite+aiosqlite:///:memory:")
    await db.init_db()
    doc_store = KBDocumentStore(db)
    store = InMemoryVectorStore()
    kb = KnowledgeBase(
        store=store,
        embedder=HashEmbedder(dimension=128),
        config=RAGConfig(chunk_size=300, chunk_overlap=30),
        doc_store=doc_store,
    )

    try:
        # 1. Initial sync
        s1 = await ingest.sync_directory(kb, doc_store, kb_dir)
        assert s1.scanned == 2
        assert s1.added == 2
        assert s1.updated == 0
        assert s1.skipped == 0
        assert s1.failed == 0

        docs = await kb.list_documents()
        assert len(docs) == 2
        rec = await doc_store.get_document("genshin_weapons/银昼")
        assert rec is not None
        assert rec.game == "genshin"
        assert rec.category == "weapon"
        assert rec.entity_name == "银昼"
        assert "武器特效" in rec.raw_content

        # 2. Second sync with no changes -> 100% skipped
        s2 = await ingest.sync_directory(kb, doc_store, kb_dir)
        assert s2.added == 0
        assert s2.updated == 0
        assert s2.skipped == 2

        # 3. Modify hsr_file to be shorter -> old extra chunks must be replaced cleanly
        hsr_file.write_text(
            "---\ngame: hsr\ncharacter: 飞霄\n---\n\n"
            "# 崩坏：星穹铁道角色攻略：飞霄\n\n## 光锥推荐\n我将巡征追猎为专武。\n",
            encoding="utf-8",
        )
        s3 = await ingest.sync_directory(kb, doc_store, kb_dir)
        assert s3.updated == 1
        assert s3.skipped == 1
        updated_rec = await doc_store.get_document("hsr_miyoushe/飞霄")
        assert updated_rec is not None
        assert updated_rec.chunk_count == 1
        assert sum(1 for c in store._chunks.values() if c.doc_id == "hsr_miyoushe/飞霄") == 1

        # 4. Reindex from PG after clearing vector store
        store._chunks.clear()
        store._vectors.clear()
        s4 = await ingest.reindex_from_pg(kb, doc_store)
        assert s4.updated == 2
        assert s4.failed == 0
        hits = await kb.search("银昼 元素战技 攻击力", top_k=2)
        assert hits and hits[0].chunk.doc_id == "genshin_weapons/银昼"

        # 5. Prune deleted file
        weapon_file.unlink()
        s5 = await ingest.sync_directory(kb, doc_store, kb_dir, prune=True)
        assert s5.pruned == 1
        assert await doc_store.get_document("genshin_weapons/银昼") is None
        assert len(await kb.list_documents()) == 1
    finally:
        await db.close()
