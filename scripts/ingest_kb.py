"""Incremental Knowledge Base ingestion CLI: PostgreSQL (raw/metadata) + Milvus (chunks/vectors/BM25).

Usage:
    python scripts/ingest_kb.py                       # incremental sync data/kb -> PG + Milvus
    python scripts/ingest_kb.py --dry-run             # preview diff without writing
    python scripts/ingest_kb.py --limit 10            # ingest at most 10 changed docs
    python scripts/ingest_kb.py --force               # re-ingest all docs regardless of hash
    python scripts/ingest_kb.py --prune               # also remove DB/Milvus docs missing on disk
    python scripts/ingest_kb.py --reindex-from-pg     # rebuild Milvus chunks from PG raw_content
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from ggmate.agent.rag import KnowledgeBase, load_document, parse_markdown_frontmatter
from ggmate.config import load_settings
from ggmate.core.storage import Database, KBDocumentStore

logger = logging.getLogger("ingest_kb")

SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt", ".pdf"}

DIR_DEFAULTS: dict[str, tuple[str, str]] = {
    "genshin": ("genshin", "guide"),
    "genshin_mechanics": ("genshin", "mechanics"),
    "genshin_materials": ("genshin", "materials"),
    "genshin_weapons": ("genshin", "weapon"),
    "genshin_artifacts": ("genshin", "artifact"),
    "genshin_books": ("genshin", "book"),
    "genshin_stories": ("genshin", "story"),
    "genshin_lore": ("genshin", "lore"),
    "genshin_quests": ("genshin", "lore"),
    "genshin_analysis": ("genshin", "lore_analysis"),
    "hsr": ("hsr", "guide"),
    "hsr_miyoushe": ("hsr", "guide"),
    "hsr_materials": ("hsr", "materials"),
    "hsr_lightcones": ("hsr", "lightcone"),
    "hsr_relics": ("hsr", "relic"),
    "hsr_books": ("hsr", "book"),
    "hsr_stories": ("hsr", "story"),
    "hsr_lore": ("hsr", "lore"),
    "custom": ("", "custom"),
}


@dataclass(slots=True)
class SyncStats:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    skipped: int = 0
    pruned: int = 0
    failed: int = 0
    chunks: int = 0
    elapsed_seconds: float = 0.0


def build_doc_id(file_path: Path, root_dir: Path) -> str:
    """Build a deterministic, Milvus-safe doc_id from relative path without suffix."""
    rel = file_path.relative_to(root_dir).with_suffix("").as_posix()
    if len(rel.encode("utf-8")) <= 120:
        return rel
    digest = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:10]
    prefix = rel[:40]
    return f"{prefix}_{digest}"


def infer_dir_metadata(file_path: Path, root_dir: Path) -> dict[str, str]:
    """Infer default `game` and `category` from the top-level directory under `root_dir`."""
    rel_parts = file_path.relative_to(root_dir).parts
    top_dir = rel_parts[0] if len(rel_parts) > 1 else ""
    game, category = DIR_DEFAULTS.get(top_dir, ("", "general"))
    meta: dict[str, str] = {"folder": top_dir} if top_dir else {}
    if game:
        meta["game"] = game
    if category:
        meta["category"] = category
    return meta


def discover_documents(root_dir: Path) -> list[Path]:
    """Recursively find all supported KB documents under `root_dir` in sorted order."""
    if not root_dir.exists():
        return []
    files = [
        p
        for p in root_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not p.name.startswith(".")
    ]
    files.sort(key=lambda p: p.relative_to(root_dir).as_posix())
    return files


async def sync_directory(
    kb: KnowledgeBase,
    doc_store: KBDocumentStore,
    root_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    prune: bool = False,
) -> SyncStats:
    """Incrementally sync documents from `root_dir` into PG (`doc_store`) and vector store (`kb`)."""
    t0 = time.perf_counter()
    stats = SyncStats()

    files = discover_documents(root_dir)
    stats.scanned = len(files)
    existing_hashes = await doc_store.list_hashes()
    seen_doc_ids: set[str] = set()

    processed_changes = 0
    for idx, file_path in enumerate(files, start=1):
        doc_id = build_doc_id(file_path, root_dir)
        seen_doc_ids.add(doc_id)

        try:
            title, raw_text = load_document(file_path)
        except Exception as exc:
            logger.error("Failed to read %s: %s", file_path, exc)
            stats.failed += 1
            continue

        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        prev_hash = existing_hashes.get(doc_id)
        if not force and prev_hash == content_hash:
            stats.skipped += 1
            continue

        if limit is not None and processed_changes >= limit:
            continue

        is_update = prev_hash is not None
        dir_meta = infer_dir_metadata(file_path, root_dir)
        fm_meta, _ = parse_markdown_frontmatter(raw_text)
        merged_meta = {**dir_meta, **fm_meta}
        if "entity_name" not in merged_meta:
            merged_meta["entity_name"] = (
                merged_meta.get("character")
                or merged_meta.get("name")
                or file_path.stem
            )
        rel_source = file_path.relative_to(root_dir).as_posix()

        if dry_run:
            if is_update:
                stats.updated += 1
            else:
                stats.added += 1
            processed_changes += 1
            continue

        try:
            info = await kb.add_text(
                title,
                raw_text,
                source=rel_source,
                doc_id=doc_id,
                metadata=merged_meta,
                raw_content=raw_text,
                content_hash=content_hash,
                replace=True,
            )
            stats.chunks += info.chunk_count
            if is_update:
                stats.updated += 1
            else:
                stats.added += 1
            processed_changes += 1

            if processed_changes % 50 == 0:
                elapsed = time.perf_counter() - t0
                logger.info(
                    "Progress: %d/%d scanned | +%d ~%d =%d | %d chunks | %.1fs",
                    idx,
                    stats.scanned,
                    stats.added,
                    stats.updated,
                    stats.skipped,
                    stats.chunks,
                    elapsed,
                )
        except Exception as exc:
            logger.error("Failed to ingest %s (%s): %s", doc_id, file_path, exc)
            stats.failed += 1

    if prune:
        orphan_ids = sorted(set(existing_hashes) - seen_doc_ids)
        for doc_id in orphan_ids:
            if dry_run:
                stats.pruned += 1
                continue
            try:
                if await kb.delete_document(doc_id):
                    stats.pruned += 1
            except Exception as exc:
                logger.error("Failed to prune %s: %s", doc_id, exc)
                stats.failed += 1

    stats.elapsed_seconds = round(time.perf_counter() - t0, 2)
    return stats


async def reindex_from_pg(
    kb: KnowledgeBase,
    doc_store: KBDocumentStore,
    *,
    limit: int | None = None,
    recreate_milvus: bool = False,
) -> SyncStats:
    """Rebuild vector store chunks directly from canonical PG `kb_documents` rows."""
    t0 = time.perf_counter()
    stats = SyncStats()
    records = await doc_store.list_documents()
    if limit is not None:
        records = records[:limit]
    stats.scanned = len(records)

    if recreate_milvus and hasattr(kb.store, "reset_collection"):
        logger.info("Resetting Milvus collection before full reindex from PG...")
        await kb.store.reset_collection()

    for idx, rec in enumerate(records, start=1):
        try:
            info = await kb.add_text(
                rec.title,
                rec.raw_content,
                source=rec.source,
                doc_id=rec.doc_id,
                metadata=rec.metadata,
                raw_content=rec.raw_content,
                content_hash=rec.content_hash,
                replace=not recreate_milvus,
            )
            stats.updated += 1
            stats.chunks += info.chunk_count
            if idx % 50 == 0:
                logger.info(
                    "Reindex progress: %d/%d | %d chunks | %.1fs",
                    idx,
                    stats.scanned,
                    stats.chunks,
                    time.perf_counter() - t0,
                )
        except Exception as exc:
            logger.error("Failed to reindex %s: %s", rec.doc_id, exc)
            stats.failed += 1

    stats.elapsed_seconds = round(time.perf_counter() - t0, 2)
    return stats


async def _run(args: argparse.Namespace) -> int:
    cfg = load_settings(args.config) if args.config else load_settings()
    if not cfg.rag.enabled:
        logger.warning("cfg.rag.enabled is False; continuing anyway for manual ingestion.")
    if args.embedding_base_url:
        logger.info("Overriding embedding_base_url -> %s", args.embedding_base_url)
        cfg.rag.embedding_base_url = args.embedding_base_url

    db = Database(cfg.storage.database_url)
    await db.init_db()
    doc_store = KBDocumentStore(db)
    kb = KnowledgeBase.from_config(
        cfg.rag,
        api_key=cfg.llm.api_key,
        base_url=cfg.llm.base_url,
        database_url=cfg.storage.database_url,
        doc_store=doc_store,
    )

    try:
        if args.reindex_from_pg:
            stats = await reindex_from_pg(
                kb,
                doc_store,
                limit=args.limit,
                recreate_milvus=args.recreate_milvus,
            )
        else:
            root_dir = Path(args.dir).resolve()
            if not root_dir.exists():
                logger.error("KB directory not found: %s", root_dir)
                return 1
            stats = await sync_directory(
                kb,
                doc_store,
                root_dir,
                force=args.force,
                dry_run=args.dry_run,
                limit=args.limit,
                prune=args.prune,
            )
    finally:
        await db.close()

    mode = "DRY-RUN" if args.dry_run else ("REINDEX-PG" if args.reindex_from_pg else "SYNC")
    print(
        f"[{mode}] scanned={stats.scanned} added={stats.added} updated={stats.updated} "
        f"skipped={stats.skipped} pruned={stats.pruned} failed={stats.failed} "
        f"chunks={stats.chunks} elapsed={stats.elapsed_seconds:.2f}s"
    )
    return 0 if stats.failed == 0 else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Incrementally ingest Markdown/text/PDF KB docs into PG + Milvus."
    )
    parser.add_argument("--dir", default="data/kb", help="Root KB directory (default: data/kb)")
    parser.add_argument("--config", default=None, help="Optional path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-ingest even if hash matches")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without writing")
    parser.add_argument("--limit", type=int, default=None, help="Max changed docs to process")
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Delete documents from PG and vector store that no longer exist on disk",
    )
    parser.add_argument(
        "--reindex-from-pg",
        action="store_true",
        help="Rebuild vector store chunks directly from PG kb_documents",
    )
    parser.add_argument(
        "--recreate-milvus",
        action="store_true",
        help="Drop and recreate Milvus collection before --reindex-from-pg",
    )
    parser.add_argument(
        "--embedding-base-url",
        default=None,
        help="Override rag.embedding_base_url for this run (e.g. temporary dGPU endpoint)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
