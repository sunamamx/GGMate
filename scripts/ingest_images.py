"""Incremental image catalog sync CLI (local image folder -> PostgreSQL/SQLite kb_images).

Folder convention:
    data/kb_images/<game>/<entity>[_<source>][_<version>].(jpg|png|webp|gif)
Examples:
    data/kb_images/genshin/安娜丝塔夏_西风驿站_7.3.jpg
    data/kb_images/hsr/飞霄.png

Optional sidecar JSON (`<stem>.json`) can specify:
    {"title": "...", "entity_name": "...", "aliases": ["冰神"], "source": "西风驿站", "version": "7.3", "summary": "..."}
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import mimetypes
import sys
import time
from pathlib import Path
from typing import Any

from ggmate.config import load_settings
from ggmate.core.storage import Database, KBImageStore

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

GAME_DIR_MAP: dict[str, str] = {
    "genshin": "genshin",
    "ys": "genshin",
    "原神": "genshin",
    "hsr": "hsr",
    "sr": "hsr",
    "星铁": "hsr",
}


def parse_image_metadata(root: Path, file_path: Path) -> dict[str, Any]:
    """Infer image_id, game, entity_name, source, version, and sidecar JSON metadata."""
    rel = file_path.relative_to(root)
    rel_posix = rel.as_posix()
    image_id = rel_posix.rsplit(".", 1)[0]
    top_dir = rel.parts[0].lower() if len(rel.parts) > 1 else ""
    game = GAME_DIR_MAP.get(top_dir, top_dir)

    stem_parts = [p for p in file_path.stem.split("_") if p]
    entity_name = stem_parts[0] if stem_parts else file_path.stem
    source = stem_parts[1] if len(stem_parts) >= 2 else ""
    version = stem_parts[2] if len(stem_parts) >= 3 else ""
    title = f"{entity_name} 一图流"
    aliases: list[str] = []
    summary = ""
    category = "infographic"

    sidecar = file_path.with_suffix(".json")
    if sidecar.is_file():
        try:
            extra = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                title = str(extra.get("title") or title)
                entity_name = str(extra.get("entity_name") or entity_name)
                source = str(extra.get("source") or source)
                version = str(extra.get("version") or version)
                category = str(extra.get("category") or category)
                summary = str(extra.get("summary") or summary)
                raw_aliases = extra.get("aliases")
                if isinstance(raw_aliases, list):
                    aliases = [str(a).strip() for a in raw_aliases if str(a).strip()]
                elif isinstance(raw_aliases, str):
                    aliases = [a.strip() for a in raw_aliases.replace("，", ",").split(",") if a.strip()]
        except (OSError, json.JSONDecodeError):
            pass

    mime_type = mimetypes.guess_type(file_path.name)[0] or "image/jpeg"
    return {
        "image_id": image_id,
        "title": title,
        "game": game,
        "category": category,
        "entity_name": entity_name,
        "aliases": aliases,
        "source": source,
        "version": version,
        "mime_type": mime_type,
        "summary": summary,
    }


async def sync_images(
    image_dir: Path,
    image_store: KBImageStore,
    *,
    force: bool = False,
    dry_run: bool = False,
    prune: bool = False,
) -> dict[str, int]:
    """Incrementally sync local image files into `kb_images` using SHA256 hashes."""
    stats = {"scanned": 0, "added": 0, "updated": 0, "skipped": 0, "pruned": 0, "failed": 0}
    if not image_dir.is_dir():
        return stats

    existing_hashes = await image_store.list_hashes()
    seen_ids: set[str] = set()

    files = sorted(
        p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    for file_path in files:
        stats["scanned"] += 1
        meta = parse_image_metadata(image_dir, file_path)
        image_id = meta["image_id"]
        seen_ids.add(image_id)

        try:
            file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
        except OSError:
            stats["failed"] += 1
            continue

        old_hash = existing_hashes.get(image_id)
        if not force and old_hash == file_hash:
            stats["skipped"] += 1
            continue

        if not dry_run:
            await image_store.upsert_image(
                image_id=image_id,
                title=meta["title"],
                file_path=str(file_path),
                game=meta["game"],
                category=meta["category"],
                entity_name=meta["entity_name"],
                aliases=meta["aliases"],
                source=meta["source"],
                version=meta["version"],
                mime_type=meta["mime_type"],
                file_hash=file_hash,
                summary=meta["summary"],
            )

        if old_hash is None:
            stats["added"] += 1
        else:
            stats["updated"] += 1

    if prune:
        for stale_id in sorted(set(existing_hashes) - seen_ids):
            if not dry_run:
                await image_store.delete_image(stale_id)
            stats["pruned"] += 1

    return stats


async def _run_cli(args: argparse.Namespace) -> int:
    cfg = load_settings(args.config)
    image_dir = Path(args.dir or cfg.rag.image_dir)
    db = Database(cfg.storage.database_url)
    await db.init_db()
    store = KBImageStore(db)
    t0 = time.monotonic()
    try:
        stats = await sync_images(
            image_dir,
            store,
            force=args.force,
            dry_run=args.dry_run,
            prune=args.prune,
        )
        elapsed = time.monotonic() - t0
        mode = "DRY-RUN" if args.dry_run else "SYNC"
        print(
            f"[{mode}] dir={image_dir} scanned={stats['scanned']} added={stats['added']} "
            f"updated={stats['updated']} skipped={stats['skipped']} pruned={stats['pruned']} "
            f"failed={stats['failed']} elapsed={elapsed:.2f}s"
        )
        return 0 if stats["failed"] == 0 else 1
    finally:
        await db.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync local guide images into GGMate kb_images.")
    parser.add_argument("--dir", default="", help="Image directory (defaults to rag.image_dir)")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--force", action="store_true", help="Re-upsert all images ignoring hash")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes without DB writes")
    parser.add_argument("--prune", action="store_true", help="Remove DB entries missing from disk")
    args = parser.parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
