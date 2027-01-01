"""Fetch high-resolution character build infographics from Miyoushe guide groups.

Sources:
- Genshin Impact: 西风驿站 (editor 猫冬, uid=74019947, game_id=2)
- Honkai: Star Rail: 星穹中心 (uid=368830308, game_id=6)

For each character, keeps the newest post's primary infographic (`images[0]`),
saves it under `data/kb_images/<game>/<entity>_<source>.<ext>`, and writes a
matching `.json` sidecar with aliases, version, source, and post URL for
`scripts/ingest_images.py`.

Usage:
    python scripts/fetch_miyoushe_images.py --dry-run
    python scripts/fetch_miyoushe_images.py --out data/kb_images
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.miyoushe.com/",
}
USER_POST_LIST_API = "https://bbs-api.miyoushe.com/painter/wapi/userPostList"

_BRACKET_RE = re.compile(r"【([^】]+)】")
_VERSION_RE = re.compile(r"[Vv]?(\d+\.\d+)")
_SAFE_NAME_RE = re.compile(r'[\\/:*?"<>|\s]+')


@dataclass(slots=True)
class GuideImageItem:
    game: str
    source: str
    post_id: str
    subject: str
    entity_name: str
    aliases: list[str]
    version: str
    image_url: str
    post_url: str
    created_at: int


def _safe_stem(name: str) -> str:
    return _SAFE_NAME_RE.sub("_", name.strip()).strip("_.")


_NON_ALIAS_PREFIXES = frozenset({"魔导"})


def parse_maodong_title(subject: str) -> tuple[str, list[str], str] | None:
    """Parse 西风驿站 (猫冬) Genshin character guide title -> (entity, aliases, version)."""
    if not any(k in subject for k in ("攻略图鉴", "一图流", "角色攻略")):
        return None
    if any(
        skip in subject
        for skip in (
            "合集",
            "汇总",
            "盘点",
            "排行",
            "前瞻",
            "兑换码",
            "深渊",
            "危战",
            "浅谈",
            "研讨",
            "指南",
            "？",
            "?",
            "#角色攻略#",
        )
    ):
        return None

    version = ""
    for b in _BRACKET_RE.findall(subject):
        m = _VERSION_RE.search(b)
        if m:
            version = m.group(1)
            break

    body = _BRACKET_RE.sub("", subject).strip()

    # Special case: "少女·哥伦比娅 配装攻略一图流"
    if body.startswith("少女·哥伦比娅"):
        return "哥伦比娅", ["少女"], version
    # Special case: "旅行者·火主配装攻略一图流"
    if body.startswith("旅行者·") or body.startswith("旅行者-"):
        sub = re.split(r"[·-]", body, maxsplit=1)[1]
        sub = re.sub(r"(配装配队|配装攻略|角色攻略|攻略图鉴|一图流|攻略).*$", "", sub).strip()
        if sub:
            return f"旅行者-{sub}", [sub], version

    # Strip trailing weapon/artifact/build suffixes BEFORE splitting on /
    cleaned = re.sub(
        r"(武器/圣遗物/配队|武器/圣遗物|配装配队攻略|配装配队|配装攻略|角色攻略|攻略图鉴|养成一图流|一图流|攻略).*$",
        "",
        body,
    ).strip(" ·•|｜-—")
    head = re.split(r"[·•|｜]", cleaned, maxsplit=1)[0].strip(" -—·")
    if not head or len(head) > 20:
        return None

    aliases: list[str] = []
    entity = head

    # Pattern: "女皇/冰神-安娜丝塔夏", "木偶-桑多涅", "魔导-菲谢尔"
    if "-" in head:
        left, _, right = head.partition("-")
        left = left.strip()
        right = right.strip()
        if right:
            entity = right
            aliases.extend(
                a.strip()
                for a in left.split("/")
                if a.strip() and a.strip() != entity and a.strip() not in _NON_ALIAS_PREFIXES
            )
    elif "/" in head:
        parts = [p.strip() for p in head.split("/") if p.strip()]
        if parts:
            entity = parts[-1]
            aliases.extend(
                p for p in parts[:-1] if p != entity and p not in _NON_ALIAS_PREFIXES
            )

    entity = entity.strip("「」『』《》 ")
    if not entity:
        return None
    return entity, aliases, version


def parse_xingqiong_title(subject: str) -> tuple[str, list[str], str] | None:
    """Parse 星穹中心 HSR title `【星穹中心】<角色>养成一图流` -> (entity, aliases, version)."""
    if "养成一图流" not in subject:
        return None
    if any(skip in subject for skip in ("合集", "汇总", "盘点")):
        return None

    version = ""
    for b in _BRACKET_RE.findall(subject):
        m = _VERSION_RE.search(b)
        if m:
            version = m.group(1)
            break

    body = _BRACKET_RE.sub("", subject).strip()
    entity = body.split("养成一图流", 1)[0].strip(" ·•|｜-—「」『』")
    entity = re.sub(r"(角色|光锥.*|遗器.*|配队.*)$", "", entity).strip(" ·•|｜-—")
    if not entity or len(entity) > 24:
        return None

    aliases: list[str] = []
    if entity == "卡夫卡":
        entity = "卡芙卡"
        aliases.append("卡夫卡")
    if "·" in entity:
        parts = [p.strip() for p in entity.split("·") if p.strip()]
        if len(parts) == 2 and parts[0] in {"星神", "SP"} and len(parts[1]) >= 2:
            aliases.append(parts[1])
    return entity, aliases, version


async def scan_creator_guides(
    client: httpx.AsyncClient,
    *,
    uid: str,
    game: str,
    game_id: int,
    source: str,
    parser_fn: Any,
    max_pages: int = 40,
) -> list[GuideImageItem]:
    """Paginate through a Miyoushe creator's posts and keep the newest infographic per entity."""
    seen_entities: dict[str, GuideImageItem] = {}
    offset = ""
    for _ in range(max_pages):
        params: dict[str, Any] = {"uid": uid, "size": 20}
        if offset:
            params["offset"] = offset
        resp = await client.get(USER_POST_LIST_API, params=params, headers=HEADERS)
        resp.raise_for_status()
        data = resp.json().get("data") or {}
        items = data.get("list") or []
        if not items:
            break

        for entry in items:
            post = entry.get("post") or {}
            if post.get("game_id") != game_id:
                continue
            images = post.get("images") or []
            if not images:
                continue
            subject = str(post.get("subject") or "")
            parsed = parser_fn(subject)
            if parsed is None:
                continue
            entity, aliases, version = parsed
            key = entity.lower()
            created_at = int(post.get("created_at") or 0)
            post_id = str(post.get("post_id") or "")
            if key in seen_entities and seen_entities[key].created_at >= created_at:
                continue
            game_slug = "ys" if game == "genshin" else "sr"
            seen_entities[key] = GuideImageItem(
                game=game,
                source=source,
                post_id=post_id,
                subject=subject,
                entity_name=entity,
                aliases=aliases,
                version=version,
                image_url=str(images[0]),
                post_url=f"https://www.miyoushe.com/{game_slug}/article/{post_id}",
                created_at=created_at,
            )

        if data.get("is_last"):
            break
        next_off = str(data.get("next_offset") or "")
        if not next_off or next_off == offset:
            break
        offset = next_off
        await asyncio.sleep(0.2)

    return sorted(seen_entities.values(), key=lambda x: x.created_at, reverse=True)


async def download_guides(
    items: list[GuideImageItem],
    out_dir: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    concurrency: int = 4,
) -> dict[str, int]:
    """Download infographics and write `.json` sidecars into `out_dir/<game>/`."""
    stats = {"total": len(items), "downloaded": 0, "skipped": 0, "failed": 0}
    sem = asyncio.Semaphore(max(1, concurrency))

    async with httpx.AsyncClient(timeout=30.0, follow_redirects=True, headers=HEADERS) as client:

        async def _worker(item: GuideImageItem) -> None:
            url_path = item.image_url.split("?", 1)[0]
            ext = Path(url_path).suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
                ext = ".jpg"
            stem = _safe_stem(f"{item.entity_name}_{item.source}")
            target_dir = out_dir / item.game
            img_path = target_dir / f"{stem}{ext}"
            meta_path = target_dir / f"{stem}.json"

            sidecar = {
                "title": f"{item.entity_name} 一图流",
                "entity_name": item.entity_name,
                "aliases": item.aliases,
                "source": item.source,
                "version": item.version,
                "category": "infographic",
                "summary": f"{item.subject} ({item.post_url})",
            }

            if dry_run:
                alias_str = f" aliases={item.aliases}" if item.aliases else ""
                ver_str = f" v{item.version}" if item.version else ""
                print(f"  [{item.game}] {item.entity_name}{ver_str}{alias_str} <- {item.subject}")
                return

            if not force and img_path.is_file() and img_path.stat().st_size > 1024:
                # Always refresh sidecar metadata if missing
                if not meta_path.is_file():
                    meta_path.write_text(
                        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                stats["skipped"] += 1
                return

            async with sem:
                try:
                    resp = await client.get(item.image_url)
                    resp.raise_for_status()
                    if len(resp.content) < 10_000:
                        # Guard against tiny icons/broken placeholders
                        stats["failed"] += 1
                        return
                    target_dir.mkdir(parents=True, exist_ok=True)
                    img_path.write_bytes(resp.content)
                    meta_path.write_text(
                        json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    stats["downloaded"] += 1
                except Exception as exc:
                    print(f"  [FAIL] {item.game}/{item.entity_name}: {exc}", file=sys.stderr)
                    stats["failed"] += 1

        await asyncio.gather(*(_worker(it) for it in items))

    return stats


async def _run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    t0 = time.monotonic()
    items: list[GuideImageItem] = []

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=HEADERS) as client:
        if args.game in {"all", "genshin"}:
            gs = await scan_creator_guides(
                client,
                uid="74019947",
                game="genshin",
                game_id=2,
                source="西风驿站",
                parser_fn=parse_maodong_title,
                max_pages=args.max_pages,
            )
            print(f"[SCAN] genshin (西风驿站/猫冬): {len(gs)} unique characters")
            items.extend(gs)

        if args.game in {"all", "hsr"}:
            sr = await scan_creator_guides(
                client,
                uid="368830308",
                game="hsr",
                game_id=6,
                source="星穹中心",
                parser_fn=parse_xingqiong_title,
                max_pages=args.max_pages,
            )
            print(f"[SCAN] hsr (星穹中心): {len(sr)} unique characters")
            items.extend(sr)

    if args.limit > 0:
        items = items[: args.limit]

    stats = await download_guides(
        items,
        out_dir,
        force=args.force,
        dry_run=args.dry_run,
        concurrency=args.concurrency,
    )
    elapsed = time.monotonic() - t0
    mode = "DRY-RUN" if args.dry_run else "DONE"
    print(
        f"[{mode}] out={out_dir} total={stats['total']} downloaded={stats['downloaded']} "
        f"skipped={stats['skipped']} failed={stats['failed']} elapsed={elapsed:.1f}s"
    )
    return 0 if stats["failed"] == 0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Miyoushe Genshin (西风驿站) & HSR (星穹中心) infographics."
    )
    parser.add_argument("--out", default="data/kb_images", help="Output directory")
    parser.add_argument("--game", choices=["all", "genshin", "hsr"], default="all")
    parser.add_argument("--max-pages", type=int, default=40, help="Max API pages per creator")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on total items")
    parser.add_argument("--concurrency", type=int, default=4, help="Download concurrency")
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--dry-run", action="store_true", help="List matched items only")
    args = parser.parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    sys.exit(main())
