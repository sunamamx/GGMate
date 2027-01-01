"""Fetch high-quality Genshin Impact community lore & theory posts from Miyoushe.

Sources (zero-auth public Miyoushe BBS APIs, Genshin `gids=2`):
- Topic `#考据` (`topic_id=104`, hot & featured feeds)
- Keyword search (`searchPosts`) across curated lore/theory keywords
- Optional specific lore author UIDs (`--uid`)

Quality gates (configurable via CLI):
- Engagement threshold (`--min-likes`, default 100 or `--min-bookmarks`, default 30)
- Recency filter (`--since-year`, default 2024, avoids outdated early-version theories)
- Minimum clean text length (`--min-chars`, default 800, drops image-only/short posts)
- Non-lore title denylist (giveaways, pull showcases, redeem codes, abyss builds)

Output:
    `data/kb/genshin_analysis/<safe_title>_<post_id>.md`
    with `category: lore_analysis` so RAG marks them as community theories distinct
    from official in-game books/stories.

Usage:
    python scripts/fetch_miyoushe_lore.py --limit 50 --out data/kb
    python scripts/fetch_miyoushe_lore.py --min-likes 50 --since-year 2023 --limit 20
    python scripts/fetch_miyoushe_lore.py --uid 12345678 --min-likes 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://www.miyoushe.com/",
}
TOPIC_POST_LIST_API = "https://bbs-api.miyoushe.com/post/wapi/getTopicPostList"
SEARCH_POSTS_API = "https://bbs-api.miyoushe.com/post/wapi/searchPosts"
USER_POST_LIST_API = "https://bbs-api.miyoushe.com/painter/wapi/userPostList"
POST_FULL_API = "https://bbs-api.miyoushe.com/post/wapi/getPostFull"
ARTICLE_WEB_BASE = "https://www.miyoushe.com/ys/article/"

GENSHIN_GID = 2
LORE_TOPIC_ID = 104  # #考据

DEFAULT_KEYWORDS: tuple[str, ...] = (
    "原学考据",
    "提瓦特 世界观 考据",
    "法涅斯 四执政 考据",
    "坎瑞亚 考据",
    "降临者 考据",
    "龙王 考据",
    "深渊 考据",
)

NON_LORE_TITLE_KEYWORDS: tuple[str, ...] = (
    "抽奖",
    "互关",
    "打卡",
    "兑换码",
    "前瞻直播",
    "晒卡",
    "欧气",
    "萌新求助",
    "配队攻略",
    "配装攻略",
    "一图流",
    "养成攻略",
    "深渊满星",
    "圣遗物评分",
    "抽卡规划",
    "强度榜",
)

_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(slots=True)
class CandidatePost:
    post_id: str
    subject: str
    author: str
    created_at: int
    likes: int
    bookmarks: int
    views: int


def safe_filename(name: str, fallback: str = "post") -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", name.strip()).strip(" ._")
    return cleaned[:72] or fallback


def is_noise_title(subject: str) -> bool:
    s = subject.strip()
    if not s:
        return True
    return any(kw in s for kw in NON_LORE_TITLE_KEYWORDS)


def quill_delta_to_markdown(raw_structured: str) -> str:
    """Convert Miyoushe Quill Delta JSON (`structured_content`) into clean Markdown."""
    if not raw_structured or not raw_structured.strip():
        return ""
    try:
        ops = json.loads(raw_structured)
    except json.JSONDecodeError:
        return ""
    if not isinstance(ops, list):
        return ""

    # Quill Delta applies line-level attributes (header, list, blockquote) on the '\n' op
    # that terminates the line. Accumulate current line text and flush on '\n'.
    lines: list[str] = []
    cur_buf: list[str] = []

    def _flush_line(attrs: dict[str, Any] | None = None) -> None:
        text = "".join(cur_buf).strip()
        cur_buf.clear()
        if not text:
            if lines and lines[-1] != "":
                lines.append("")
            return
        attrs = attrs or {}
        header = attrs.get("header")
        if isinstance(header, int) and header > 0:
            # Reserve H1 for document title; map Quill h1/h2 -> ##, h3+ -> ###
            level = 2 if header <= 2 else 3
            lines.append(f"{'#' * level} {text}")
            return
        list_type = attrs.get("list")
        if list_type in ("bullet", "ordered"):
            lines.append(f"- {text}")
            return
        if attrs.get("blockquote"):
            lines.append(f"> {text}")
            return
        lines.append(text)

    for op in ops:
        if not isinstance(op, dict):
            continue
        ins = op.get("insert")
        attrs = op.get("attributes") if isinstance(op.get("attributes"), dict) else {}
        if isinstance(ins, str):
            parts = ins.split("\n")
            for idx, part in enumerate(parts):
                if part:
                    cur_buf.append(part)
                if idx < len(parts) - 1:
                    # Apply line-level attributes on newline
                    _flush_line(attrs if idx == len(parts) - 2 else None)
        elif isinstance(ins, dict):
            if "divider" in ins:
                _flush_line()
                lines.append("---")
            elif "backup_text" in ins and isinstance(ins["backup_text"], str):
                bt = ins["backup_text"].strip()
                if bt and not bt.startswith("[图片"):
                    cur_buf.append(bt)
            # Silently ignore pure image / emoticon / video / link_card embeds

    if cur_buf:
        _flush_line()

    cleaned_lines: list[str] = []
    for ln in lines:
        norm = re.sub(r"[ \t]+", " ", ln).strip()
        cleaned_lines.append(norm)
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fallback_plain_content(raw_content: str) -> str:
    if not raw_content:
        return ""
    text = raw_content.replace("\\n", "\n").replace("\r\n", "\n")
    text = _HTML_TAG_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def build_frontmatter(meta: dict[str, str]) -> str:
    lines = ["---"]
    for k, v in meta.items():
        if not v:
            continue
        lines.append(f"{k}: {v.replace(chr(10), ' ').strip()}")
    lines.append("---")
    return "\n".join(lines)


def _extract_candidate(item: dict[str, Any]) -> CandidatePost | None:
    post = item.get("post") or {}
    stat = item.get("stat") or {}
    user = item.get("user") or {}
    post_id = str(post.get("post_id") or "").strip()
    subject = str(post.get("subject") or "").strip()
    if not post_id or not subject:
        return None
    return CandidatePost(
        post_id=post_id,
        subject=subject,
        author=str(user.get("nickname") or "").strip(),
        created_at=int(post.get("created_at") or 0),
        likes=int(stat.get("like_num") or 0),
        bookmarks=int(stat.get("bookmark_num") or 0),
        views=int(stat.get("view_num") or 0),
    )


async def fetch_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, Any],
    retries: int = 3,
) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and data.get("retcode", 0) == 0:
                return data
            return None
        except Exception:
            if attempt + 1 >= retries:
                return None
            await asyncio.sleep(0.6 * (attempt + 1))
    return None


async def discover_from_topic(
    client: httpx.AsyncClient,
    *,
    topic_id: int = LORE_TOPIC_ID,
    list_types: tuple[int, ...] = (2, 1),
    max_pages: int = 5,
) -> list[CandidatePost]:
    found: list[CandidatePost] = []
    for list_type in list_types:
        last_id = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {
                "gids": GENSHIN_GID,
                "topic_id": topic_id,
                "list_type": list_type,
                "page_size": 20,
            }
            if last_id:
                params["last_id"] = last_id
            data = await fetch_json(client, TOPIC_POST_LIST_API, params=params)
            payload = (data or {}).get("data") or {}
            posts = payload.get("posts") or []
            if not posts:
                break
            for item in posts:
                cand = _extract_candidate(item)
                if cand:
                    found.append(cand)
            if payload.get("is_last") or not payload.get("last_id"):
                break
            last_id = str(payload["last_id"])
            await asyncio.sleep(0.25)
    return found


async def discover_from_keywords(
    client: httpx.AsyncClient,
    keywords: tuple[str, ...],
    *,
    max_pages: int = 2,
) -> list[CandidatePost]:
    found: list[CandidatePost] = []
    for kw in keywords:
        last_id = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {
                "gids": GENSHIN_GID,
                "keyword": kw,
                "size": 20,
            }
            if last_id:
                params["last_id"] = last_id
            data = await fetch_json(client, SEARCH_POSTS_API, params=params)
            payload = (data or {}).get("data") or {}
            posts = payload.get("posts") or []
            if not posts:
                break
            for item in posts:
                cand = _extract_candidate(item)
                if cand:
                    found.append(cand)
            if payload.get("is_last") or not payload.get("last_id"):
                break
            last_id = str(payload["last_id"])
            await asyncio.sleep(0.25)
    return found


async def discover_from_uids(
    client: httpx.AsyncClient,
    uids: list[str],
    *,
    max_pages: int = 4,
) -> list[CandidatePost]:
    found: list[CandidatePost] = []
    for uid in uids:
        offset = ""
        for _ in range(max_pages):
            params: dict[str, Any] = {"uid": uid, "size": 20}
            if offset:
                params["offset"] = offset
            data = await fetch_json(client, USER_POST_LIST_API, params=params)
            payload = (data or {}).get("data") or {}
            posts = payload.get("list") or []
            if not posts:
                break
            for item in posts:
                post = item.get("post") or {}
                if int(post.get("game_id") or 0) != GENSHIN_GID:
                    continue
                cand = _extract_candidate(item)
                if cand:
                    found.append(cand)
            if payload.get("is_last") or not payload.get("next_offset"):
                break
            offset = str(payload["next_offset"])
            await asyncio.sleep(0.25)
    return found


def filter_candidates(
    candidates: list[CandidatePost],
    *,
    min_likes: int,
    min_bookmarks: int,
    since_year: int,
) -> list[CandidatePost]:
    """Deduplicate and apply engagement, recency, and non-lore title filters."""
    by_id: dict[str, CandidatePost] = {}
    for c in candidates:
        prev = by_id.get(c.post_id)
        if prev is None or c.likes > prev.likes:
            by_id[c.post_id] = c

    since_ts = int(datetime(since_year, 1, 1, tzinfo=UTC).timestamp()) if since_year > 0 else 0
    kept: list[CandidatePost] = []
    for c in by_id.values():
        if is_noise_title(c.subject):
            continue
        if since_ts and c.created_at and c.created_at < since_ts:
            continue
        if c.likes < min_likes and c.bookmarks < min_bookmarks:
            continue
        kept.append(c)

    # Sort by engagement score (bookmarks weighted higher for reference-worthy lore posts)
    kept.sort(key=lambda c: (c.bookmarks * 3 + c.likes, c.created_at), reverse=True)
    return kept


async def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out) / "genshin_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async with httpx.AsyncClient(
        timeout=25.0,
        headers=HEADERS,
        follow_redirects=True,
    ) as client:
        raw_candidates: list[CandidatePost] = []
        if args.uid:
            raw_candidates.extend(await discover_from_uids(client, args.uid, max_pages=args.pages))
        else:
            if not args.no_topic:
                raw_candidates.extend(await discover_from_topic(client, max_pages=args.pages))
            keywords = tuple(args.keywords) if args.keywords else DEFAULT_KEYWORDS
            if keywords and not args.no_search:
                raw_candidates.extend(
                    await discover_from_keywords(client, keywords, max_pages=max(1, args.pages // 2))
                )

        filtered = filter_candidates(
            raw_candidates,
            min_likes=args.min_likes,
            min_bookmarks=args.min_bookmarks,
            since_year=args.since_year,
        )
        print(
            f"Discovered {len(raw_candidates)} raw posts -> "
            f"{len(filtered)} passed quality/recency gates"
        )

        saved = 0
        skipped_short = 0
        failed = 0
        fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")
        target_limit = args.limit

        for cand in filtered:
            if target_limit is not None and saved >= target_limit:
                break
            out_path = out_dir / f"{safe_filename(cand.subject)}_{cand.post_id}.md"
            if args.skip_existing and out_path.exists():
                saved += 1
                continue

            async with sem:
                detail = await fetch_json(client, POST_FULL_API, params={"post_id": cand.post_id})
                await asyncio.sleep(0.2)
            post_wrap = (detail or {}).get("data", {}).get("post") or {}
            post_obj = post_wrap.get("post") or {}
            if not post_obj:
                failed += 1
                continue

            body = quill_delta_to_markdown(str(post_obj.get("structured_content") or ""))
            if not body:
                body = fallback_plain_content(str(post_obj.get("content") or ""))
            if len(body) < args.min_chars:
                skipped_short += 1
                continue

            created_ts = int(post_obj.get("created_at") or cand.created_at or 0)
            pub_date = (
                datetime.fromtimestamp(created_ts, tz=UTC).strftime("%Y-%m-%d")
                if created_ts
                else ""
            )
            fm = build_frontmatter(
                {
                    "game": "genshin",
                    "category": "lore_analysis",
                    "doc_subtype": "community_lore",
                    "entity_name": cand.subject,
                    "author": cand.author,
                    "published_at": pub_date,
                    "likes": str(cand.likes),
                    "bookmarks": str(cand.bookmarks),
                    "source": f"{ARTICLE_WEB_BASE}{cand.post_id}",
                    "fetched_at": fetched_at,
                }
            )
            header_note = (
                f"> 社区考据帖（非官方实锤）｜作者：{cand.author or '未知'}"
                + (f"｜发布于：{pub_date}" if pub_date else "")
                + f"｜赞 {cand.likes} / 收藏 {cand.bookmarks}"
            )
            md = f"{fm}\n\n# {cand.subject}\n\n{header_note}\n\n{body}\n"
            if not args.dry_run:
                out_path.write_text(md, encoding="utf-8")
            saved += 1

    print(
        f"Done: saved={saved}, skipped_short={skipped_short}, failed={failed}, "
        f"dry_run={args.dry_run}, out={out_dir}"
    )
    return 0 if failed == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch curated Genshin Impact community lore analysis posts from Miyoushe."
    )
    parser.add_argument("--out", default="data/kb", help="Output KB root directory")
    parser.add_argument("--limit", type=int, default=100, help="Max number of posts to save")
    parser.add_argument("--pages", type=int, default=4, help="Pages to scan per feed")
    parser.add_argument("--min-likes", type=int, default=100, help="Minimum like count")
    parser.add_argument("--min-bookmarks", type=int, default=30, help="Minimum bookmark count")
    parser.add_argument(
        "--since-year",
        type=int,
        default=2024,
        help="Only keep posts published in or after this year (0 to disable)",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=800,
        help="Minimum cleaned Markdown body length to filter out short/image-only posts",
    )
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent detail fetches")
    parser.add_argument("--uid", action="append", default=[], help="Fetch from specific Miyoushe UID(s)")
    parser.add_argument("--keywords", nargs="*", default=None, help="Custom search keywords")
    parser.add_argument("--no-topic", action="store_true", help="Skip #考据 topic feed")
    parser.add_argument("--no-search", action="store_true", help="Skip keyword search")
    parser.add_argument("--skip-existing", action="store_true", help="Skip already-saved files")
    parser.add_argument("--dry-run", action="store_true", help="Run filters without writing files")
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
