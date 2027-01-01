"""Fetch Genshin Impact official lore, in-game books, character/weapon/artifact stories,
and BWIKI Northland Library worldview articles into Markdown files for `scripts/ingest_kb.py`.

Sources (zero-auth public APIs):
- Project Amber / Yatta (`https://gi.yatta.moe/api/v2/chs/...`):
  - In-game Books (`genshin_books/`, `category: book`)
  - Character Stories (`genshin_stories/avatars/`, `category: story`)
  - Weapon Stories (`genshin_stories/weapons/`, `category: story`)
  - Artifact Set Stories (`genshin_stories/artifacts/`, `category: story`)
- BWIKI Genshin Wiki (`https://wiki.biligame.com/ys/api.php`):
  - Northland Library worldview, timelines, nations & factions (`genshin_lore/`, `category: lore`)

Usage:
    python scripts/fetch_genshin_lore.py --target all --out data/kb
    python scripts/fetch_genshin_lore.py --target books --limit 5
    python scripts/fetch_genshin_lore.py --target worldview --limit 10
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

YATTA_BASE = "https://gi.yatta.moe/api/v2/chs"
YATTA_WEB = "https://gi.yatta.moe/chs/archive"
BWIKI_API = "https://wiki.biligame.com/ys/api.php"
BWIKI_WEB = "https://wiki.biligame.com/ys/"

DEFAULT_HEADERS = {
    "User-Agent": "GGMate-Lore-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)",
}

_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_ARTIFACT_SLOT_NAMES: dict[str, str] = {
    "EQUIP_BRACER": "生之花",
    "EQUIP_NECKLACE": "死之羽",
    "EQUIP_SHOES": "时之沙",
    "EQUIP_RING": "空之杯",
    "EQUIP_DRESS": "理之冠",
}
_ARTIFACT_SLOT_ORDER: tuple[str, ...] = (
    "EQUIP_BRACER",
    "EQUIP_NECKLACE",
    "EQUIP_SHOES",
    "EQUIP_RING",
    "EQUIP_DRESS",
)

# Curated core worldview & history pages from BWIKI Genshin Northland Library (北陆图书馆).
DEFAULT_WORLDVIEW_PAGES: tuple[str, ...] = (
    "北陆图书馆",
    "提瓦特编年史",
    "天理",
    "坎瑞亚",
    "深渊教团",
    "愚人众",
    "魔女会",
    "尘世七执政",
    "蒙德",
    "璃月",
    "稻妻",
    "须弥",
    "枫丹",
    "纳塔",
    "至冬",
    "挪德卡莱",
    "渊下宫",
    "白夜国",
    "龙族文明",
    "龙脊雪山",
    "层岩巨渊",
    "沉玉谷",
    "雷穆利亚",
    "旧日之海",
    "赤王",
    "仙人",
    "魔神",
    "天使",
    "三月",
    "降临者",
    "神之眼",
    "神之心",
    "地脉",
    "深渊",
    "冒险家协会",
    "西风骑士团",
    "璃月七星",
    "须弥教令院",
    "戴因斯雷布",
    "尼伯龙根",
    "法涅斯",
    "阿斯莫代",
    "伊斯塔露",
    "若娜瓦",
    "莱茵多特",
)


def safe_filename(name: str, fallback: str = "untitled") -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", name.strip()).strip(" ._")
    return cleaned[:80] or fallback


def clean_game_text(raw: str) -> str:
    """Normalize Genshin in-game rich text tags and escaped newlines into clean plain text."""
    if not raw:
        return ""
    text = raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    # Remove/unwrap Unity-style color & formatting tags
    text = re.sub(r"<color=[^>]+>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</color>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</?(?:i|b|u|em|strong|size(?:=[^>]*)?)>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    # Placeholder replacements
    text = text.replace("{NICKNAME}", "旅行者")
    # Gender / layout placeholders: {M#他}{F#她} -> 他/她 ; {LAYOUT_PC#...} -> inner text
    text = re.sub(r"\{M#([^}]*)\}\{F#([^}]*)\}", r"\1/\2", text)
    text = re.sub(r"\{F#([^}]*)\}\{M#([^}]*)\}", r"\2/\1", text)
    text = re.sub(r"\{LAYOUT_MOBILE#[^}]*\}", "", text)
    text = re.sub(r"\{LAYOUT_PS#[^}]*\}", "", text)
    text = re.sub(r"\{LAYOUT_PC#([^}]*)\}", r"\1", text)
    text = re.sub(r"\{RUBY#\[[^\]]*\]([^}]*)\}", r"\1", text)
    # Strip trailing whitespace per line and collapse excessive blank lines
    lines = [ln.rstrip() for ln in text.splitlines()]
    normalized = "\n".join(lines).strip()
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized


class _BWikiHTMLToMarkdown(HTMLParser):
    """Convert BWIKI MediaWiki parsed HTML into clean heading-aware Markdown."""

    _SKIP_CLASSES = frozenset(
        {
            "mw-editsection",
            "toc",
            "navbox",
            "navbox-inner",
            "breadcrumb",
            "reference",
            "mw-references-wrap",
            "noprint",
            "nomobile",
            "mbox-small",
            "ambox",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        self._in_heading = 0

    def _should_skip_tag(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag in ("script", "style", "noscript", "svg", "sup"):
            return True
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if classes & self._SKIP_CLASSES:
            return True
        style = attr_map.get("style", "").replace(" ", "").lower()
        return "display:none" in style

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth += 1
            return
        if self._should_skip_tag(t, attrs):
            self._skip_depth = 1
            return

        if t in ("h2", "h3", "h4"):
            level = int(t[1])
            self._in_heading = level
            self._parts.append(f"\n\n{'#' * level} ")
        elif t == "h5":
            self._in_heading = 4
            self._parts.append("\n\n#### ")
        elif t in ("p", "div", "tr", "br"):
            self._parts.append("\n")
        elif t == "li":
            self._parts.append("\n- ")
        elif t in ("td", "th"):
            self._parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t in ("h2", "h3", "h4", "h5"):
            self._in_heading = 0
            self._parts.append("\n")
        elif t in ("p", "tr", "ul", "ol"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_heading:
            self._parts.append(data.strip())
        else:
            self._parts.append(data)

    _NOISE_PATTERNS = (
        "Ctrl+D",
        "WIKI功能→编辑",
        "觉得WIKI好玩的话",
        "新建相应的图鉴页请点击",
        "本页面由玩家共同编辑",
        "本页面内容存在缺失",
        "本页面内容待补充完善",
        "欢迎您参与到WIKI页面",
        "可以在下方评论区留言",
        "大家如果看到空缺的地方",
        "请大家不要添加游戏内未实装",
    )

    def to_markdown(self) -> str:
        raw = "".join(self._parts)
        lines: list[str] = []
        for ln in raw.splitlines():
            cleaned = re.sub(r"[ \t]+", " ", ln).strip()
            # Drop stray leading table separators, edit markers, or site boilerplate
            if cleaned in ("|", "编辑", "[编辑]", "目录", "展开", "折叠"):
                continue
            if cleaned.startswith("首页 >"):
                continue
            if any(pat in cleaned for pat in self._NOISE_PATTERNS):
                continue
            if cleaned.startswith("| "):
                cleaned = cleaned[2:].strip()
            lines.append(cleaned)
        # Before the first H2/H3 heading, strip navigation link menus (short single-item lines)
        # while preserving any real introductory prose paragraphs (> 24 chars).
        first_heading_idx = next(
            (i for i, ln in enumerate(lines) if ln.startswith(("## ", "### "))),
            None,
        )
        if first_heading_idx is not None and first_heading_idx > 0:
            preamble = [ln for ln in lines[:first_heading_idx] if ln]
            short_count = sum(1 for ln in preamble if len(ln) <= 20)
            if preamble and short_count >= 5 and short_count / len(preamble) >= 0.7:
                kept_intro = [ln for ln in preamble if len(ln) > 20]
                lines = kept_intro + [""] + lines[first_heading_idx:]
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def bwiki_html_to_markdown(raw_html: str) -> str:
    if not raw_html:
        return ""
    parser = _BWikiHTMLToMarkdown()
    parser.feed(raw_html)
    parser.close()
    return parser.to_markdown()


def build_frontmatter(meta: dict[str, str]) -> str:
    lines = ["---"]
    for k, v in meta.items():
        if not v:
            continue
        safe_val = v.replace("\n", " ").strip()
        lines.append(f"{k}: {safe_val}")
    lines.append("---")
    return "\n".join(lines)


async def fetch_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    retries: int = 3,
) -> dict[str, Any] | None:
    for attempt in range(retries):
        try:
            resp = await client.get(url, params=params)
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict):
                return data
            return None
        except Exception:
            if attempt + 1 >= retries:
                return None
            await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def fetch_books(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    skip_existing: bool = False,
) -> tuple[int, int]:
    """Fetch all Genshin Impact in-game books from Yatta API."""
    target_dir = out_dir / "genshin_books"
    target_dir.mkdir(parents=True, exist_ok=True)
    listing = await fetch_json(client, f"{YATTA_BASE}/book")
    items = (listing or {}).get("data", {}).get("items", {})
    book_ids = list(items.keys())
    if limit is not None:
        book_ids = book_ids[:limit]

    saved = 0
    failed = 0
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    async def _one(book_id: str) -> None:
        nonlocal saved, failed
        meta_item = items.get(book_id, {})
        name = str(meta_item.get("name") or f"Book_{book_id}").strip()
        out_path = target_dir / f"{safe_filename(name, f'book_{book_id}')}_{book_id}.md"
        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            detail = await fetch_json(client, f"{YATTA_BASE}/book/{book_id}")
        data = (detail or {}).get("data")
        if not isinstance(data, dict):
            failed += 1
            return

        volumes = data.get("volume") or []
        if not volumes:
            return

        sections: list[str] = []
        for vol in volumes:
            vol_name = str(vol.get("name") or "").strip()
            vol_desc = clean_game_text(str(vol.get("description") or ""))
            story_id = vol.get("storyId")
            vol_text = ""
            if story_id:
                async with sem:
                    rd = await fetch_json(client, f"{YATTA_BASE}/readable/Book{story_id}")
                if rd and isinstance(rd.get("data"), str):
                    vol_text = clean_game_text(rd["data"])
            if not vol_text and not vol_desc:
                continue
            heading = vol_name or f"{name}·卷"
            block = [f"## {heading}"]
            if vol_desc:
                block.append(f"> {vol_desc.replace(chr(10), ' ')}")
            if vol_text:
                block.append(vol_text)
            sections.append("\n\n".join(block))

        if not sections:
            return

        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "book",
                "doc_subtype": "ingame_book",
                "entity_name": name,
                "source": f"{YATTA_WEB}/book/{book_id}",
                "fetched_at": fetched_at,
            }
        )
        content = f"{fm}\n\n# {name}\n\n" + "\n\n".join(sections) + "\n"
        out_path.write_text(content, encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(bid) for bid in book_ids))
    return saved, failed


async def fetch_avatar_stories(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    skip_existing: bool = False,
) -> tuple[int, int]:
    """Fetch all Genshin Impact character stories from Yatta `avatarFetter` API."""
    target_dir = out_dir / "genshin_stories" / "avatars"
    target_dir.mkdir(parents=True, exist_ok=True)
    listing = await fetch_json(client, f"{YATTA_BASE}/avatar")
    items = (listing or {}).get("data", {}).get("items", {})
    avatar_ids = list(items.keys())
    if limit is not None:
        avatar_ids = avatar_ids[:limit]

    saved = 0
    failed = 0
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    async def _one(avatar_id: str) -> None:
        nonlocal saved, failed
        meta_item = items.get(avatar_id, {})
        name = str(meta_item.get("name") or f"Avatar_{avatar_id}").strip()
        out_path = target_dir / f"{safe_filename(name, f'avatar_{avatar_id}')}_{avatar_id}.md"
        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            fetter = await fetch_json(client, f"{YATTA_BASE}/avatarFetter/{avatar_id}")
        stories = (fetter or {}).get("data", {}).get("story")
        if not isinstance(stories, dict) or not stories:
            return

        sections: list[str] = []
        for _, entry in sorted(stories.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999):
            if not isinstance(entry, dict):
                continue
            st_title = clean_game_text(str(entry.get("title") or ""))
            st_text = clean_game_text(str(entry.get("text") or ""))
            if not st_text:
                continue
            heading = st_title or "角色故事"
            sections.append(f"## {heading}\n\n{st_text}")

        if not sections:
            return

        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "story",
                "doc_subtype": "character_story",
                "entity_name": name,
                "region": str(meta_item.get("region") or ""),
                "source": f"{YATTA_WEB}/avatar/{avatar_id}",
                "fetched_at": fetched_at,
            }
        )
        content = f"{fm}\n\n# {name} 角色故事\n\n" + "\n\n".join(sections) + "\n"
        out_path.write_text(content, encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(aid) for aid in avatar_ids))
    return saved, failed


async def fetch_weapon_stories(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    skip_existing: bool = False,
) -> tuple[int, int]:
    """Fetch Genshin Impact weapon lore stories from Yatta API."""
    target_dir = out_dir / "genshin_stories" / "weapons"
    target_dir.mkdir(parents=True, exist_ok=True)
    listing = await fetch_json(client, f"{YATTA_BASE}/weapon")
    items = (listing or {}).get("data", {}).get("items", {})
    weapon_ids = list(items.keys())
    if limit is not None:
        weapon_ids = weapon_ids[:limit]

    saved = 0
    failed = 0
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    async def _one(weapon_id: str) -> None:
        nonlocal saved, failed
        meta_item = items.get(weapon_id, {})
        name = str(meta_item.get("name") or f"Weapon_{weapon_id}").strip()
        out_path = target_dir / f"{safe_filename(name, f'weapon_{weapon_id}')}_{weapon_id}.md"
        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            detail = await fetch_json(client, f"{YATTA_BASE}/weapon/{weapon_id}")
        data = (detail or {}).get("data")
        if not isinstance(data, dict):
            failed += 1
            return

        desc = clean_game_text(str(data.get("description") or ""))
        story_ids = data.get("storyId") or []
        if isinstance(story_ids, (str, int)):
            story_ids = [str(story_ids)]

        story_blocks: list[str] = []
        for sid in story_ids:
            async with sem:
                rd = await fetch_json(client, f"{YATTA_BASE}/readable/Weapon{sid}")
            if rd and isinstance(rd.get("data"), str):
                cleaned = clean_game_text(rd["data"])
                if cleaned:
                    story_blocks.append(cleaned)

        if not story_blocks:
            return

        body_parts: list[str] = []
        if desc:
            body_parts.append(f"> {desc.replace(chr(10), ' ')}")
        body_parts.append("## 武器故事\n\n" + "\n\n".join(story_blocks))

        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "story",
                "doc_subtype": "weapon_story",
                "entity_name": name,
                "source": f"{YATTA_WEB}/weapon/{weapon_id}",
                "fetched_at": fetched_at,
            }
        )
        content = f"{fm}\n\n# {name} 背景故事\n\n" + "\n\n".join(body_parts) + "\n"
        out_path.write_text(content, encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(wid) for wid in weapon_ids))
    return saved, failed


async def fetch_artifact_stories(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    skip_existing: bool = False,
) -> tuple[int, int]:
    """Fetch Genshin Impact artifact set piece stories from Yatta API."""
    target_dir = out_dir / "genshin_stories" / "artifacts"
    target_dir.mkdir(parents=True, exist_ok=True)
    listing = await fetch_json(client, f"{YATTA_BASE}/reliquary")
    items = (listing or {}).get("data", {}).get("items", {})
    rel_ids = list(items.keys())
    if limit is not None:
        rel_ids = rel_ids[:limit]

    saved = 0
    failed = 0
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    async def _one(rel_id: str) -> None:
        nonlocal saved, failed
        meta_item = items.get(rel_id, {})
        name = str(meta_item.get("name") or f"Relic_{rel_id}").strip()
        out_path = target_dir / f"{safe_filename(name, f'artifact_{rel_id}')}_{rel_id}.md"
        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            detail = await fetch_json(client, f"{YATTA_BASE}/reliquary/{rel_id}")
        data = (detail or {}).get("data")
        if not isinstance(data, dict):
            failed += 1
            return

        suit = data.get("suit")
        if not isinstance(suit, dict) or not suit:
            return

        sections: list[str] = []
        ordered_slots = [s for s in _ARTIFACT_SLOT_ORDER if s in suit] + [
            s for s in suit if s not in _ARTIFACT_SLOT_ORDER
        ]
        for slot in ordered_slots:
            piece = suit.get(slot)
            if not isinstance(piece, dict):
                continue
            piece_name = str(piece.get("name") or "").strip()
            piece_desc = clean_game_text(str(piece.get("description") or ""))
            icon = str(piece.get("icon") or "")
            readable_suffix = icon.removeprefix("UI_RelicIcon_") if icon.startswith("UI_RelicIcon_") else ""
            piece_story = ""
            if readable_suffix:
                async with sem:
                    rd = await fetch_json(client, f"{YATTA_BASE}/readable/Relic{readable_suffix}")
                if rd and isinstance(rd.get("data"), str):
                    piece_story = clean_game_text(rd["data"])
            if not piece_story and not piece_desc:
                continue
            slot_label = _ARTIFACT_SLOT_NAMES.get(slot, slot)
            heading = f"## {slot_label}：{piece_name}" if piece_name else f"## {slot_label}"
            parts = [heading]
            if piece_desc:
                parts.append(f"> {piece_desc.replace(chr(10), ' ')}")
            if piece_story:
                parts.append(piece_story)
            sections.append("\n\n".join(parts))

        if not sections:
            return

        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "story",
                "doc_subtype": "artifact_story",
                "entity_name": name,
                "source": f"{YATTA_WEB}/reliquary/{rel_id}",
                "fetched_at": fetched_at,
            }
        )
        content = f"{fm}\n\n# {name} 圣遗物故事\n\n" + "\n\n".join(sections) + "\n"
        out_path.write_text(content, encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(rid) for rid in rel_ids))
    return saved, failed


BWIKI_QUEST_CATEGORIES: dict[str, tuple[str, str, str]] = {
    # target_name -> (BWIKI Category name, subfolder under genshin_quests, doc_subtype)
    "archon_quests": ("魔神任务", "archon", "archon_quest"),
    "world_quests": ("世界任务", "world", "world_quest"),
    "story_quests": ("传说任务", "story", "story_quest"),
}


async def fetch_bwiki_category_titles(
    client: httpx.AsyncClient,
    category: str,
    *,
    delay: float = 0.4,
    limit: int | None = None,
) -> list[str]:
    """List canonical namespace-0 page titles in a BWIKI category via MediaWiki API."""
    titles: list[str] = []
    cmcontinue: str | None = None
    while True:
        params: dict[str, str] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmnamespace": "0",
            "cmlimit": "500",
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = await fetch_json(client, BWIKI_API, params=params)
        if not data:
            break
        members = (data.get("query") or {}).get("categorymembers") or []
        for m in members:
            t = str(m.get("title") or "").strip()
            if t:
                titles.append(t)
                if limit is not None and len(titles) >= limit:
                    return titles
        cmcontinue = (data.get("continue") or {}).get("cmcontinue")
        if not cmcontinue:
            break
        if delay > 0:
            await asyncio.sleep(delay)
    return titles


async def fetch_bwiki_pages(
    client: httpx.AsyncClient,
    target_dir: Path,
    titles: list[str],
    *,
    sem: asyncio.Semaphore,
    doc_subtype: str,
    delay: float = 0.4,
    skip_existing: bool = False,
    min_chars: int = 120,
) -> tuple[int, int]:
    """Fetch a list of BWIKI pages with polite rate limiting and save as Markdown."""
    target_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    failed = 0
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    async def _one(title: str) -> None:
        nonlocal saved, failed
        out_path = target_dir / f"{safe_filename(title)}.md"
        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            data = await fetch_json(
                client,
                BWIKI_API,
                params={
                    "action": "parse",
                    "page": title,
                    "prop": "text",
                    "redirects": "1",
                    "format": "json",
                },
            )
            if delay > 0:
                await asyncio.sleep(delay)
        if not data or "error" in data:
            return
        parsed = data.get("parse") or {}
        raw_html = (parsed.get("text") or {}).get("*", "")
        md_body = bwiki_html_to_markdown(raw_html)
        if len(md_body) < min_chars:
            return

        resolved_title = str(parsed.get("title") or title).strip()
        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "lore",
                "doc_subtype": doc_subtype,
                "entity_name": resolved_title,
                "source": f"{BWIKI_WEB}{quote(resolved_title)}",
                "fetched_at": fetched_at,
            }
        )
        content = f"{fm}\n\n# {resolved_title}\n\n{md_body}\n"
        out_path.write_text(content, encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(t) for t in titles))
    return saved, failed


async def fetch_worldview_pages(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    pages: tuple[str, ...] = DEFAULT_WORLDVIEW_PAGES,
    limit: int | None = None,
    delay: float = 0.4,
    skip_existing: bool = False,
) -> tuple[int, int]:
    """Fetch curated Genshin Impact worldview & timeline articles from BWIKI."""
    titles = list(pages[:limit] if limit is not None else pages)
    return await fetch_bwiki_pages(
        client,
        out_dir / "genshin_lore",
        titles,
        sem=sem,
        doc_subtype="worldview",
        delay=delay,
        skip_existing=skip_existing,
    )


async def fetch_bwiki_quests(
    client: httpx.AsyncClient,
    out_dir: Path,
    quest_target: str,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    delay: float = 0.4,
    skip_existing: bool = False,
) -> tuple[int, int]:
    """Fetch Genshin Impact quest lore/dialogue pages from a BWIKI category."""
    cat_name, subfolder, doc_subtype = BWIKI_QUEST_CATEGORIES[quest_target]
    titles = await fetch_bwiki_category_titles(client, cat_name, delay=delay, limit=limit)
    if not titles:
        return 0, 1
    return await fetch_bwiki_pages(
        client,
        out_dir / "genshin_quests" / subfolder,
        titles,
        sem=sem,
        doc_subtype=doc_subtype,
        delay=delay,
        skip_existing=skip_existing,
    )


async def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    sem = asyncio.Semaphore(max(1, args.concurrency))
    bwiki_sem = asyncio.Semaphore(min(2, max(1, args.concurrency)))
    if args.target == "all":
        targets: tuple[str, ...] = (
            "books",
            "avatars",
            "weapons",
            "artifacts",
            "worldview",
            "archon_quests",
            "world_quests",
        )
    elif args.target == "quests":
        targets = ("archon_quests", "world_quests", "story_quests")
    else:
        targets = (args.target,)

    total_saved = 0
    total_failed = 0
    async with httpx.AsyncClient(
        timeout=25.0,
        headers=DEFAULT_HEADERS,
        follow_redirects=True,
    ) as client:
        for t in targets:
            if t == "books":
                s, f = await fetch_books(
                    client, out_dir, sem=sem, limit=args.limit, skip_existing=args.skip_existing
                )
            elif t == "avatars":
                s, f = await fetch_avatar_stories(
                    client, out_dir, sem=sem, limit=args.limit, skip_existing=args.skip_existing
                )
            elif t == "weapons":
                s, f = await fetch_weapon_stories(
                    client, out_dir, sem=sem, limit=args.limit, skip_existing=args.skip_existing
                )
            elif t == "artifacts":
                s, f = await fetch_artifact_stories(
                    client, out_dir, sem=sem, limit=args.limit, skip_existing=args.skip_existing
                )
            elif t == "worldview":
                s, f = await fetch_worldview_pages(
                    client,
                    out_dir,
                    sem=bwiki_sem,
                    limit=args.limit,
                    delay=args.bwiki_delay,
                    skip_existing=args.skip_existing,
                )
            elif t in BWIKI_QUEST_CATEGORIES:
                s, f = await fetch_bwiki_quests(
                    client,
                    out_dir,
                    t,
                    sem=bwiki_sem,
                    limit=args.limit,
                    delay=args.bwiki_delay,
                    skip_existing=args.skip_existing,
                )
            else:
                continue
            print(f"[{t}] saved={s}, failed={f}")
            total_saved += s
            total_failed += f

    print(f"Done: total_saved={total_saved}, total_failed={total_failed}, out={out_dir}")
    return 0 if total_failed == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Genshin Impact books, stories, and lore.")
    parser.add_argument(
        "--target",
        choices=(
            "all",
            "books",
            "avatars",
            "weapons",
            "artifacts",
            "worldview",
            "archon_quests",
            "world_quests",
            "story_quests",
            "quests",
        ),
        default="all",
        help="Which lore category to fetch",
    )
    parser.add_argument("--out", default="data/kb", help="Output KB root directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit items per target (for testing)")
    parser.add_argument("--concurrency", type=int, default=6, help="Max concurrent HTTP requests")
    parser.add_argument(
        "--bwiki-delay",
        type=float,
        default=0.4,
        help="Polite per-request delay in seconds for BWIKI API calls",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files that already exist on disk",
    )
    args = parser.parse_args()
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
