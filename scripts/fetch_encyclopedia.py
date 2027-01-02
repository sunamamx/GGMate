"""Fetch Genshin Impact & Honkai: Star Rail encyclopedia & ascension materials.

Sources (zero-auth, official/community public APIs):
- Genshin Impact (BWIKI MediaWiki wikitext templates, up to latest version):
  - Character ascension & talent materials (`Category:角色`)
  - Weapons (`Template:武器图鉴`)
  - Artifacts (`Template:圣遗物套装`)
- Honkai: Star Rail (Miyoushe SR Wiki static CDN JSON API):
  - Character ascension & trace materials (`channel_id=18`, `role_ascension`)
  - Light Cones (`channel_id=19`, `data-data` JSON)
  - Relics & Planar Ornaments (`channel_id=30`, `data-data` JSON)

Usage:
    python scripts/fetch_encyclopedia.py --target all --out data/kb
    python scripts/fetch_encyclopedia.py --target genshin --limit 5
    python scripts/fetch_encyclopedia.py --target hsr --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from datetime import UTC, datetime
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import httpx

BWIKI_YS_API = "https://wiki.biligame.com/ys/api.php"
BWIKI_YS_BASE = "https://wiki.biligame.com/ys/"
SR_LIST_API = (
    "https://api-takumi-static.mihoyo.com/common/blackboard/sr_wiki/v1/home/content/list"
    "?app_sn=sr_wiki&channel_id={channel_id}"
)
SR_DETAIL_API = (
    "https://api-takumi-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info"
    "?app_sn=sr_wiki&content_id={content_id}"
)
SR_PAGE_URL = "https://bbs.mihoyo.com/sr/wiki/content/{content_id}/detail"

BWIKI_HEADERS = {"User-Agent": "GGMate-Wiki-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)"}
SR_HEADERS = {
    "User-Agent": "GGMate-Wiki-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)",
    "Referer": "https://bbs.mihoyo.com/",
}

_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*]+')

# Known Genshin talent book farming days (Mon/Thu/Sun, Tue/Fri/Sun, Wed/Sat/Sun)
GENSHIN_TALENT_DAYS: dict[str, str] = {
    # 蒙德 / 璃月 / 稻妻 / 须弥 / 枫丹 / 纳塔
    "自由": "周一 / 周四 / 周日",
    "繁荣": "周一 / 周四 / 周日",
    "浮世": "周一 / 周四 / 周日",
    "诤言": "周一 / 周四 / 周日",
    "公平": "周一 / 周四 / 周日",
    "角逐": "周一 / 周四 / 周日",
    "抗争": "周二 / 周五 / 周日",
    "勤劳": "周二 / 周五 / 周日",
    "风雅": "周二 / 周五 / 周日",
    "巧思": "周二 / 周五 / 周日",
    "正义": "周二 / 周五 / 周日",
    "焚燔": "周二 / 周五 / 周日",
    "诗文": "周三 / 周六 / 周日",
    "黄金": "周三 / 周六 / 周日",
    "天光": "周三 / 周六 / 周日",
    "笃行": "周三 / 周六 / 周日",
    "秩序": "周三 / 周六 / 周日",
    "纷争": "周三 / 周六 / 周日",
    # 挪德卡莱（6.x）
    "月光": "周一 / 周四 / 周日",
    "乐园": "周二 / 周五 / 周日",
    "浪迹": "周三 / 周六 / 周日",
    # 至冬（7.x）
    "慈爱": "周一 / 周四 / 周日",
    "坚忍": "周二 / 周五 / 周日",
    "荣光": "周三 / 周六 / 周日",
}


class _PlainTextHTMLParser(HTMLParser):
    """Lightweight HTML -> clean text/markdown converter."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip += 1
            return
        if self._skip:
            return
        if t in ("br", "p", "div", "tr", "h1", "h2", "h3", "h4"):
            self._parts.append("\n")
        elif t == "li":
            self._parts.append("\n- ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip = max(0, self._skip - 1)
            return
        if not self._skip and t in ("p", "div", "h1", "h2", "h3", "h4"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        out: list[str] = []
        for ln in lines:
            if not ln:
                continue
            out.append(ln)
        return "\n".join(out)


def html_to_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    parser = _PlainTextHTMLParser()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


def clean_wikitext_value(val: str) -> str:
    """Strip common MediaWiki markup ({{颜色|...|x}}, [[a|b]], HTML tags) to clean text."""
    if not val:
        return ""
    s = unescape(val)
    # Remove HTML comments
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    # Replace {{颜色|color|text}} or {{效果|text}} or {{注音|text|...}}
    for _ in range(3):
        s = re.sub(r"\{\{颜色\|[^|{}]+\|([^{}]+)\}\}", r"\1", s)
        s = re.sub(r"\{\{效果\|([^{}]+)\}\}", r"「\1」", s)
        s = re.sub(r"\{\{注音\|([^|{}]+)\|[^{}]+\}\}", r"\1", s)
        s = re.sub(r"\{\{圣遗物套装/获取途径\|[^|{}]+\|([^{}]+)\}\}", r"\1 ", s)
    # Replace wiki links [[target|label]] -> label, [[target]] -> target
    s = re.sub(r"\[\[[^|\[\]]+\|([^\[\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\[\]]+)\]\]", r"\1", s)
    # Strip remaining HTML tags via parser if present
    if "<" in s and ">" in s:
        s = html_to_text(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_template_block(wikitext: str, template_name: str) -> str | None:
    """Extract balanced {{template_name ...}} block from wikitext."""
    pattern = re.compile(r"\{\{\s*" + re.escape(template_name) + r"(?=\s|\||\})")
    m = pattern.search(wikitext)
    if not m:
        return None
    start = m.start()
    depth = 0
    i = start
    n = len(wikitext)
    while i < n - 1:
        pair = wikitext[i : i + 2]
        if pair == "{{":
            depth += 1
            i += 2
            continue
        if pair == "}}":
            depth -= 1
            i += 2
            if depth == 0:
                return wikitext[start:i]
            continue
        i += 1
    return None


def parse_template_fields(block: str) -> dict[str, str]:
    """Parse top-level |key=value pairs inside a {{...}} template block."""
    if not block or not block.startswith("{{") or not block.endswith("}}"):
        return {}
    inner = block[2:-2]
    # Split on top-level '|' (not inside nested {{...}} or [[...]])
    parts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch2 = inner[i : i + 2]
        if ch2 == "{{":
            brace_depth += 1
            buf.append(ch2)
            i += 2
            continue
        if ch2 == "}}":
            brace_depth = max(0, brace_depth - 1)
            buf.append(ch2)
            i += 2
            continue
        if ch2 == "[[":
            bracket_depth += 1
            buf.append(ch2)
            i += 2
            continue
        if ch2 == "]]":
            bracket_depth = max(0, bracket_depth - 1)
            buf.append(ch2)
            i += 2
            continue
        if inner[i] == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(inner[i])
        i += 1
    if buf:
        parts.append("".join(buf))

    fields: dict[str, str] = {}
    for part in parts[1:]:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        key = k.strip()
        if key:
            fields[key] = v.strip()
    return fields


def safe_filename(name: str) -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", name).strip(" .")
    return cleaned or "unnamed"


async def _get_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    retries: int = 4,
) -> dict[str, Any]:
    delay = 0.8
    for attempt in range(retries):
        resp = await client.get(url, params=params, headers=headers)
        if resp.status_code in (429, 500, 502, 503, 504, 567) and attempt < retries - 1:
            await asyncio.sleep(delay)
            delay *= 2
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"Failed to fetch {url}")


async def bwiki_list_embeddedin(client: httpx.AsyncClient, template: str) -> list[str]:
    titles: list[str] = []
    eicontinue: str | None = None
    while True:
        params: dict[str, str] = {
            "action": "query",
            "list": "embeddedin",
            "eititle": template,
            "einamespace": "0",
            "eilimit": "500",
            "format": "json",
        }
        if eicontinue:
            params["eicontinue"] = eicontinue
        data = await _get_json_with_retry(client, BWIKI_YS_API, params=params, headers=BWIKI_HEADERS)
        for item in data.get("query", {}).get("embeddedin", []):
            title = item.get("title", "")
            if title and "/" not in title:
                titles.append(title)
        eicontinue = data.get("continue", {}).get("eicontinue")
        if not eicontinue:
            break
    return sorted(set(titles))


async def bwiki_list_category(client: httpx.AsyncClient, category: str) -> list[str]:
    titles: list[str] = []
    cmcontinue: str | None = None
    while True:
        params: dict[str, str] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmnamespace": "0",
            "cmlimit": "500",
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = await _get_json_with_retry(client, BWIKI_YS_API, params=params, headers=BWIKI_HEADERS)
        for item in data.get("query", {}).get("categorymembers", []):
            title = item.get("title", "")
            if title and "/" not in title:
                titles.append(title)
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
    return sorted(set(titles))


async def bwiki_fetch_wikitexts_batch(
    client: httpx.AsyncClient, titles: list[str], batch_size: int = 25
) -> dict[str, str]:
    """Fetch raw wikitext for many pages in batched MediaWiki query calls."""
    result: dict[str, str] = {}
    for i in range(0, len(titles), batch_size):
        chunk = titles[i : i + batch_size]
        data = await _get_json_with_retry(
            client,
            BWIKI_YS_API,
            params={
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(chunk),
                "format": "json",
                "formatversion": "2",
            },
            headers=BWIKI_HEADERS,
        )
        for page in data.get("query", {}).get("pages", []):
            title = page.get("title")
            revs = page.get("revisions") or []
            if not title or not revs:
                continue
            slots = revs[0].get("slots") or {}
            content = slots.get("main", {}).get("content") or revs[0].get("content") or ""
            if content:
                result[title] = content
        await asyncio.sleep(0.25)
    return result


async def fetch_genshin_weapons(
    client: httpx.AsyncClient, out_dir: Path, sem: asyncio.Semaphore, limit: int | None
) -> int:
    _ = sem
    titles = await bwiki_list_embeddedin(client, "Template:武器图鉴")
    if limit:
        titles = titles[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    wikitexts = await bwiki_fetch_wikitexts_batch(client, titles)
    saved = 0

    for title in titles:
        wt = wikitexts.get(title, "")
        block = extract_template_block(wt, "武器图鉴")
        if not block:
            continue
        f = parse_template_fields(block)
        name = clean_wikitext_value(f.get("名称") or title)
        wtype = clean_wikitext_value(f.get("类型", ""))
        rarity = clean_wikitext_value(f.get("稀有度", ""))
        version = clean_wikitext_value(f.get("实装版本", ""))
        obtain = clean_wikitext_value(f.get("获取途径", ""))
        atk_90 = clean_wikitext_value(f.get("90突破前攻击力", ""))
        sub_stat = clean_wikitext_value(f.get("副属性", ""))
        sub_90 = clean_wikitext_value(f.get("90级副属性", ""))
        skill_name = clean_wikitext_value(f.get("技能名称", ""))
        skill_desc = clean_wikitext_value(f.get("技能介绍", ""))
        mat_w = clean_wikitext_value(f.get("突破武器材料序列", ""))
        mat_h = clean_wikitext_value(f.get("突破高级材料序列", ""))
        mat_n = clean_wikitext_value(f.get("突破普通材料序列", ""))

        if not name or (not skill_desc and not atk_90):
            continue

        lines = [
            "---",
            "game: genshin",
            "category: weapon",
            f"name: {name}",
            f"source: {BWIKI_YS_BASE}{quote(title)}",
            f"fetched_at: {today}",
            "---",
            "",
            f"# 原神武器图鉴：{name}",
            "",
            "## 基础信息",
        ]
        if rarity:
            lines.append(f"- **稀有度**：{rarity}星")
        if wtype:
            lines.append(f"- **武器类型**：{wtype}")
        if version:
            lines.append(f"- **实装版本**：{version}")
        if obtain:
            lines.append(f"- **获取途径**：{obtain}")
        if atk_90:
            lines.append(f"- **90级基础攻击力**：{atk_90}")
        if sub_stat and sub_90:
            lines.append(f"- **90级副属性**：{sub_stat} {sub_90}")
        if skill_name or skill_desc:
            lines.extend(["", f"## 武器特效：{skill_name}" if skill_name else "## 武器特效"])
            lines.append(skill_desc)
        mats = [m for m in (mat_w, mat_h, mat_n) if m]
        if mats:
            lines.extend(["", "## 突破材料"])
            if mat_w:
                lines.append(f"- **武器突破素材**：{mat_w}系列")
            if mat_h:
                lines.append(f"- **精英掉落素材**：{mat_h}系列")
            if mat_n:
                lines.append(f"- **普通掉落素材**：{mat_n}系列")

        (out_dir / f"{safe_filename(name)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved += 1

    print(f"[genshin/weapons] discovered={len(titles)}, saved={saved}")
    return saved


async def fetch_genshin_artifacts(
    client: httpx.AsyncClient, out_dir: Path, sem: asyncio.Semaphore, limit: int | None
) -> int:
    _ = sem
    titles = await bwiki_list_embeddedin(client, "Template:圣遗物套装")
    if limit:
        titles = titles[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    wikitexts = await bwiki_fetch_wikitexts_batch(client, titles)
    saved = 0

    for title in titles:
        wt = wikitexts.get(title, "")
        block = extract_template_block(wt, "圣遗物套装")
        if not block:
            continue
        f = parse_template_fields(block)
        name = clean_wikitext_value(f.get("名称") or title)
        min_r = clean_wikitext_value(f.get("最低稀有度", ""))
        max_r = clean_wikitext_value(f.get("最高稀有度", ""))
        version = clean_wikitext_value(f.get("实装版本", ""))
        eff2 = clean_wikitext_value(f.get("两件套效果", ""))
        eff4 = clean_wikitext_value(f.get("四件套效果", ""))
        eff1 = clean_wikitext_value(f.get("一件套效果", ""))
        obtain = clean_wikitext_value(f.get("获取途径") or f.get("获取方式", ""))
        if not (eff1 or eff2 or eff4):
            continue

        lines = [
            "---",
            "game: genshin",
            "category: artifact",
            f"name: {name}",
            f"source: {BWIKI_YS_BASE}{quote(title)}",
            f"fetched_at: {today}",
            "---",
            "",
            f"# 原神圣遗物图鉴：{name}",
            "",
            "## 基础信息",
        ]
        if min_r or max_r:
            rarity_str = f"{min_r}~{max_r}星" if min_r and max_r and min_r != max_r else f"{max_r or min_r}星"
            lines.append(f"- **稀有度**：{rarity_str}")
        if version:
            lines.append(f"- **实装版本**：{version}")
        if obtain:
            lines.append(f"- **获取途径**：{obtain}")
        lines.extend(["", "## 套装效果"])
        if eff1:
            lines.append(f"- **1件套**：{eff1}")
        if eff2:
            lines.append(f"- **2件套**：{eff2}")
        if eff4:
            lines.append(f"- **4件套**：{eff4}")

        (out_dir / f"{safe_filename(name)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved += 1

    print(f"[genshin/artifacts] discovered={len(titles)}, saved={saved}")
    return saved


async def fetch_genshin_materials(
    client: httpx.AsyncClient, out_dir: Path, sem: asyncio.Semaphore, limit: int | None
) -> int:
    _ = sem
    titles = await bwiki_list_category(client, "Category:角色")
    if limit:
        titles = titles[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    wikitexts = await bwiki_fetch_wikitexts_batch(client, titles)
    saved = 0

    for title in titles:
        wt = wikitexts.get(title, "")
        asc_block = extract_template_block(wt, "角色/突破简")
        tal_block = extract_template_block(wt, "角色/技能升级材料简")
        stat_block = extract_template_block(wt, "角色/属性数据")
        if not asc_block and not tal_block:
            continue

        asc = parse_template_fields(asc_block) if asc_block else {}
        tal = parse_template_fields(tal_block) if tal_block else {}
        stat = parse_template_fields(stat_block) if stat_block else {}

        specialty = clean_wikitext_value(asc.get("突破特产材料", ""))
        gem = clean_wikitext_value(asc.get("突破晶石材料序列", ""))
        boss = clean_wikitext_value(asc.get("突破BOSS材料", ""))
        mob = clean_wikitext_value(asc.get("突破普通材料序列", ""))

        book = clean_wikitext_value(tal.get("技能天赋材料序列", ""))
        weekly = clean_wikitext_value(tal.get("技能BOSS材料", ""))
        tal_mob = clean_wikitext_value(tal.get("技能普通材料序列", ""))

        if not any((specialty, boss, book, weekly)):
            continue

        hp90 = clean_wikitext_value(stat.get("90生命上限", ""))
        atk90 = clean_wikitext_value(stat.get("90攻击力", ""))
        def90 = clean_wikitext_value(stat.get("90防御力", ""))
        bonus_stat = clean_wikitext_value(stat.get("突破加成属性", ""))
        bonus_80 = clean_wikitext_value(stat.get("突破80", ""))

        lines = [
            "---",
            "game: genshin",
            "category: character_materials",
            f"character: {title}",
            f"source: {BWIKI_YS_BASE}{quote(title)}",
            f"fetched_at: {today}",
            "---",
            "",
            f"# 原神角色养成材料与90级属性：{title}",
        ]
        if any((hp90, atk90, def90, bonus_stat)):
            lines.extend(["", "## 90级基础属性"])
            if hp90:
                lines.append(f"- **基础生命值**：{hp90}")
            if atk90:
                lines.append(f"- **基础攻击力**：{atk90}")
            if def90:
                lines.append(f"- **基础防御力**：{def90}")
            if bonus_stat and bonus_80:
                lines.append(f"- **突破加成属性**：{bonus_stat} +{bonus_80}")

        lines.extend(["", "## 角色突破材料"])
        if gem:
            lines.append(f"- **元素晶石**：{gem}系列（碎屑/断片/块/玉）")
        if specialty:
            lines.append(f"- **区域特产**：{specialty}")
        if boss:
            lines.append(f"- **世界BOSS材料**：{boss}")
        if mob:
            lines.append(f"- **普通掉落材料**：{mob}系列")

        if any((book, weekly, tal_mob)):
            lines.extend(["", "## 天赋升级材料"])
            if book:
                day = GENSHIN_TALENT_DAYS.get(book)
                day_suffix = f"（开放日：{day}）" if day else ""
                lines.append(f"- **天赋培养素材**：「{book}」系列{day_suffix}")
            if weekly:
                lines.append(f"- **周本BOSS材料**：{weekly}")
            if tal_mob:
                lines.append(f"- **普通掉落材料**：{tal_mob}系列")

        (out_dir / f"{safe_filename(title)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        saved += 1

    print(f"[genshin/materials] discovered={len(titles)}, saved={saved}")
    return saved


# ---------------------------------------------------------------------------
# Honkai: Star Rail (Miyoushe SR Wiki static CDN JSON)
# ---------------------------------------------------------------------------


async def sr_list_channel(client: httpx.AsyncClient, channel_id: int) -> list[dict[str, Any]]:
    resp = await client.get(SR_LIST_API.format(channel_id=channel_id), headers=SR_HEADERS)
    resp.raise_for_status()
    lst = resp.json().get("data", {}).get("list") or []
    return lst[0].get("list") or [] if lst else []


async def sr_fetch_detail(
    client: httpx.AsyncClient, content_id: int, sem: asyncio.Semaphore
) -> dict[str, Any]:
    async with sem:
        resp = await client.get(SR_DETAIL_API.format(content_id=content_id), headers=SR_HEADERS)
    resp.raise_for_status()
    return resp.json().get("data", {}).get("content") or {}


def _extract_sr_data_blocks(content: dict[str, Any]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for tab in content.get("contents") or []:
        text = tab.get("text") or ""
        for m in re.finditer(r'data-data="([^"]+)"', text):
            try:
                decoded = json.loads(unquote(m.group(1)))
                if isinstance(decoded, list):
                    blocks.extend(b for b in decoded if isinstance(b, dict))
            except Exception:
                continue
    return blocks


async def fetch_hsr_lightcones(
    client: httpx.AsyncClient, out_dir: Path, sem: asyncio.Semaphore, limit: int | None
) -> int:
    items = await sr_list_channel(client, 19)
    if limit:
        items = items[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")

    async def process(item: dict[str, Any]) -> bool:
        cid = int(item["content_id"])
        title = str(item.get("title") or "").strip()
        try:
            content = await sr_fetch_detail(client, cid, sem)
        except Exception:
            return False
        blocks = _extract_sr_data_blocks(content)
        main_data: dict[str, Any] = {}
        value_data: dict[str, Any] = {}
        for blk in blocks:
            tk, pk = blk.get("tmplKey"), blk.get("partKey")
            if tk == "light" and pk == "main" and not main_data:
                main_data = blk.get("data") or {}
            elif tk == "light" and pk == "value" and not value_data:
                value_data = blk.get("data") or {}
        if not main_data:
            return False

        career = str(main_data.get("career") or "").strip()
        rate = str(main_data.get("rate") or "").strip()
        skill_text = html_to_text(str(main_data.get("skill") or ""))
        mats = value_data.get("material") or []
        max_row = mats[-1] if isinstance(mats, list) and mats else {}

        lines = [
            "---",
            "game: hsr",
            "category: lightcone",
            f"name: {title}",
            f"source: {SR_PAGE_URL.format(content_id=cid)}",
            f"fetched_at: {today}",
            "---",
            "",
            f"# 崩坏：星穹铁道光锥图鉴：{title}",
            "",
            "## 基础信息",
        ]
        if rate:
            lines.append(f"- **稀有度**：{rate}")
        if career:
            lines.append(f"- **命途**：{career}")
        if isinstance(max_row, dict) and max_row.get("name"):
            lines.append(
                f"- **{max_row.get('name')}满级属性**："
                f"生命值 {max_row.get('life', '-')} / 攻击力 {max_row.get('attack', '-')} / 防御力 {max_row.get('defense', '-')}"
            )
        if skill_text:
            lines.extend(["", "## 光锥技能（叠影1~5阶）", skill_text])

        (out_dir / f"{safe_filename(title)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    results = await asyncio.gather(*(process(it) for it in items))
    saved = sum(1 for r in results if r)
    print(f"[hsr/lightcones] discovered={len(items)}, saved={saved}")
    return saved


async def fetch_hsr_relics(
    client: httpx.AsyncClient, out_dir: Path, sem: asyncio.Semaphore, limit: int | None
) -> int:
    items = await sr_list_channel(client, 30)
    if limit:
        items = items[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")

    async def process(item: dict[str, Any]) -> bool:
        cid = int(item["content_id"])
        title = str(item.get("title") or "").strip()
        try:
            content = await sr_fetch_detail(client, cid, sem)
        except Exception:
            return False
        blocks = _extract_sr_data_blocks(content)
        main_data: dict[str, Any] = {}
        for blk in blocks:
            if blk.get("tmplKey") == "heritage" and blk.get("partKey") == "main":
                main_data = blk.get("data") or {}
                break
        if not main_data:
            return False

        obtain = html_to_text(str(main_data.get("desc") or ""))
        effect = html_to_text(str(main_data.get("story") or ""))
        if not effect:
            return False

        # Parse tag kind from ext (隧洞遗器 vs 位面饰品)
        kind = ""
        try:
            ext_obj = json.loads(item.get("ext") or "{}")
            ft = json.loads(ext_obj.get("c_30", {}).get("filter", {}).get("text", "[]"))
            for t in ft:
                if str(t).startswith("套装种类/"):
                    kind = str(t).split("/", 1)[1]
                    break
        except Exception:
            pass

        lines = [
            "---",
            "game: hsr",
            "category: relic",
            f"name: {title}",
            f"source: {SR_PAGE_URL.format(content_id=cid)}",
            f"fetched_at: {today}",
            "---",
            "",
            f"# 崩坏：星穹铁道遗器图鉴：{title}",
            "",
            "## 基础信息",
        ]
        if kind:
            lines.append(f"- **套装种类**：{kind}")
        if obtain:
            lines.append(f"- **获取途径**：{obtain}")
        lines.extend(["", "## 套装效果", effect])

        (out_dir / f"{safe_filename(title)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    results = await asyncio.gather(*(process(it) for it in items))
    saved = sum(1 for r in results if r)
    print(f"[hsr/relics] discovered={len(items)}, saved={saved}")
    return saved


async def fetch_hsr_materials(
    client: httpx.AsyncClient, out_dir: Path, sem: asyncio.Semaphore, limit: int | None
) -> int:
    items = await sr_list_channel(client, 18)
    if limit:
        items = items[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    today = datetime.now(UTC).strftime("%Y-%m-%d")

    async def process(item: dict[str, Any]) -> bool:
        cid = int(item["content_id"])
        title = str(item.get("title") or "").strip()
        try:
            content = await sr_fetch_detail(client, cid, sem)
        except Exception:
            return False

        rpg_raw = content.get("rpg_new_tmp_content")
        if isinstance(rpg_raw, str):
            try:
                rpg = json.loads(rpg_raw)
            except Exception:
                return False
        elif isinstance(rpg_raw, dict):
            rpg = rpg_raw
        else:
            return False

        asc_module = next((m for m in rpg.get("modules", []) if m.get("name") == "角色晋阶"), None)
        if not asc_module:
            return False

        asc_mats: dict[str, int] = {}
        trace_mats: dict[str, int] = {}
        max_stats: list[str] = []

        for comp in asc_module.get("components") or []:
            raw_data = comp.get("data")
            if isinstance(raw_data, str):
                try:
                    data = json.loads(raw_data)
                except Exception:
                    continue
            elif isinstance(raw_data, dict):
                data = raw_data
            else:
                continue

            entries = data.get("list") or []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                tab_name = str(entry.get("tabName") or "")
                mats = entry.get("materials") or []
                target_dict = trace_mats if "行迹" in tab_name else asc_mats
                for mat in mats:
                    if not isinstance(mat, dict):
                        continue
                    mname = str(mat.get("title") or "").strip()
                    amt_str = str(mat.get("amount") or "0").replace(",", "").strip()
                    try:
                        amt = int(amt_str)
                    except ValueError:
                        amt = 0
                    if mname and amt > 0:
                        target_dict[mname] = max(target_dict.get(mname, 0), amt)

                if "80级" in tab_name:
                    for attr in entry.get("attributes") or entry.get("attrs") or []:
                        if isinstance(attr, dict):
                            k = str(attr.get("key") or attr.get("name") or "").strip()
                            v = str(attr.get("value") or "").strip()
                            if k and v:
                                max_stats.append(f"{k} {v}")

        if not asc_mats and not trace_mats:
            return False

        lines = [
            "---",
            "game: hsr",
            "category: character_materials",
            f"character: {title}",
            f"source: {SR_PAGE_URL.format(content_id=cid)}",
            f"fetched_at: {today}",
            "---",
            "",
            f"# 崩坏：星穹铁道角色养成材料：{title}",
        ]
        if max_stats:
            lines.extend(["", "## 80级满级属性", "- " + " / ".join(max_stats)])
        if asc_mats:
            lines.extend(["", "## 角色晋阶所需材料（总计）"])
            for k, v in asc_mats.items():
                lines.append(f"- {k} × {v}")
        if trace_mats:
            lines.extend(["", "## 行迹升级所需材料（总计）"])
            for k, v in trace_mats.items():
                lines.append(f"- {k} × {v}")

        (out_dir / f"{safe_filename(title)}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return True

    results = await asyncio.gather(*(process(it) for it in items))
    saved = sum(1 for r in results if r)
    print(f"[hsr/materials] discovered={len(items)}, saved={saved}")
    return saved


async def main_async(args: argparse.Namespace) -> int:
    out_root = Path(args.out)
    sem = asyncio.Semaphore(args.concurrency)
    summary: dict[str, int] = {}

    async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
        if args.target in ("all", "genshin"):
            summary["genshin_materials"] = await fetch_genshin_materials(
                client, out_root / "genshin_materials", sem, args.limit
            )
            summary["genshin_weapons"] = await fetch_genshin_weapons(
                client, out_root / "genshin_weapons", sem, args.limit
            )
            summary["genshin_artifacts"] = await fetch_genshin_artifacts(
                client, out_root / "genshin_artifacts", sem, args.limit
            )
        if args.target in ("all", "hsr"):
            summary["hsr_materials"] = await fetch_hsr_materials(
                client, out_root / "hsr_materials", sem, args.limit
            )
            summary["hsr_lightcones"] = await fetch_hsr_lightcones(
                client, out_root / "hsr_lightcones", sem, args.limit
            )
            summary["hsr_relics"] = await fetch_hsr_relics(
                client, out_root / "hsr_relics", sem, args.limit
            )

    manifest_path = out_root / "encyclopedia_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "fetched_at": datetime.now(UTC).isoformat(),
                "target": args.target,
                "counts": summary,
                "total": sum(summary.values()),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nDone! Total encyclopedia docs saved: {sum(summary.values())} -> {manifest_path}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch Genshin & HSR encyclopedia and materials.")
    parser.add_argument("--target", choices=("all", "genshin", "hsr"), default="all")
    parser.add_argument("--out", default="data/kb")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Limit items per category for testing")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async(parse_args(sys.argv[1:]))))
