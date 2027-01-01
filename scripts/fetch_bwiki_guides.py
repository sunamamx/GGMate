"""Fetch and clean Genshin Impact & Honkai: Star Rail character guides from BWIKI.

Usage:
    python scripts/fetch_bwiki_guides.py --game all --out data/kb
    python scripts/fetch_bwiki_guides.py --game ys --limit 5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

USER_AGENT = "GGMate-Wiki-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)"

GAME_CONFIG: dict[str, dict[str, str]] = {
    "ys": {
        "dir_name": "genshin",
        "game_label": "原神",
        "api_url": "https://wiki.biligame.com/ys/api.php",
        "wiki_base": "https://wiki.biligame.com/ys/",
    },
    "sr": {
        "dir_name": "hsr",
        "game_label": "崩坏：星穹铁道",
        "api_url": "https://wiki.biligame.com/sr/api.php",
        "wiki_base": "https://wiki.biligame.com/sr/",
    },
}

_VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source"}
)
_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg"})
_SKIP_CLASS_TOKENS = (
    "mw-editsection",
    "navbox",
    "breadcrumb",
    "toc",
    "tubiao-yiqi-moren-1",
    "guide-tubiao-yiqi-moren-1",
    "bwiki-popup",
)
_CUTOFF_HTML_MARKERS = (
    'id="角色攻略导航"',
    'id="攻略导航"',
    'id="WIKI底部导航"',
    'class="navbox',
)
_FOOTER_TEXT_MARKERS = (
    "如果这篇攻略的内容对您的",
    "编写页面的诸多",
    "## 角色攻略导航",
    "## 攻略导航",
)
_VERSION_RE = re.compile(r"最后更新时间[为是]?([0-9]+\.[0-9]+版本|\d{4}/\d{2}/\d{2})")
_DATE_TIMER_RE = re.compile(r"MediaWiki:Timer\d*(\d{4}/\d{2}/\d{2})")
_NUMERIC_CELL_RE = re.compile(r"^[\d.,%+\-*/×÷~～秒层点次/()（）\s]+$")
_UPLOAD_PLACEHOLDER_RE = re.compile(r"^请上传文件『.*?』.*$")
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*]+')


@dataclass
class GuideRecord:
    game: str
    character: str
    title: str
    source_url: str
    file_path: str
    updated_hint: str
    char_count: int
    line_count: int


class BwikiGuideCleaner(HTMLParser):
    """Convert BWIKI rendered guide HTML into clean, RAG-friendly Markdown."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: list[str] = []
        self._skip_depth = 0
        self._in_cell = False
        self._cell_buf: list[str] = []
        self._row_cells: list[str] = []
        self._in_heading = False

    def _should_skip(self, tag: str, attrs_map: dict[str, str]) -> bool:
        if tag in _SKIP_TAGS:
            return True
        cls = attrs_map.get("class", "")
        if any(token in cls for token in _SKIP_CLASS_TOKENS):
            return True
        # Skip hover tooltip popup bodies (e.g. <span style="display:none;..." data-size="500">)
        # while keeping collapsible build-tab <div> panels intact.
        style = attrs_map.get("style", "").replace(" ", "").lower()
        return "display:none" in style and (
            "data-size" in attrs_map or tag == "span" or "popup" in cls
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_map = {k.lower(): (v or "") for k, v in attrs}

        if self._skip_depth > 0:
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
            return

        if self._should_skip(tag, attrs_map):
            if tag not in _VOID_TAGS:
                self._skip_depth = 1
            return

        if tag in {"h2", "h3", "h4"}:
            level = int(tag[1])
            self._in_heading = True
            self._out.append("\n\n" + "#" * level + " ")
        elif tag == "br":
            self._append("\n" if not self._in_cell else "；")
        elif tag == "li":
            self._append("\n- ")
        elif tag == "p":
            self._append("\n")
        elif tag == "tr":
            self._row_cells = []
        elif tag in {"td", "th"}:
            self._in_cell = True
            self._cell_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _VOID_TAGS:
            return
        if self._skip_depth > 0:
            self._skip_depth -= 1
            return

        if tag in {"h2", "h3", "h4"}:
            self._in_heading = False
            self._out.append("\n")
        elif tag in {"td", "th"}:
            self._in_cell = False
            raw_cell = "".join(self._cell_buf).replace("\xa0", " ")
            cell_text = re.sub(r"\s+", " ", raw_cell).strip(" ；;")
            if cell_text:
                self._row_cells.append(cell_text)
        elif tag == "tr":
            if self._row_cells and not _is_multiplier_spam_row(self._row_cells):
                self._out.append("\n| " + " | ".join(self._row_cells) + " |")
            self._row_cells = []

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._append(data)

    def _append(self, text: str) -> None:
        if self._in_cell:
            self._cell_buf.append(text)
        else:
            self._out.append(text)

    def render(self) -> str:
        text = "".join(self._out).replace("\xa0", " ")
        # Drop boilerplate before the first H2 section heading.
        first_h2 = re.search(r"^##\s+", text, re.MULTILINE)
        if first_h2:
            text = text[first_h2.start() :]
        # Drop footer callouts / nav sections.
        for marker in _FOOTER_TEXT_MARKERS:
            idx = text.find(marker)
            if idx != -1:
                text = text[:idx]
        # Clean stray empty lines, trailing spaces, and duplicate separators.
        lines: list[str] = []
        for raw_line in text.splitlines():
            line = re.sub(r"[ \t]{2,}", " ", raw_line).strip()
            if line in {"-", "| |", "·", "折叠", "展开"}:
                continue
            if _UPLOAD_PLACEHOLDER_RE.match(line):
                continue
            lines.append(line)
        cleaned = "\n".join(lines)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip()


def _is_multiplier_spam_row(cells: list[str]) -> bool:
    """Filter out giant LV1..LV15 numeric multiplier table rows that bloat RAG chunks."""
    joined = " ".join(cells)
    if "LV1" in joined and "LV2" in joined and "LV5" in joined:
        return True
    if len(cells) >= 8:
        numeric_count = sum(1 for c in cells[1:] if _NUMERIC_CELL_RE.match(c))
        if numeric_count >= len(cells) - 2:
            return True
    if len(cells) >= 10:
        digit_cells = sum(1 for c in cells[1:] if re.search(r"\d", c))
        if digit_cells >= int((len(cells) - 1) * 0.7):
            return True
    return False


def is_stub_guide(body: str) -> bool:
    """Detect unfilled BWIKI skeleton guide templates."""
    if len(body) < 800:
        return True
    return body.count("[[|]]") >= 2 or body.count("文件:.png") >= 2


def extract_updated_hint(raw_html: str) -> str:
    """Extract version or date hint from the BWIKI header banner if present."""
    snippet = raw_html[:6000]
    m = _VERSION_RE.search(snippet)
    if m:
        return m.group(1)
    m2 = _DATE_TIMER_RE.search(snippet)
    if m2:
        return m2.group(1)
    return ""


def clean_bwiki_html(
    raw_html: str,
    *,
    game_code: str,
    character: str,
    source_url: str,
) -> tuple[str, str]:
    """Clean raw BWIKI HTML into structured Markdown with YAML frontmatter."""
    updated_hint = extract_updated_hint(raw_html)
    trimmed = raw_html
    for marker in _CUTOFF_HTML_MARKERS:
        idx = trimmed.find(marker)
        if idx != -1:
            trimmed = trimmed[:idx]

    cleaner = BwikiGuideCleaner()
    cleaner.feed(trimmed)
    body = cleaner.render()
    if not body or is_stub_guide(body):
        return "", updated_hint

    game_label = GAME_CONFIG[game_code]["game_label"]
    fetched_date = datetime.now(UTC).strftime("%Y-%m-%d")
    frontmatter = [
        "---",
        f"game: {GAME_CONFIG[game_code]['dir_name']}",
        f"game_label: {game_label}",
        f"character: {character}",
        f"source: {source_url}",
        f"updated_hint: {updated_hint or 'unknown'}",
        f"fetched_at: {fetched_date}",
        "---",
        "",
        f"# {game_label}角色攻略：{character}",
        "",
    ]
    return "\n".join(frontmatter) + body + "\n", updated_hint


async def _api_get(
    client: httpx.AsyncClient,
    api_url: str,
    params: dict[str, Any],
    retries: int = 3,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = await client.get(api_url, params=params)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                await asyncio.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"BWIKI API request failed after {retries} retries: {last_exc}")


async def list_category_members(
    client: httpx.AsyncClient, api_url: str, category: str
) -> list[str]:
    titles: list[str] = []
    cmcontinue: str | None = None
    while True:
        params: dict[str, Any] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "page",
            "cmlimit": 500,
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = await _api_get(client, api_url, params)
        members = data.get("query", {}).get("categorymembers", [])
        titles.extend(m["title"] for m in members if "title" in m)
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
    return titles


async def discover_guide_pages(client: httpx.AsyncClient, game_code: str) -> list[tuple[str, str]]:
    """Return sorted `(character_name, wiki_page_title)` pairs that have a `/攻略` page."""
    api_url = GAME_CONFIG[game_code]["api_url"]
    chars = await list_category_members(client, api_url, "Category:角色")

    candidate_pages: set[str] = {f"{c}/攻略" for c in chars if "/" not in c}
    if game_code == "sr":
        direct_guides = await list_category_members(client, api_url, "Category:角色攻略")
        for t in direct_guides:
            if t.endswith("/攻略"):
                candidate_pages.add(t)

    # Batch-check existence (50 titles per MediaWiki API call)
    existing: dict[str, str] = {}
    sorted_candidates = sorted(candidate_pages)
    for i in range(0, len(sorted_candidates), 50):
        batch = sorted_candidates[i : i + 50]
        data = await _api_get(
            client,
            api_url,
            {
                "action": "query",
                "titles": "|".join(batch),
                "format": "json",
            },
        )
        pages = data.get("query", {}).get("pages", {})
        for pid, pinfo in pages.items():
            if int(pid) > 0 and not pinfo.get("missing"):
                page_title = str(pinfo.get("title", ""))
                if page_title.endswith("/攻略"):
                    char_name = page_title[: -len("/攻略")].strip()
                    if char_name:
                        existing[char_name] = page_title

    return sorted(existing.items(), key=lambda x: x[0])


def safe_filename(name: str) -> str:
    return _INVALID_FILENAME_RE.sub("_", name).strip() + ".md"


async def fetch_and_save_game(
    client: httpx.AsyncClient,
    game_code: str,
    out_root: Path,
    *,
    limit: int | None = None,
    concurrency: int = 4,
    delay: float = 0.15,
    force: bool = False,
) -> tuple[list[GuideRecord], list[str]]:
    cfg = GAME_CONFIG[game_code]
    out_dir = out_root / cfg["dir_name"]
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = await discover_guide_pages(client, game_code)
    if limit is not None and limit > 0:
        pairs = pairs[:limit]

    print(f"[{game_code}] Discovered {len(pairs)} guide pages -> {out_dir}")

    sem = asyncio.Semaphore(concurrency)
    records: list[GuideRecord] = []
    skipped: list[str] = []

    async def _worker(character: str, page_title: str) -> None:
        out_path = out_dir / safe_filename(character)
        source_url = cfg["wiki_base"] + quote(page_title, safe="/")
        if out_path.exists() and not force:
            text = out_path.read_text(encoding="utf-8")
            records.append(
                GuideRecord(
                    game=cfg["dir_name"],
                    character=character,
                    title=f"{cfg['game_label']}角色攻略：{character}",
                    source_url=source_url,
                    file_path=str(out_path.as_posix()),
                    updated_hint="cached",
                    char_count=len(text),
                    line_count=len(text.splitlines()),
                )
            )
            return

        async with sem:
            try:
                data = await _api_get(
                    client,
                    cfg["api_url"],
                    {
                        "action": "parse",
                        "page": page_title,
                        "prop": "text",
                        "disableeditsection": "true",
                        "disabletoc": "true",
                        "format": "json",
                    },
                )
                raw_html = data.get("parse", {}).get("text", {}).get("*", "")
                md, updated_hint = clean_bwiki_html(
                    raw_html,
                    game_code=game_code,
                    character=character,
                    source_url=source_url,
                )
                if len(md) < 200:
                    skipped.append(f"{game_code}:{page_title} (stub or empty)")
                    if out_path.exists():
                        out_path.unlink()
                    return
                out_path.write_text(md, encoding="utf-8")
                records.append(
                    GuideRecord(
                        game=cfg["dir_name"],
                        character=character,
                        title=f"{cfg['game_label']}角色攻略：{character}",
                        source_url=source_url,
                        file_path=str(out_path.as_posix()),
                        updated_hint=updated_hint or "unknown",
                        char_count=len(md),
                        line_count=len(md.splitlines()),
                    )
                )
            except Exception as exc:
                skipped.append(f"{game_code}:{page_title} ({exc})")
            finally:
                if delay > 0:
                    await asyncio.sleep(delay)

    await asyncio.gather(*(_worker(c, p) for c, p in pairs))
    records.sort(key=lambda r: r.character)
    return records, skipped


async def run_cli(args: argparse.Namespace) -> int:
    games = ["ys", "sr"] if args.game == "all" else [args.game]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    all_records: list[GuideRecord] = []
    all_skipped: list[str] = []

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(25.0),
        follow_redirects=True,
    ) as client:
        for game_code in games:
            recs, skips = await fetch_and_save_game(
                client,
                game_code,
                out_root,
                limit=args.limit,
                concurrency=args.concurrency,
                delay=args.delay,
                force=args.force,
            )
            all_records.extend(recs)
            all_skipped.extend(skips)
            print(
                f"[{game_code}] Saved {len(recs)} guides, skipped {len(skips)}."
            )

    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "total_guides": len(all_records),
        "skipped_count": len(all_skipped),
        "skipped": all_skipped,
        "guides": [asdict(r) for r in all_records],
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Manifest written to {manifest_path} (total={len(all_records)})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and clean Genshin/HSR character guides from BWIKI."
    )
    parser.add_argument(
        "--game",
        choices=["ys", "sr", "all"],
        default="all",
        help="Target game: ys (Genshin), sr (HSR), or all (default: all)",
    )
    parser.add_argument(
        "--out",
        default="data/kb",
        help="Output directory for cleaned Markdown guides (default: data/kb)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max guides per game (useful for quick smoke tests)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Max concurrent HTTP requests (default: 4)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.15,
        help="Polite delay in seconds per request (default: 0.15)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch and overwrite existing Markdown files",
    )
    args = parser.parse_args()
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
