"""Fetch Genshin Impact combat & game mechanics from open-source GitHub repositories
(KQM Theorycrafting Library & gcsim mechanics docs) into Markdown files for `scripts/ingest_kb.py`.

Sources (zero-auth GitHub tree listing + raw.githubusercontent.com text fetch):
- KQM TCL (`https://github.com/KQM-git/TCL`):
  - `docs/combat-mechanics/`, `docs/general-mechanics/`, `docs/characters/`,
    `docs/equipment/`, `docs/enemy-data/`, `docs/resources/`, `docs/theorycrafting.md`
  - Optional: `docs/evidence/` via `--include-evidence`
- gcsim docs (`https://github.com/genshinsim/gcsim`):
  - `ui/packages/docs/docs/mechanics/*.md`

Output: `data/kb/genshin_mechanics/` (`game: genshin`, `category: mechanics`).

Usage:
    python scripts/fetch_genshin_mechanics.py --target all --out data/kb
    python scripts/fetch_genshin_mechanics.py --target kqm --limit 20
    python scripts/fetch_genshin_mechanics.py --target gcsim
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
from urllib.parse import quote, urlparse

import httpx

KQM_REPO = "KQM-git/TCL"
KQM_BRANCHES = ("master", "main")
KQM_WEB_BASE = "https://library.keqingmains.com"

KQM_GUIDES_SITEMAPS: tuple[tuple[str, str], ...] = (
    ("https://keqingmains.com/wp-sitemap-posts-quick-guides-1.xml", "kqm_quick_guide"),
    ("https://keqingmains.com/wp-sitemap-posts-post-1.xml", "kqm_extended_guide"),
    ("https://keqingmains.com/wp-sitemap-posts-misc-1.xml", "kqm_misc_guide"),
)
_KQM_GUIDE_SKIP_SLUGS: frozenset[str] = frozenset({"guide-skeleton", "sample-page"})

GCSIM_REPO = "genshinsim/gcsim"
GCSIM_MECHANICS_PATH = "ui/packages/docs/docs/mechanics"
GCSIM_WEB_BASE = "https://docs.gcsim.app/mechanics"

GITHUB_API = "https://api.github.com"
GITHUB_RAW = "https://raw.githubusercontent.com"

DEFAULT_HEADERS = {
    "User-Agent": "GGMate-Mechanics-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)",
}

# Core KQM TCL sections under docs/ (evidence/ excluded by default to keep retrieval high-signal)
KQM_DEFAULT_SECTIONS: frozenset[str] = frozenset(
    {
        "combat-mechanics",
        "general-mechanics",
        "characters",
        "equipment",
        "enemy-data",
        "resources",
    }
)

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
_MDX_IMPORT_RE = re.compile(r"^\s*(?:import|export)\s+.*$", re.MULTILINE)
_TAB_ITEM_TAG_RE = re.compile(r"<TabItem\b([^>]*)>", re.IGNORECASE)
_ATTR_LABEL_RE = re.compile(r"""\blabel=["']([^"']+)["']""", re.IGNORECASE)
_ATTR_VALUE_RE = re.compile(r"""\bvalue=["']([^"']+)["']""", re.IGNORECASE)
_SUMMARY_RE = re.compile(r"<summary[^>]*>(.*?)</summary>", re.IGNORECASE | re.DOTALL)
_ADMONITION_OPEN_RE = re.compile(
    r"^:::(note|tip|info|caution|warning|danger)(?:\s+(.*))?$",
    re.IGNORECASE | re.MULTILINE,
)
_ADMONITION_CLOSE_RE = re.compile(r"^:::\s*$", re.MULTILINE)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_SELF_CLOSING_JSX_RE = re.compile(r"<[A-Za-z][A-Za-z0-9._-]*\b[^>]*/>")
_OPEN_CLOSE_JSX_RE = re.compile(
    r"</?(?:Tabs|TabItem|details|div|span|Card|CharLink|Button|a|sup|sub|small|center|figure|figcaption)\b[^>]*>",
    re.IGNORECASE,
)
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def safe_slug(name: str, fallback: str = "doc") -> str:
    cleaned = _INVALID_FILENAME_RE.sub("_", name.strip()).strip(" ._")
    return cleaned[:90] or fallback


def parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, _, v = s.partition(":")
        key = k.strip()
        val = v.strip().strip("\"'")
        if key and val:
            meta[key] = val
    return meta, raw[match.end() :].lstrip("\r\n")


def clean_docusaurus_markdown(raw: str) -> tuple[str, str]:
    """Clean Docusaurus/MDX syntax into plain Markdown and return `(title, body)`."""
    meta, body = parse_frontmatter(raw)
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    body = _HTML_COMMENT_RE.sub("", body)
    body = _MDX_IMPORT_RE.sub("", body)
    body = _MD_IMAGE_RE.sub("", body)

    # Convert <TabItem label="X"> (falling back to value="X") and <summary>X</summary> into subheadings
    def _tab_item_sub(m: re.Match[str]) -> str:
        attrs = m.group(1)
        lbl = _ATTR_LABEL_RE.search(attrs) or _ATTR_VALUE_RE.search(attrs)
        return f"\n### {lbl.group(1).strip()}\n" if lbl else ""

    body = _TAB_ITEM_TAG_RE.sub(_tab_item_sub, body)
    body = _SUMMARY_RE.sub(lambda m: f"\n### {m.group(1).strip()}\n", body)

    # Convert Docusaurus admonitions (:::note Title ... :::) into readable headers
    def _admonition_sub(m: re.Match[str]) -> str:
        kind = m.group(1).upper()
        label = (m.group(2) or "").strip()
        return f"\n**[{kind}] {label}**\n" if label else f"\n**[{kind}]**\n"

    body = _ADMONITION_OPEN_RE.sub(_admonition_sub, body)
    body = _ADMONITION_CLOSE_RE.sub("", body)

    # Strip remaining JSX / layout wrapper tags while keeping inner text
    body = _SELF_CLOSING_JSX_RE.sub("", body)
    body = _OPEN_CLOSE_JSX_RE.sub("", body)

    # Remove bare <br> tags
    body = re.sub(r"<br\s*/?>", "\n", body, flags=re.IGNORECASE)

    lines = [ln.rstrip() for ln in body.splitlines()]
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Determine title from frontmatter or first H1 heading
    title = meta.get("title") or meta.get("sidebar_label") or ""
    if not title:
        for ln in cleaned.splitlines():
            if ln.startswith("# "):
                title = ln[2:].strip()
                break
    return title.strip(), cleaned


def build_frontmatter(fields: dict[str, str]) -> str:
    lines = ["---"]
    for k, v in fields.items():
        if not v:
            continue
        escaped = str(v).replace("\n", " ").replace('"', "'").strip()
        lines.append(f'{k}: "{escaped}"')
    lines.append("---")
    return "\n".join(lines)


def filter_kqm_tree_paths(
    tree_paths: list[str],
    *,
    include_evidence: bool = False,
) -> list[tuple[str, str]]:
    """Filter KQM TCL repo paths to `(section, rel_path_under_docs)` pairs."""
    allowed_sections = set(KQM_DEFAULT_SECTIONS)
    if include_evidence:
        allowed_sections.add("evidence")

    selected: list[tuple[str, str]] = []
    for path in sorted(tree_paths):
        if not path.startswith("docs/") or not (path.endswith(".md") or path.endswith(".mdx")):
            continue
        sub_rel = path.removeprefix("docs/")
        sub_parts = sub_rel.split("/")
        if len(sub_parts) == 1:
            if sub_parts[0].lower() == "readme.md":
                continue
            selected.append(("general", sub_rel))
        else:
            section = sub_parts[0]
            if section in allowed_sections:
                selected.append((section, sub_rel))
    return selected


async def _fetch_text(client: httpx.AsyncClient, url: str) -> str | None:
    for attempt in range(3):
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                return resp.text
        except httpx.HTTPError:
            pass
        await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def _fetch_json(client: httpx.AsyncClient, url: str) -> Any:
    for attempt in range(3):
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                return resp.json()
        except (httpx.HTTPError, ValueError):
            pass
        await asyncio.sleep(0.5 * (attempt + 1))
    return None


async def fetch_kqm_tcl(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    include_evidence: bool = False,
    limit: int | None = None,
    skip_existing: bool = False,
    min_chars: int = 120,
) -> tuple[int, int, int]:
    """Fetch KQM TCL Markdown docs via GitHub tree API + raw.githubusercontent.com."""
    branch = ""
    tree_items: list[dict[str, Any]] = []
    for cand_branch in KQM_BRANCHES:
        data = await _fetch_json(
            client,
            f"{GITHUB_API}/repos/{KQM_REPO}/git/trees/{cand_branch}?recursive=1",
        )
        if isinstance(data, dict) and isinstance(data.get("tree"), list):
            branch = cand_branch
            tree_items = data["tree"]
            break
    if not tree_items:
        return 0, 0, 1

    paths = [str(it.get("path") or "") for it in tree_items if it.get("type") == "blob"]
    selected = filter_kqm_tree_paths(paths, include_evidence=include_evidence)
    if limit is not None:
        selected = selected[:limit]

    target_dir = out_dir / "genshin_mechanics" / "kqm_tcl"
    target_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    saved = 0
    skipped = 0
    failed = 0

    async def _one(section: str, sub_rel: str) -> None:
        nonlocal saved, skipped, failed
        sub_parts = sub_rel.split("/")
        stem_parts = [safe_slug(p) for p in sub_parts[:-1]]
        file_stem = safe_slug(Path(sub_parts[-1]).stem)
        out_subdir = target_dir / safe_slug(section)
        out_subdir.mkdir(parents=True, exist_ok=True)
        flat_name = "_".join(stem_parts[1:] + [file_stem]) if len(stem_parts) > 1 else file_stem
        out_path = out_subdir / f"{flat_name}.md"

        if skip_existing and out_path.exists():
            saved += 1
            return

        raw_url = f"{GITHUB_RAW}/{KQM_REPO}/{branch}/docs/{quote(sub_rel, safe='/')}"
        async with sem:
            raw_text = await _fetch_text(client, raw_url)
        if raw_text is None:
            failed += 1
            return

        title, body = clean_docusaurus_markdown(raw_text)
        if len(body) < min_chars:
            skipped += 1
            return

        if not title:
            title = Path(sub_parts[-1]).stem.replace("-", " ").replace("_", " ").title()

        url_path = sub_rel.removesuffix(".mdx").removesuffix(".md")
        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "mechanics",
                "doc_subtype": "kqm_tcl",
                "section": section,
                "entity_name": title,
                "source": f"{KQM_WEB_BASE}/{url_path}",
                "fetched_at": fetched_at,
            }
        )
        heading = "" if body.startswith("# ") else f"# {title}\n\n"
        out_path.write_text(f"{fm}\n\n{heading}{body}\n", encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(sec, rel) for sec, rel in selected))
    return saved, skipped, failed


async def fetch_gcsim_mechanics(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    skip_existing: bool = False,
    min_chars: int = 120,
) -> tuple[int, int, int]:
    """Fetch gcsim `mechanics/` Markdown docs via GitHub contents API + raw download."""
    entries = await _fetch_json(
        client,
        f"{GITHUB_API}/repos/{GCSIM_REPO}/contents/{GCSIM_MECHANICS_PATH}",
    )
    if not isinstance(entries, list):
        return 0, 0, 1

    md_entries = [
        e
        for e in entries
        if isinstance(e, dict)
        and e.get("type") == "file"
        and str(e.get("name") or "").endswith((".md", ".mdx"))
        and e.get("download_url")
    ]
    md_entries.sort(key=lambda e: str(e.get("name") or ""))
    if limit is not None:
        md_entries = md_entries[:limit]

    target_dir = out_dir / "genshin_mechanics" / "gcsim"
    target_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    saved = 0
    skipped = 0
    failed = 0

    async def _one(entry: dict[str, Any]) -> None:
        nonlocal saved, skipped, failed
        name = str(entry["name"])
        dl_url = str(entry["download_url"])
        file_stem = safe_slug(Path(name).stem)
        out_path = target_dir / f"{file_stem}.md"

        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            raw_text = await _fetch_text(client, dl_url)
        if raw_text is None:
            failed += 1
            return

        title, body = clean_docusaurus_markdown(raw_text)
        if len(body) < min_chars:
            skipped += 1
            return

        if not title:
            title = Path(name).stem.replace("-", " ").replace("_", " ").title()

        url_slug = name.removesuffix(".mdx").removesuffix(".md")
        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "mechanics",
                "doc_subtype": "gcsim_mechanics",
                "section": "mechanics",
                "entity_name": title,
                "source": f"{GCSIM_WEB_BASE}/{url_slug}",
                "fetched_at": fetched_at,
            }
        )
        heading = "" if body.startswith("# ") else f"# {title}\n\n"
        out_path.write_text(f"{fm}\n\n{heading}{body}\n", encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(e) for e in md_entries))
    return saved, skipped, failed


class _KQMGuideHTMLToMarkdown(HTMLParser):
    """Extract `<h1 class="entry-title">` and `<div class="entry-content">` as clean Markdown."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "button", "iframe"})
    _SKIP_CLASS_TOKENS = frozenset({"ez-toc-v2_0_69", "lwptoc", "toc", "sharedaddy", "jp-relatedposts"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self._in_title = False
        self._title_parts: list[str] = []
        self._in_content = False
        self._content_div_depth = 0
        self._skip_depth = 0
        self._in_table_row = False
        self._row_cells: list[str] = []
        self._cell_buf: list[str] = []
        self._in_cell = False
        self._out: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())

        if tag == "h1" and "entry-title" in classes and not self.title:
            self._in_title = True
            return

        if not self._in_content:
            if tag == "div" and "entry-content" in classes:
                self._in_content = True
                self._content_div_depth = 1
            return

        if tag == "div":
            self._content_div_depth += 1

        if self._skip_depth > 0:
            self._skip_depth += 1
            return

        if tag in self._SKIP_TAGS or (classes & self._SKIP_CLASS_TOKENS) or any(
            c.startswith("ez-toc") for c in classes
        ):
            self._skip_depth = 1
            return

        if tag in {"h2", "h3", "h4"}:
            level = int(tag[1])
            self._out.append(f"\n\n{'#' * level} ")
        elif tag == "p":
            self._out.append("\n\n")
        elif tag == "br":
            if self._in_cell:
                self._cell_buf.append(" ")
            else:
                self._out.append("\n")
        elif tag == "li":
            self._out.append("\n- ")
        elif tag == "blockquote":
            self._out.append("\n> ")
        elif tag == "tr":
            self._in_table_row = True
            self._row_cells = []
        elif tag in {"th", "td"}:
            self._in_cell = True
            self._cell_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "h1" and self._in_title:
            self._in_title = False
            self.title = "".join(self._title_parts).strip()
            return

        if not self._in_content:
            return

        if self._skip_depth > 0:
            self._skip_depth -= 1
            if tag == "div":
                self._content_div_depth -= 1
                if self._content_div_depth <= 0:
                    self._in_content = False
            return

        if tag == "div":
            self._content_div_depth -= 1
            if self._content_div_depth <= 0:
                self._in_content = False
            return

        if tag in {"h2", "h3", "h4"}:
            self._out.append("\n")
        elif tag in {"th", "td"} and self._in_cell:
            cell_text = re.sub(r"\s+", " ", "".join(self._cell_buf)).strip()
            self._row_cells.append(cell_text)
            self._in_cell = False
            self._cell_buf = []
        elif tag == "tr" and self._in_table_row:
            if any(self._row_cells):
                self._out.append("\n| " + " | ".join(self._row_cells) + " |")
            self._in_table_row = False
            self._row_cells = []

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
            return
        if not self._in_content or self._skip_depth > 0:
            return
        if self._in_cell:
            self._cell_buf.append(data)
        else:
            self._out.append(data)

    def to_markdown(self) -> tuple[str, str]:
        raw = "".join(self._out)
        lines = [ln.rstrip() for ln in raw.splitlines()]
        cleaned = "\n".join(lines).strip()
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return self.title, cleaned


def kqm_guide_html_to_markdown(html: str) -> tuple[str, str]:
    parser = _KQMGuideHTMLToMarkdown()
    parser.feed(html)
    parser.close()
    return parser.to_markdown()


async def fetch_kqm_guides(
    client: httpx.AsyncClient,
    out_dir: Path,
    *,
    sem: asyncio.Semaphore,
    limit: int | None = None,
    skip_existing: bool = False,
    min_chars: int = 200,
) -> tuple[int, int, int]:
    """Fetch KQM main site character/misc guides via WordPress sitemaps."""
    url_pairs: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    for sm_url, subtype in KQM_GUIDES_SITEMAPS:
        xml = await _fetch_text(client, sm_url)
        if not xml:
            continue
        for loc in re.findall(r"<loc>([^<]+)</loc>", xml):
            loc = loc.strip()
            if not loc or loc in seen_urls:
                continue
            slug = urlparse(loc).path.strip("/").split("/")[-1].lower()
            if slug in _KQM_GUIDE_SKIP_SLUGS:
                continue
            seen_urls.add(loc)
            url_pairs.append((loc, subtype))

    if not url_pairs:
        return 0, 0, 1
    if limit is not None:
        url_pairs = url_pairs[:limit]

    target_dir = out_dir / "genshin" / "kqm_guides"
    target_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(UTC).strftime("%Y-%m-%d")

    saved = 0
    skipped = 0
    failed = 0

    async def _one(url: str, subtype: str) -> None:
        nonlocal saved, skipped, failed
        path_parts = [p for p in urlparse(url).path.strip("/").split("/") if p]
        slug = safe_slug("_".join(path_parts), "guide")
        out_path = target_dir / f"{slug}.md"

        if skip_existing and out_path.exists():
            saved += 1
            return

        async with sem:
            html = await _fetch_text(client, url)
        if html is None:
            failed += 1
            return

        title, body = kqm_guide_html_to_markdown(html)
        if len(body) < min_chars:
            skipped += 1
            return

        if not title:
            title = path_parts[-1].replace("-", " ").title() if path_parts else slug

        fm = build_frontmatter(
            {
                "game": "genshin",
                "category": "guide",
                "doc_subtype": subtype,
                "entity_name": title,
                "source": url,
                "fetched_at": fetched_at,
            }
        )
        out_path.write_text(f"{fm}\n\n# {title}\n\n{body}\n", encoding="utf-8")
        saved += 1

    await asyncio.gather(*(_one(u, st) for u, st in url_pairs))
    return saved, skipped, failed


async def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    sem = asyncio.Semaphore(max(1, args.concurrency))
    guides_sem = asyncio.Semaphore(min(4, max(1, args.concurrency)))
    targets = ("kqm", "gcsim", "kqm_guides") if args.target == "all" else (args.target,)

    total_saved = 0
    total_failed = 0
    async with httpx.AsyncClient(
        timeout=30.0,
        headers=DEFAULT_HEADERS,
        follow_redirects=True,
    ) as client:
        for t in targets:
            if t == "kqm":
                s, sk, f = await fetch_kqm_tcl(
                    client,
                    out_dir,
                    sem=sem,
                    include_evidence=args.include_evidence,
                    limit=args.limit,
                    skip_existing=args.skip_existing,
                )
                print(f"[kqm] saved={s}, skipped={sk}, failed={f}")
                total_saved += s
                total_failed += f
            elif t == "gcsim":
                s, sk, f = await fetch_gcsim_mechanics(
                    client,
                    out_dir,
                    sem=sem,
                    limit=args.limit,
                    skip_existing=args.skip_existing,
                )
                print(f"[gcsim] saved={s}, skipped={sk}, failed={f}")
                total_saved += s
                total_failed += f
            elif t == "kqm_guides":
                s, sk, f = await fetch_kqm_guides(
                    client,
                    out_dir,
                    sem=guides_sem,
                    limit=args.limit,
                    skip_existing=args.skip_existing,
                )
                print(f"[kqm_guides] saved={s}, skipped={sk}, failed={f}")
                total_saved += s
                total_failed += f

    print(f"Done: total_saved={total_saved}, total_failed={total_failed}, out={out_dir}")
    return 0 if total_failed == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch Genshin Impact mechanics & guides from KQM TCL, gcsim, and keqingmains.com."
    )
    parser.add_argument(
        "--target",
        choices=("all", "kqm", "gcsim", "kqm_guides"),
        default="all",
        help="Which source to fetch",
    )
    parser.add_argument("--out", default="data/kb", help="Output KB root directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit files per target")
    parser.add_argument("--concurrency", type=int, default=10, help="Max concurrent HTTP requests")
    parser.add_argument(
        "--include-evidence",
        action="store_true",
        help="Also include KQM TCL docs/evidence/ (excluded by default)",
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
