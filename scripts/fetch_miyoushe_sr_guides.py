"""Fetch and clean Honkai: Star Rail character guides from Miyoushe SR Wiki static API.

Covers all HSR characters with structured sections:
- 角色信息 (rarity, path, element, faction, role positioning)
- 角色行迹 (skills & traces)
- 角色星魂 (eidolons 1-6)
- 光锥推荐 (light cone recommendations & ratings)
- 遗器推荐 (relics, planar ornaments, main/sub stats)
- 配队推荐 (team compositions & synergy notes)

Usage:
    python scripts/fetch_miyoushe_sr_guides.py --out data/kb/hsr_miyoushe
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

import httpx

USER_AGENT = "GGMate-Wiki-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)"
LIST_API = (
    "https://api-takumi-static.mihoyo.com/common/blackboard/sr_wiki/v1/home/content/list"
    "?app_sn=sr_wiki&channel_id=18"
)
DETAIL_API = (
    "https://api-takumi-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info"
    "?app_sn=sr_wiki&content_id={content_id}"
)
WIKI_PAGE_URL = "https://bbs.mihoyo.com/sr/wiki/content/{content_id}/detail"

_VOID_TAGS = frozenset({"br", "hr", "img", "col", "input", "meta", "link"})
_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg"})
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*]+')

_TARGET_MODULES = (
    "角色信息",
    "角色行迹",
    "角色星魂",
    "光锥推荐",
    "遗器推荐",
    "配队推荐",
)


@dataclass
class SRGuideRecord:
    content_id: int
    character: str
    title: str
    tags: list[str]
    mtime: str
    source_url: str
    file_path: str
    modules_present: list[str]
    char_count: int
    line_count: int


class RichTextToMarkdown(HTMLParser):
    """Clean Miyoushe richText HTML fragments into compact Markdown."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: list[str] = []
        self._skip_depth = 0
        self._in_cell = False
        self._cell_buf: list[str] = []
        self._row_cells: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if self._skip_depth > 0:
            if tag not in _VOID_TAGS:
                self._skip_depth += 1
            return
        if tag in _SKIP_TAGS:
            self._skip_depth = 1
            return
        if tag in {"h1", "h2", "h3", "h4"}:
            self._append("\n### ")
        elif tag == "br":
            self._append("\n" if not self._in_cell else "；")
        elif tag == "li":
            self._append("\n- ")
        elif tag == "p":
            self._append("\n" if not self._in_cell else " ")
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
        if tag in {"h1", "h2", "h3", "h4"}:
            self._append("\n")
        elif tag in {"td", "th"}:
            self._in_cell = False
            text = re.sub(r"\s+", " ", "".join(self._cell_buf).replace("\xa0", " ")).strip(" ；;")
            if text:
                self._row_cells.append(text)
        elif tag == "tr":
            if self._row_cells:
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
        raw = "".join(self._out).replace("\xa0", " ")
        lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in raw.splitlines()]
        cleaned = "\n".join(ln for ln in lines if ln not in {"| |", "-"})
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def html_to_md(html_text: str) -> str:
    if not html_text or not html_text.strip():
        return ""
    parser = RichTextToMarkdown()
    parser.feed(html_text)
    return parser.render()


def _parse_comp_data(comp: dict[str, Any]) -> Any:
    raw = comp.get("data")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except Exception:
            return raw
    return raw


def _render_char_info(comps: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for comp in comps:
        data = _parse_comp_data(comp)
        if not isinstance(data, dict):
            continue
        for item in data.get("list", []):
            if not isinstance(item, dict):
                continue
            for k_field, v_field in (("leftKey", "leftValue"), ("rightKey", "rightValue")):
                key = str(item.get(k_field, "")).strip()
                val = str(item.get(v_field, "")).strip()
                if key and val:
                    lines.append(f"- **{key}**：{val}")
    return "\n".join(lines)


def _render_traces(comps: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for comp in comps:
        data = _parse_comp_data(comp)
        if not isinstance(data, dict):
            continue
        for pt in data.get("points", []):
            if not isinstance(pt, dict):
                continue
            tag = str(pt.get("tag", "")).strip()
            name = str(pt.get("name", "")).strip()
            if not name and not tag:
                continue
            header = f"### {tag}：{name}" if tag and name else f"### {name or tag}"
            sub_lines: list[str] = [header]
            for sub in pt.get("subList", []):
                if not isinstance(sub, dict):
                    continue
                sub_title = str(sub.get("subTitle", "")).strip()
                sub_tags = [str(t).strip() for t in (sub.get("subTag") or []) if str(t).strip()]
                desc = html_to_md(str(sub.get("subDesc", "")))
                if sub_title:
                    sub_lines.append(f"**{sub_title}**")
                if sub_tags:
                    sub_lines.append("标签：" + " / ".join(sub_tags))
                if desc:
                    sub_lines.append(desc)
            if len(sub_lines) > 1:
                blocks.append("\n".join(sub_lines))
    return "\n\n".join(blocks)


def _render_richtext_module(comps: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for comp in comps:
        data = _parse_comp_data(comp)
        if isinstance(data, dict):
            rt = data.get("richText")
            if isinstance(rt, str) and rt.strip():
                md = html_to_md(rt)
                if md:
                    parts.append(md)
            # Some modules store a list of tabbed richText items
            for item in data.get("list", []) if isinstance(data.get("list"), list) else []:
                if not isinstance(item, dict):
                    continue
                tab_title = str(item.get("title") or item.get("name") or "").strip()
                sub_rt = item.get("richText") or item.get("desc") or item.get("content") or ""
                if isinstance(sub_rt, str) and sub_rt.strip():
                    md = html_to_md(sub_rt)
                    if md:
                        parts.append(f"### {tab_title}\n{md}" if tab_title else md)
        elif isinstance(data, str) and data.strip():
            md = html_to_md(data)
            if md:
                parts.append(md)
    return "\n\n".join(parts)


def extract_filter_tags(ext_str: str) -> list[str]:
    if not ext_str:
        return []
    try:
        ext = json.loads(ext_str)
        raw_text = ext.get("c_18", {}).get("filter", {}).get("text", "")
        if isinstance(raw_text, str) and raw_text.startswith("["):
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if x]
    except Exception:
        pass
    return []


def build_character_markdown(
    content_obj: dict[str, Any],
) -> tuple[str, list[str], list[str]]:
    """Convert a Miyoushe SR Wiki character JSON payload into clean Markdown."""
    cid = int(content_obj["id"])
    character = str(content_obj.get("title", "")).strip()
    mtime = str(content_obj.get("mtime", "")).strip()
    tags = extract_filter_tags(str(content_obj.get("ext", "")))
    source_url = WIKI_PAGE_URL.format(content_id=cid)

    rpg = content_obj.get("rpg_new_tmp_content")
    if not isinstance(rpg, dict):
        return "", tags, []

    modules_by_name: dict[str, list[dict[str, Any]]] = {}
    for mod in rpg.get("modules", []):
        if isinstance(mod, dict):
            name = str(mod.get("name", "")).strip()
            comps = mod.get("components") or []
            if name and isinstance(comps, list):
                modules_by_name[name] = comps

    sections: list[str] = []
    present: list[str] = []

    for mod_name in _TARGET_MODULES:
        comps = modules_by_name.get(mod_name)
        if not comps:
            continue
        if mod_name == "角色信息":
            rendered = _render_char_info(comps)
        elif mod_name == "角色行迹":
            rendered = _render_traces(comps)
        else:
            rendered = _render_richtext_module(comps)
        if rendered.strip():
            sections.append(f"## {mod_name}\n\n{rendered.strip()}")
            present.append(mod_name)

    if not sections:
        return "", tags, []

    fetched_date = datetime.now(UTC).strftime("%Y-%m-%d")
    tag_line = "、".join(tags) if tags else "未知"
    frontmatter = [
        "---",
        "game: hsr",
        "game_label: 崩坏：星穹铁道",
        f"character: {character}",
        f"tags: {tag_line}",
        f"source: {source_url}",
        f"updated_at: {mtime or 'unknown'}",
        f"fetched_at: {fetched_date}",
        "---",
        "",
        f"# 崩坏：星穹铁道角色攻略：{character}",
        "",
        f"基础标签：{tag_line}",
        "",
    ]
    return "\n".join(frontmatter) + "\n\n".join(sections) + "\n", tags, present


def safe_filename(name: str, cid: int, used: set[str]) -> str:
    base = _INVALID_FILENAME_RE.sub("_", name).strip() or str(cid)
    fname = f"{base}.md"
    if fname in used:
        fname = f"{base}_{cid}.md"
    used.add(fname)
    return fname


async def _get_json(client: httpx.AsyncClient, url: str, retries: int = 3) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_exc = exc
            if attempt < retries - 1:
                await asyncio.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Request failed ({url}): {last_exc}")


async def run_cli(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(25.0),
        follow_redirects=True,
    ) as client:
        listing = await _get_json(client, LIST_API)
        items = listing.get("data", {}).get("list", [{}])[0].get("list", [])
        if args.limit and args.limit > 0:
            items = items[: args.limit]
        print(f"[miyoushe-sr] Found {len(items)} character entries -> {out_dir}")

        sem = asyncio.Semaphore(args.concurrency)
        used_names: set[str] = set()
        # Pre-assign deterministic filenames in list order
        work_items: list[tuple[int, str, str]] = []
        for it in items:
            cid = int(it["content_id"])
            title = str(it.get("title", "")).strip()
            work_items.append((cid, title, safe_filename(title, cid, used_names)))

        records: list[SRGuideRecord] = []
        skipped: list[str] = []

        async def _worker(cid: int, title: str, fname: str) -> None:
            out_path = out_dir / fname
            source_url = WIKI_PAGE_URL.format(content_id=cid)
            async with sem:
                try:
                    data = await _get_json(client, DETAIL_API.format(content_id=cid))
                    content_obj = data.get("data", {}).get("content")
                    if not isinstance(content_obj, dict):
                        skipped.append(f"{cid}:{title} (missing content)")
                        return
                    md, tags, present = build_character_markdown(content_obj)
                    if len(md) < 400 or len(present) < 2:
                        skipped.append(
                            f"{cid}:{title} (too sparse: len={len(md)}, modules={present})"
                        )
                        return
                    out_path.write_text(md, encoding="utf-8")
                    records.append(
                        SRGuideRecord(
                            content_id=cid,
                            character=title,
                            title=f"崩坏：星穹铁道角色攻略：{title}",
                            tags=tags,
                            mtime=str(content_obj.get("mtime", "")),
                            source_url=source_url,
                            file_path=str(out_path.as_posix()),
                            modules_present=present,
                            char_count=len(md),
                            line_count=len(md.splitlines()),
                        )
                    )
                except Exception as exc:
                    skipped.append(f"{cid}:{title} ({exc})")
                finally:
                    if args.delay > 0:
                        await asyncio.sleep(args.delay)

        await asyncio.gather(*(_worker(cid, t, fn) for cid, t, fn in work_items))

    records.sort(key=lambda r: r.character)
    with_builds = sum(
        1 for r in records if any(m in r.modules_present for m in ("遗器推荐", "光锥推荐", "配队推荐"))
    )
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": "miyoushe_sr_wiki",
        "total_characters": len(records),
        "with_build_guides": with_builds,
        "skipped_count": len(skipped),
        "skipped": skipped,
        "guides": [asdict(r) for r in records],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[miyoushe-sr] Saved {len(records)} guides "
        f"(with build/team recs: {with_builds}), skipped {len(skipped)}."
    )
    print(f"Manifest written to {manifest_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and clean all HSR character guides from Miyoushe SR Wiki."
    )
    parser.add_argument("--out", default="data/kb/hsr_miyoushe", help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit for smoke testing")
    parser.add_argument("--concurrency", type=int, default=6, help="Max concurrent requests")
    parser.add_argument("--delay", type=float, default=0.1, help="Polite delay per request")
    args = parser.parse_args()
    return asyncio.run(run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
