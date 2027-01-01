"""HTML/CSS-to-PNG card renderer backed by Jinja2 and lazy-loaded Playwright Chromium.

Design goals:
- Lazy browser startup: zero Playwright/Chromium overhead when rendering is disabled or unused.
- Concurrency-bounded & resilient: asyncio.Semaphore caps parallel tabs; crashes auto-recover.
- Offline-safe assets: AssetCache pre-downloads remote icons to local disk with short timeouts
  and falls back to crisp inline SVG placeholders so Chromium never stalls on external CDNs.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import html
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

ELEMENT_PALETTE: dict[str, tuple[str, str]] = {
    "Pyro": ("#d9534f", "#7c2d12"),
    "Hydro": ("#3b82f6", "#1e3a8a"),
    "Anemo": ("#2dd4bf", "#115e59"),
    "Electro": ("#a855f7", "#4c1d95"),
    "Dendro": ("#22c55e", "#14532d"),
    "Cryo": ("#60a5fa", "#1e40af"),
    "Geo": ("#eab308", "#713f12"),
    # HSR elements
    "Fire": ("#ef4444", "#7f1d1d"),
    "Ice": ("#38bdf8", "#0c4a6e"),
    "Lightning": ("#a855f7", "#4c1d95"),
    "Wind": ("#34d399", "#065f46"),
    "Quantum": ("#6366f1", "#312e81"),
    "Imaginary": ("#facc15", "#713f12"),
    "Physical": ("#94a3b8", "#334155"),
    "Default": ("#64748b", "#1e293b"),
}


def build_svg_placeholder(label: str, element: str = "Default", size: int = 96) -> str:
    """Return a crisp inline SVG data URI when an icon asset is unavailable locally."""
    c1, c2 = ELEMENT_PALETTE.get(element, ELEMENT_PALETTE["Default"])
    short = html.escape((label or "?").strip()[:2] or "?")
    font_size = int(size * (0.42 if len(short) == 1 else 0.34))
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f"<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
        f"<stop offset='0%' stop-color='{c1}'/><stop offset='100%' stop-color='{c2}'/>"
        f"</linearGradient></defs>"
        f"<rect width='{size}' height='{size}' rx='{int(size * 0.2)}' fill='url(#g)'/>"
        f"<text x='50%' y='54%' dominant-baseline='middle' text-anchor='middle' "
        f"fill='#ffffff' font-family='sans-serif' font-weight='700' font-size='{font_size}'>{short}</text>"
        f"</svg>"
    )
    return f"data:image/svg+xml;utf8,{quote(svg)}"


class AssetCache:
    """Disk cache for remote game icons (Enka/Mihomo UI PNGs) with short timeout and SVG fallback."""

    def __init__(
        self,
        cache_dir: str | Path = "./data/render_assets",
        timeout_seconds: float = 4.0,
        max_concurrent: int = 8,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.timeout_seconds = timeout_seconds
        self._sem = asyncio.Semaphore(max_concurrent)
        self._external_http = http_client is not None
        self._http = http_client
        self._failed_until: dict[str, float] = {}
        self._mem_cache: dict[str, str] = {}

    def _local_path(self, key: str, ext: str = ".png") -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        if not safe:
            safe = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        if not safe.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            safe += ext
        return self.cache_dir / safe

    @staticmethod
    def _bytes_to_data_uri(raw: bytes, path: Path) -> str:
        ext = path.suffix.lower()
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else ("image/webp" if ext == ".webp" else "image/png")
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"

    def get_local_uri(self, key: str) -> str | None:
        cached = self._mem_cache.get(key)
        if cached is not None:
            return cached
        path = self._local_path(key)
        if path.is_file() and path.stat().st_size > 128:
            uri = self._bytes_to_data_uri(path.read_bytes(), path)
            self._mem_cache[key] = uri
            return uri
        return None

    async def ensure_asset(
        self,
        key: str,
        urls: list[str],
        *,
        fallback_label: str = "?",
        fallback_element: str = "Default",
    ) -> str:
        """Return a local `file://` URI if cached/downloaded, else an inline SVG placeholder."""
        if not key:
            return build_svg_placeholder(fallback_label, fallback_element)

        existing = self.get_local_uri(key)
        if existing is not None:
            return existing

        now = time.monotonic()
        if self._failed_until.get(key, 0.0) > now or not urls:
            return build_svg_placeholder(fallback_label, fallback_element)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self._local_path(key)

        async with self._sem:
            existing = self.get_local_uri(key)
            if existing is not None:
                return existing

            client = self._http
            owned_client = False
            if client is None:
                client = httpx.AsyncClient(
                    timeout=self.timeout_seconds,
                    follow_redirects=True,
                    headers={"User-Agent": "GGMate-Render/3.0"},
                )
                owned_client = True
            try:
                for url in urls:
                    if not url:
                        continue
                    try:
                        resp = await client.get(url)
                        if resp.status_code == 200 and len(resp.content) > 128:
                            target.write_bytes(resp.content)
                            uri = self._bytes_to_data_uri(resp.content, target)
                            self._mem_cache[key] = uri
                            return uri
                    except Exception:
                        continue
            finally:
                if owned_client:
                    await client.aclose()

        # Negative-cache failed downloads for 5 minutes so repeated renders stay fast
        self._failed_until[key] = time.monotonic() + 300.0
        return build_svg_placeholder(fallback_label, fallback_element)

    async def ensure_many(
        self,
        items: list[tuple[str, list[str], str, str]],
    ) -> dict[str, str]:
        """Batch download unique `(key, urls, fallback_label, fallback_element)` entries."""
        unique: dict[str, tuple[list[str], str, str]] = {}
        for key, urls, label, element in items:
            if key and key not in unique:
                unique[key] = (urls, label, element)

        async def _one(k: str) -> tuple[str, str]:
            urls, label, element = unique[k]
            uri = await self.ensure_asset(
                k,
                urls,
                fallback_label=label,
                fallback_element=element,
            )
            return k, uri

        if not unique:
            return {}
        pairs = await asyncio.gather(*(_one(k) for k in unique))
        return dict(pairs)


class CardRenderer:
    """Renders Jinja2 HTML/CSS templates into crisp Retina PNG images via Playwright Chromium."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        templates_dir: Path | str = TEMPLATES_DIR,
        assets_dir: Path | str = "./data/render_assets",
        device_scale_factor: float = 2.0,
        max_concurrency: int = 2,
        idle_timeout_seconds: int = 300,
        timeout_ms: int = 15000,
    ) -> None:
        self.enabled = enabled
        self.templates_dir = Path(templates_dir)
        self.assets = AssetCache(cache_dir=assets_dir)
        self.device_scale_factor = device_scale_factor
        self.idle_timeout_seconds = idle_timeout_seconds
        self.timeout_ms = timeout_ms

        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._lock = asyncio.Lock()
        self._playwright: Any = None
        self._browser: Any = None
        self._last_used: float = 0.0
        self._jinja_env: Any = None

    @property
    def is_available(self) -> bool:
        if not self.enabled:
            return False
        try:
            import jinja2  # noqa: F401
            import playwright.async_api  # noqa: F401

            return True
        except ImportError:
            return False

    def _get_jinja_env(self) -> Any:
        if self._jinja_env is None:
            from jinja2 import Environment, FileSystemLoader, select_autoescape

            self._jinja_env = Environment(
                loader=FileSystemLoader(str(self.templates_dir)),
                autoescape=select_autoescape(["html", "xml"]),
                trim_blocks=True,
                lstrip_blocks=True,
            )
        return self._jinja_env

    def render_html(self, template_name: str, context: dict[str, Any]) -> str:
        """Render a Jinja2 template to HTML string (can be tested without Chromium)."""
        env = self._get_jinja_env()
        tmpl = env.get_template(template_name)
        base_css_path = self.templates_dir / "base.css"
        base_css = base_css_path.read_text(encoding="utf-8") if base_css_path.is_file() else ""
        return tmpl.render(base_css=base_css, **context)

    async def _ensure_browser(self) -> Any:
        async with self._lock:
            if self._browser is not None and self._browser.is_connected():
                self._last_used = time.monotonic()
                return self._browser

            await self._close_browser_unlocked()
            from playwright.async_api import async_playwright

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=True,
                args=[
                    "--no-sandbox",
                    "--disable-setuid-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                    "--font-render-hinting=none",
                ],
            )
            self._last_used = time.monotonic()
            logger.info("CardRenderer Chromium launched")
            return self._browser

    async def _close_browser_unlocked(self) -> None:
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        if self._playwright is not None:
            with contextlib.suppress(Exception):
                await self._playwright.stop()
            self._playwright = None

    async def aclose(self) -> None:
        async with self._lock:
            await self._close_browser_unlocked()

    async def render_png(
        self,
        template_name: str,
        context: dict[str, Any],
        *,
        viewport_width: int = 680,
        selector: str = "#container",
    ) -> bytes:
        """Render template into PNG bytes."""
        if not self.enabled:
            raise RuntimeError("CardRenderer is disabled by configuration.")

        html_doc = self.render_html(template_name, context)
        async with self._sem:
            browser = await self._ensure_browser()
            context_obj = await browser.new_context(
                viewport={"width": viewport_width, "height": 1200},
                device_scale_factor=self.device_scale_factor,
            )
            try:
                page = await context_obj.new_page()
                page.set_default_timeout(self.timeout_ms)
                await page.set_content(html_doc, wait_until="load")
                # Ensure all images / web fonts settle before screenshot
                await page.evaluate(
                    "async () => { if (document.fonts) await document.fonts.ready; }"
                )
                target = await page.query_selector(selector)
                if target is not None:
                    png_bytes = await target.screenshot(type="png")
                else:
                    png_bytes = await page.screenshot(type="png", full_page=True)
                self._last_used = time.monotonic()
                return png_bytes
            except Exception:
                # If browser died unexpectedly, reset so next call recovers cleanly
                if self._browser is not None and not self._browser.is_connected():
                    await self.aclose()
                raise
            finally:
                with contextlib.suppress(Exception):
                    await context_obj.close()

    async def render_base64(
        self,
        template_name: str,
        context: dict[str, Any],
        *,
        viewport_width: int = 680,
        selector: str = "#container",
    ) -> str:
        png_bytes = await self.render_png(
            template_name,
            context,
            viewport_width=viewport_width,
            selector=selector,
        )
        return base64.b64encode(png_bytes).decode("ascii")
