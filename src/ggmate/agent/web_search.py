"""Configurable web search client and agent tool plugin (MiniMax, Bocha, Tavily)."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field

from ggmate.config import WebSearchConfig
from ggmate.core.events import ToolContext
from ggmate.core.observability import ObservabilityManager
from ggmate.core.plugin_sdk import BasePlugin, PluginRegistry, tool

logger = logging.getLogger(__name__)

MINIMAX_CN_SEARCH_URL = "https://api.minimaxi.com/v1/coding_plan/search"
MINIMAX_GLOBAL_SEARCH_URL = "https://api.minimax.io/v1/coding_plan/search"
BOCHA_SEARCH_URL = "https://api.bochaai.com/v1/web-search"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class WebSearchResult(BaseModel):
    title: str = ""
    url: str = ""
    snippet: str = ""
    date: str = ""


class WebSearchClient:
    """Async HTTP web search client supporting MiniMax, Bocha, and Tavily providers."""

    def __init__(
        self,
        config: WebSearchConfig,
        *,
        fallback_api_key: str = "",
        llm_base_url: str = "",
        observability: ObservabilityManager | None = None,
    ) -> None:
        self.config = config
        self.provider = (config.provider or "minimax").strip().lower()
        self.api_key = config.api_key or (
            fallback_api_key if self.provider == "minimax" else ""
        )
        self.base_url = self._resolve_endpoint(config.base_url, self.provider, llm_base_url)
        self.timeout_seconds = max(1.0, float(config.timeout_seconds))
        self.observability = observability or ObservabilityManager()

    @staticmethod
    def _resolve_endpoint(override: str, provider: str, llm_base_url: str) -> str:
        clean_override = (override or "").strip().rstrip("/")
        if clean_override:
            return clean_override
        if provider == "bocha":
            return BOCHA_SEARCH_URL
        if provider == "tavily":
            return TAVILY_SEARCH_URL
        if "minimax.io" in (llm_base_url or "").lower():
            return MINIMAX_GLOBAL_SEARCH_URL
        return MINIMAX_CN_SEARCH_URL

    async def search(
        self,
        query: str,
        *,
        max_results: int | None = None,
    ) -> list[WebSearchResult]:
        clean_query = query.strip()
        if not clean_query:
            return []
        if not self.api_key:
            raise ValueError(f"Web search API key is not configured for provider '{self.provider}'.")

        limit = max(1, min(int(max_results or self.config.max_results), 10))
        with self.observability.span(
            "web_search.query",
            as_type="retriever",
            input={"query": clean_query, "provider": self.provider, "max_results": limit},
        ) as ws_obs:
            t0 = time.perf_counter()
            try:
                if self.provider == "minimax":
                    items = await self._search_minimax(clean_query, limit)
                elif self.provider == "bocha":
                    items = await self._search_bocha(clean_query, limit)
                elif self.provider == "tavily":
                    items = await self._search_tavily(clean_query, limit)
                else:
                    raise ValueError(f"Unsupported web_search provider: {self.provider}")
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ws_obs.update(
                    output={
                        "provider": self.provider,
                        "elapsed_ms": elapsed_ms,
                        "returned_count": len(items),
                        "titles": [r.title for r in items],
                    }
                )
                return items
            except Exception as exc:
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                ws_obs.update(
                    level="WARNING",
                    status_message=str(exc),
                    output={"provider": self.provider, "elapsed_ms": elapsed_ms, "error": str(exc)},
                )
                raise

    async def _search_minimax(self, query: str, limit: int) -> list[WebSearchResult]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.base_url, json={"q": query}, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        base_resp = data.get("base_resp")
        if isinstance(base_resp, dict):
            code = base_resp.get("status_code")
            if isinstance(code, int) and code != 0:
                msg = str(base_resp.get("status_msg") or f"code={code}")
                raise RuntimeError(f"MiniMax search error: {msg}")

        organic = data.get("organic") or []
        results: list[WebSearchResult] = []
        for item in organic[:limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                WebSearchResult(
                    title=str(item.get("title") or "").strip(),
                    url=str(item.get("link") or item.get("url") or "").strip(),
                    snippet=str(item.get("snippet") or item.get("content") or "").strip(),
                    date=str(item.get("date") or "").strip(),
                )
            )
        return results

    async def _search_bocha(self, query: str, limit: int) -> list[WebSearchResult]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "count": limit,
            "summary": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.base_url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        web_pages = (
            data.get("data", {}).get("webPages", {}).get("value", [])
            if isinstance(data, dict)
            else []
        )
        results: list[WebSearchResult] = []
        for item in web_pages[:limit]:
            if not isinstance(item, dict):
                continue
            snippet = str(item.get("summary") or item.get("snippet") or "").strip()
            results.append(
                WebSearchResult(
                    title=str(item.get("name") or item.get("title") or "").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=snippet,
                    date=str(item.get("datePublished") or item.get("dateLastCrawled") or "").strip(),
                )
            )
        return results

    async def _search_tavily(self, query: str, limit: int) -> list[WebSearchResult]:
        payload = {
            "api_key": self.api_key,
            "query": query,
            "max_results": limit,
            "search_depth": "basic",
        }
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.base_url, json=payload)
            resp.raise_for_status()
            data = resp.json()

        raw_results = data.get("results") or []
        results: list[WebSearchResult] = []
        for item in raw_results[:limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                WebSearchResult(
                    title=str(item.get("title") or "").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=str(item.get("content") or item.get("snippet") or "").strip(),
                    date=str(item.get("published_date") or "").strip(),
                )
            )
        return results


class WebSearchInput(BaseModel):
    query: str = Field(min_length=1, description="Concise web search query")
    max_results: int = Field(
        default=5,
        ge=1,
        le=8,
        description="Maximum number of web results to return (default 5, max 8)",
    )


class WebSearchPlugin(BasePlugin):
    """Plugin exposing the `web_search` tool for live information and community memes."""

    name = "web_search"
    description = "Web search for community memes, player nicknames, and latest live information"

    def __init__(self, registry: PluginRegistry, client: WebSearchClient) -> None:
        super().__init__(registry)
        self.client = client

    @tool(
        name="web_search",
        description=(
            "Search the live internet for community memes, player nicknames/slang, "
            "latest game news/banners/leaks, or any topic not found in the local knowledge base. "
            "Use this immediately when kb_search returns no relevant hit, or call it directly "
            "(optionally in parallel with kb_search) for obvious community slang or real-time info."
        ),
        args_schema=WebSearchInput,
    )
    async def web_search(self, args: WebSearchInput, ctx: ToolContext) -> dict[str, Any]:
        del ctx
        try:
            hits = await self.client.search(args.query, max_results=args.max_results)
        except Exception as exc:
            logger.warning("web_search (%s) failed for query=%r: %s", self.client.provider, args.query, exc)
            return {
                "query": args.query,
                "provider": self.client.provider,
                "count": 0,
                "results": [],
                "context": "",
                "error": str(exc),
                "hint": "联网搜索暂时超时或不可用，请基于已有信息直接回答或如实告知用户。",
            }

        formatted = [r.model_dump() for r in hits]
        context_lines: list[str] = []
        for idx, item in enumerate(formatted, start=1):
            date_tag = f" ({item['date']})" if item["date"] else ""
            line = f"{idx}. {item['title']}{date_tag}\n{item['snippet']}"
            if item["url"]:
                line += f"\nURL: {item['url']}"
            context_lines.append(line)

        if not formatted:
            return {
                "query": args.query,
                "provider": self.client.provider,
                "count": 0,
                "results": [],
                "context": "",
                "hint": "联网搜索未返回相关结果，请直接基于已有信息简洁回复或向用户确认细节。",
            }

        return {
            "query": args.query,
            "provider": self.client.provider,
            "count": len(formatted),
            "results": formatted,
            "context": "\n\n".join(context_lines),
        }
