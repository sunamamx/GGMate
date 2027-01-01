"""Provider-agnostic OpenAI-compatible async LLM client and response contracts."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from ggmate.config import LLMConfig

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolCallRequest:
    """Normalized function/tool call requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LLMUsage:
    """Normalized token usage reported by OpenAI-compatible chat completion APIs."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None

    def to_langfuse_dict(self) -> dict[str, int]:
        details: dict[str, int] = {
            "input": max(0, int(self.prompt_tokens)),
            "output": max(0, int(self.completion_tokens)),
            "total": max(0, int(self.total_tokens)),
        }
        if self.cached_tokens is not None and self.cached_tokens >= 0:
            details["input_cache_read"] = int(self.cached_tokens)
        if self.reasoning_tokens is not None and self.reasoning_tokens >= 0:
            details["output_reasoning"] = int(self.reasoning_tokens)
        return details


@dataclass(slots=True)
class LLMResponse:
    """Normalized chat completion response from an LLM provider."""

    content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    raw: Any = None
    model: str = ""
    usage: LLMUsage | None = None


class BaseLLMClient(ABC):
    """Abstract async LLM client interface for dependency injection and offline testing."""

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send chat messages (text or multimodal content blocks) and optional tool schemas."""


def _extract_usage(completion: Any) -> LLMUsage | None:
    usage = getattr(completion, "usage", None)
    if usage is None:
        return None

    def _get(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    prompt_tokens = _get(usage, "prompt_tokens")
    if prompt_tokens is None:
        prompt_tokens = _get(usage, "input_tokens")
    completion_tokens = _get(usage, "completion_tokens")
    if completion_tokens is None:
        completion_tokens = _get(usage, "output_tokens")
    total_tokens = _get(usage, "total_tokens")

    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None

    p = int(prompt_tokens or 0)
    c = int(completion_tokens or 0)
    t = int(total_tokens) if total_tokens is not None else (p + c)

    cached: int | None = None
    prompt_details = _get(usage, "prompt_tokens_details")
    if prompt_details is not None:
        raw_cached = _get(prompt_details, "cached_tokens")
        if raw_cached is not None:
            cached = int(raw_cached)
    if cached is None:
        raw_cached = _get(usage, "cache_read_input_tokens")
        if raw_cached is not None:
            cached = int(raw_cached)

    reasoning: int | None = None
    comp_details = _get(usage, "completion_tokens_details")
    if comp_details is not None:
        raw_reasoning = _get(comp_details, "reasoning_tokens")
        if raw_reasoning is not None:
            reasoning = int(raw_reasoning)

    return LLMUsage(
        prompt_tokens=p,
        completion_tokens=c,
        total_tokens=t,
        cached_tokens=cached,
        reasoning_tokens=reasoning,
    )


def _parse_tool_arguments(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    text = raw_args.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Failed to decode LLM tool arguments JSON: %r", text[:200])
        return {}
    return parsed if isinstance(parsed, dict) else {}


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Async OpenAI-compatible client supporting OpenAI, DeepSeek, Qwen, MiniMax, and Ollama."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        max_completion_tokens: int | None = None,
        reasoning_effort: str | None = None,
        timeout_seconds: int | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        cfg = config or LLMConfig()
        self.model = model or cfg.model
        self.temperature = cfg.temperature if temperature is None else temperature
        self.top_p = cfg.top_p if top_p is None else top_p
        self.max_tokens = cfg.max_tokens if max_tokens is None else max_tokens
        self.max_completion_tokens = (
            cfg.max_completion_tokens
            if max_completion_tokens is None
            else max_completion_tokens
        )
        self.reasoning_effort = (
            cfg.reasoning_effort if reasoning_effort is None else reasoning_effort
        )
        self.timeout_seconds = cfg.timeout_seconds if timeout_seconds is None else timeout_seconds

        resolved_key = api_key if api_key is not None else cfg.api_key
        resolved_base = base_url if base_url is not None else cfg.base_url

        if client is not None:
            self._client = client
        else:
            # Ollama and some local OpenAI-compatible gateways do not require a real API key,
            # but the OpenAI SDK requires a non-empty string.
            self._client = AsyncOpenAI(
                api_key=resolved_key or "not-set",
                base_url=resolved_base or None,
                timeout=float(self.timeout_seconds),
            )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if self.top_p is not None:
            kwargs["top_p"] = self.top_p
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        elif self.max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_completion_tokens
        else:
            kwargs["max_tokens"] = self.max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        completion = await self._client.chat.completions.create(**kwargs)
        resolved_model = str(getattr(completion, "model", "") or self.model)
        usage = _extract_usage(completion)
        if not completion.choices:
            return LLMResponse(
                content="",
                tool_calls=[],
                raw=completion,
                model=resolved_model,
                usage=usage,
            )

        msg = completion.choices[0].message
        content = msg.content if isinstance(msg.content, str) else ""

        parsed_calls: list[ToolCallRequest] = []
        for tc in msg.tool_calls or []:
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            parsed_calls.append(
                ToolCallRequest(
                    id=str(getattr(tc, "id", "") or ""),
                    name=str(getattr(fn, "name", "") or ""),
                    arguments=_parse_tool_arguments(getattr(fn, "arguments", None)),
                )
            )

        return LLMResponse(
            content=content,
            tool_calls=parsed_calls,
            raw=completion,
            model=resolved_model,
            usage=usage,
        )

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client."""
        await self._client.close()
