"""Fault-isolated Langfuse v3+ observability wrapper with PII redaction and OTel isolation."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import random
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from ggmate.config import LangfuseConfig, ObservabilityConfig

logger = logging.getLogger(__name__)

_SENSITIVE_KEY_RE = re.compile(
    r"(cookie|ltoken|stoken|ltuid|secret|password|passwd|api[_-]?key|authorization|access[_-]?token|refresh[_-]?token)",
    re.IGNORECASE,
)
_DATA_URL_RE = re.compile(r"^data:([^;,\s]+);base64,(.*)$", re.DOTALL)

# ContextVars to track the logical active trace and sampling state across async calls.
_ACTIVE_TRACE_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ggmate_obs_trace_id", default=None
)
_TRACE_SAMPLED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ggmate_obs_sampled", default=False
)


def _truncate_str(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}... [truncated {omitted} chars]"


def sanitize_payload(
    value: Any,
    *,
    max_chars: int = 16000,
    _depth: int = 0,
) -> Any:
    """Recursively redact sensitive keys, strip base64 image blobs, and cap string lengths."""
    if _depth > 10:
        return "[max_depth_reached]"

    if value is None or isinstance(value, (bool, int, float)):
        return value

    if isinstance(value, bytes):
        return f"[bytes len={len(value)}]"

    if isinstance(value, str):
        m = _DATA_URL_RE.match(value)
        if m:
            mime = m.group(1)
            raw_len = len(m.group(2))
            return f"[base64_media mime={mime} b64_len={raw_len}]"
        return _truncate_str(value, max_chars)

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_k, raw_v in value.items():
            k = str(raw_k)
            if k == "_outbound_images":
                count = len(raw_v) if isinstance(raw_v, (list, tuple)) else 1
                cleaned["_outbound_images_count"] = count
                continue
            if _SENSITIVE_KEY_RE.search(k):
                cleaned[k] = "***REDACTED***"
                continue
            cleaned[k] = sanitize_payload(raw_v, max_chars=max_chars, _depth=_depth + 1)
        return cleaned

    if isinstance(value, (list, tuple, set)):
        return [sanitize_payload(item, max_chars=max_chars, _depth=_depth + 1) for item in value]

    return _truncate_str(str(value), max_chars)


def _stringify_metadata(metadata: dict[str, Any] | None, *, max_chars: int) -> dict[str, Any] | None:
    if not metadata:
        return None
    sanitized = sanitize_payload(metadata, max_chars=max_chars)
    return sanitized if isinstance(sanitized, dict) else {"value": sanitized}


class ObservationHandle:
    """Fault-tolerant wrapper around a Langfuse observation (span / tool / retriever / generation)."""

    def __init__(
        self,
        raw_obs: Any | None = None,
        *,
        max_chars: int = 16000,
        trace_id: str | None = None,
    ) -> None:
        self._raw = raw_obs
        self._max_chars = max_chars
        self.trace_id = trace_id

    @property
    def active(self) -> bool:
        return self._raw is not None

    def update(
        self,
        *,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
        level: str | None = None,
        status_message: str | None = None,
        model: str | None = None,
        usage_details: dict[str, int] | None = None,
    ) -> None:
        if self._raw is None:
            return
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = sanitize_payload(output, max_chars=self._max_chars)
        if metadata is not None:
            kwargs["metadata"] = _stringify_metadata(metadata, max_chars=self._max_chars)
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = _truncate_str(str(status_message), 1000)
        if model is not None:
            kwargs["model"] = model
        if usage_details is not None:
            kwargs["usage_details"] = dict(usage_details)
        if not kwargs:
            return
        try:
            self._raw.update(**kwargs)
        except Exception as exc:
            logger.debug("Langfuse observation.update failed (ignored): %s", exc)


class ObservabilityManager:
    """Central Langfuse v3+ manager with safe No-Op fallback and OTel detached traces."""

    def __init__(
        self,
        config: LangfuseConfig | None = None,
        *,
        client: Any | None = None,
        propagate_fn: Any | None = None,
        release: str = "",
    ) -> None:
        self.config = config or LangfuseConfig()
        self._client = client
        self._propagate_fn = propagate_fn
        self._release = self.config.release or release
        self._otel_context_mod: Any | None = None

        if self._client is not None:
            self._enabled = True
            return

        self._enabled = False
        if not self.config.enabled:
            return

        public_key = (self.config.public_key or os.environ.get("LANGFUSE_PUBLIC_KEY", "")).strip()
        secret_key = (self.config.secret_key or os.environ.get("LANGFUSE_SECRET_KEY", "")).strip()
        host = (self.config.host or os.environ.get("LANGFUSE_HOST", "")).strip()

        if not public_key or not secret_key:
            logger.warning(
                "Langfuse observability is enabled, but public_key/secret_key is missing; "
                "falling back to No-Op mode."
            )
            return

        try:
            from langfuse import Langfuse, propagate_attributes  # type: ignore[import-untyped]

            self._client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host or None,
                environment=self.config.environment or None,
                release=self._release or None,
                tracing_enabled=True,
            )
            self._propagate_fn = propagate_attributes
            self._enabled = True
            with contextlib.suppress(Exception):
                from opentelemetry import context as otel_context

                self._otel_context_mod = otel_context
            logger.info(
                "Langfuse observability initialized (host=%s, env=%s, sample_rate=%.2f)",
                host,
                self.config.environment,
                self.config.sample_rate,
            )
        except Exception as exc:
            logger.warning("Failed to initialize Langfuse client (%s); using No-Op mode.", exc)
            self._client = None
            self._enabled = False

    @classmethod
    def from_config(
        cls,
        config: ObservabilityConfig | None,
        *,
        release: str = "",
    ) -> ObservabilityManager:
        lf_cfg = config.langfuse if config is not None else LangfuseConfig()
        return cls(lf_cfg, release=release)

    @property
    def enabled(self) -> bool:
        return self._enabled and self._client is not None

    @staticmethod
    def current_trace_id() -> str | None:
        return _ACTIVE_TRACE_ID.get()

    @staticmethod
    def build_session_id(*, platform: str, chat_type: str, channel_id: str, user_id: str) -> str:
        if chat_type in ("group", "guild_channel"):
            return f"{platform}:group:{channel_id}"
        return f"{platform}:private:{user_id}"

    @staticmethod
    def build_user_id(*, platform: str, user_id: str) -> str:
        return f"{platform}:{user_id}"

    def _should_sample(self) -> bool:
        rate = self.config.sample_rate
        if rate <= 0.0:
            return False
        if rate >= 1.0:
            return True
        return random.random() < rate

    @contextmanager
    def trace(
        self,
        name: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
        tags: list[str] | None = None,
        input: Any = None,
        metadata: dict[str, Any] | None = None,
        detached: bool = False,
    ) -> Iterator[ObservationHandle]:
        """Start a top-level trace (or detached background trace) with safe error isolation."""
        if not self.enabled or not self._should_sample():
            sampled_tok = _TRACE_SAMPLED.set(False)
            trace_tok = _ACTIVE_TRACE_ID.set(None)
            try:
                yield ObservationHandle(None, max_chars=self.config.max_field_chars)
            finally:
                _ACTIVE_TRACE_ID.reset(trace_tok)
                _TRACE_SAMPLED.reset(sampled_tok)
            return

        otel_token: Any | None = None
        if detached and self._otel_context_mod is not None:
            with contextlib.suppress(Exception):
                otel_token = self._otel_context_mod.attach(self._otel_context_mod.Context())

        sampled_tok = _TRACE_SAMPLED.set(True)
        trace_tok: contextvars.Token[str | None] | None = None
        stack = contextlib.ExitStack()
        try:
            obs: Any | None = None
            trace_id: str | None = None
            try:
                trace_context: dict[str, Any] | None = None
                if detached and hasattr(self._client, "create_trace_id"):
                    new_tid = self._client.create_trace_id()
                    if new_tid:
                        trace_context = {"trace_id": new_tid}
                        trace_id = str(new_tid)

                obs_kwargs: dict[str, Any] = {
                    "name": name,
                    "as_type": "span",
                    "input": sanitize_payload(input, max_chars=self.config.max_field_chars)
                    if input is not None
                    else None,
                    "metadata": _stringify_metadata(
                        metadata, max_chars=self.config.max_field_chars
                    ),
                }
                if trace_context is not None:
                    obs_kwargs["trace_context"] = trace_context

                obs = stack.enter_context(self._client.start_as_current_observation(**obs_kwargs))
                if trace_id is None and hasattr(self._client, "get_current_trace_id"):
                    tid = self._client.get_current_trace_id()
                    if tid:
                        trace_id = str(tid)
                if trace_id is None and obs is not None:
                    raw_tid = getattr(obs, "trace_id", None)
                    if raw_tid:
                        trace_id = str(raw_tid)

                if self._propagate_fn is not None:
                    prop_kwargs: dict[str, Any] = {"trace_name": name}
                    if user_id:
                        prop_kwargs["user_id"] = user_id
                    if session_id:
                        prop_kwargs["session_id"] = session_id
                    if tags:
                        clean_tags = [str(t) for t in tags if t]
                        if clean_tags:
                            prop_kwargs["tags"] = clean_tags
                    stack.enter_context(self._propagate_fn(**prop_kwargs))
            except Exception as exc:
                logger.debug("Langfuse trace('%s') setup failed (ignored): %s", name, exc)
                obs = None

            trace_tok = _ACTIVE_TRACE_ID.set(trace_id)
            yield ObservationHandle(
                obs,
                max_chars=self.config.max_field_chars,
                trace_id=trace_id,
            )
        finally:
            if trace_tok is not None:
                _ACTIVE_TRACE_ID.reset(trace_tok)
            _TRACE_SAMPLED.reset(sampled_tok)
            with contextlib.suppress(Exception):
                stack.close()
            if otel_token is not None and self._otel_context_mod is not None:
                with contextlib.suppress(Exception):
                    self._otel_context_mod.detach(otel_token)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        as_type: str = "span",
        input: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        """Create a child observation (`span`, `tool`, `retriever`, `agent`, etc.)."""
        if not self.enabled or not _TRACE_SAMPLED.get():
            yield ObservationHandle(None, max_chars=self.config.max_field_chars)
            return

        stack = contextlib.ExitStack()
        obs: Any | None = None
        try:
            try:
                obs = stack.enter_context(
                    self._client.start_as_current_observation(
                        name=name,
                        as_type=as_type,
                        input=sanitize_payload(input, max_chars=self.config.max_field_chars)
                        if input is not None
                        else None,
                        metadata=_stringify_metadata(
                            metadata, max_chars=self.config.max_field_chars
                        ),
                    )
                )
            except Exception as exc:
                logger.debug("Langfuse span('%s') setup failed (ignored): %s", name, exc)
                obs = None
            yield ObservationHandle(
                obs,
                max_chars=self.config.max_field_chars,
                trace_id=_ACTIVE_TRACE_ID.get(),
            )
        finally:
            with contextlib.suppress(Exception):
                stack.close()

    @contextmanager
    def generation(
        self,
        name: str,
        *,
        model: str | None = None,
        model_parameters: dict[str, Any] | None = None,
        input: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        """Create an LLM generation observation with model params and sanitized messages."""
        if not self.enabled or not _TRACE_SAMPLED.get():
            yield ObservationHandle(None, max_chars=self.config.max_field_chars)
            return

        stack = contextlib.ExitStack()
        obs: Any | None = None
        try:
            try:
                clean_params = (
                    {k: v for k, v in model_parameters.items() if v is not None}
                    if model_parameters
                    else None
                )
                obs = stack.enter_context(
                    self._client.start_as_current_observation(
                        name=name,
                        as_type="generation",
                        model=model or None,
                        model_parameters=clean_params,
                        input=sanitize_payload(input, max_chars=self.config.max_field_chars)
                        if input is not None
                        else None,
                        metadata=_stringify_metadata(
                            metadata, max_chars=self.config.max_field_chars
                        ),
                    )
                )
            except Exception as exc:
                logger.debug("Langfuse generation('%s') setup failed (ignored): %s", name, exc)
                obs = None
            yield ObservationHandle(
                obs,
                max_chars=self.config.max_field_chars,
                trace_id=_ACTIVE_TRACE_ID.get(),
            )
        finally:
            with contextlib.suppress(Exception):
                stack.close()

    async def aclose(self) -> None:
        """Flush buffered observations and shut down the Langfuse client with a timeout."""
        if not self.enabled or self._client is None:
            return

        def _flush_and_shutdown() -> None:
            if hasattr(self._client, "flush"):
                self._client.flush()
            if hasattr(self._client, "shutdown"):
                self._client.shutdown()

        try:
            await asyncio.wait_for(
                asyncio.to_thread(_flush_and_shutdown),
                timeout=float(self.config.flush_timeout_seconds),
            )
        except Exception as exc:
            logger.debug("Langfuse flush/shutdown failed or timed out (ignored): %s", exc)
