"""Short-term sliding-window memory and long-term SQLAlchemy user profile memory."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint, select
from sqlalchemy.orm import Mapped, mapped_column

from ggmate.config import MemoryConfig
from ggmate.core.events import MediaSegment
from ggmate.core.observability import ObservabilityManager
from ggmate.core.storage import AccountStore, Base, Database

logger = logging.getLogger(__name__)

SessionKey = tuple[str, str, str, str]  # (platform, chat_type, channel_id, user_id)
SummaryCallback = Callable[[str], Awaitable[str]]


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimator (~1.5 tokens per CJK char, ~0.25 per ASCII char)."""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        code = ord(ch)
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3400 <= code <= 0x4DBF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk += 1
        else:
            other += 1
    return max(1, int(cjk * 1.5 + other * 0.25))


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    *,
    extra_text: str = "",
) -> int:
    total = estimate_tokens(extra_text)
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += estimate_tokens(content) + 4
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    total += estimate_tokens(str(block.get("text", "")))
                else:
                    total += 64
            total += 4
    return total


def _short_media_ref(seg: MediaSegment, index: int) -> str:
    if seg.url:
        parsed = urlparse(seg.url)
        name = Path(parsed.path).name
        if name:
            return name[:48]
        return f"url#{index}"
    return f"inline#{index}"


def format_media_index_text(
    text: str,
    segments: list[MediaSegment] | None = None,
) -> str:
    """Replace raw images/files/audio with compact index tags for conversation history."""
    cleaned = (text or "").strip()
    if not segments:
        return cleaned

    tags: list[str] = []
    img_idx = 0
    file_idx = 0
    audio_idx = 0
    for seg in segments:
        if seg.type == "image":
            img_idx += 1
            tags.append(f"[图片索引:{_short_media_ref(seg, img_idx)}]")
        elif seg.type == "file":
            file_idx += 1
            tags.append(f"[文件索引:{_short_media_ref(seg, file_idx)}]")
        elif seg.type == "audio":
            audio_idx += 1
            tags.append(f"[语音索引:{_short_media_ref(seg, audio_idx)}]")

    if not tags:
        return cleaned
    tag_str = " ".join(tags)
    if cleaned and cleaned != "[image]":
        return f"{cleaned} {tag_str}"
    return tag_str


def _fallback_compress_lines(existing_summary: str, messages: list[dict[str, Any]]) -> str:
    """Deterministic fallback summary when no LLM summarizer is configured."""
    parts: list[str] = []
    if existing_summary:
        parts.append(existing_summary.strip())
    for msg in messages:
        role = "用户" if msg.get("role") == "user" else "助手"
        content = str(msg.get("content") or "").replace("\n", " ").strip()
        if len(content) > 80:
            content = content[:80] + "…"
        if content:
            parts.append(f"{role}: {content}")
    joined = "\n".join(parts)
    if len(joined) > 2000:
        joined = "…\n" + joined[-1998:]
    return joined


class UserProfile(Base):
    """Long-term per-user profile & preferences stored in the shared database."""

    __tablename__ = "user_profiles"
    __table_args__ = (
        UniqueConstraint("platform", "user_id", name="uq_user_profile_platform_user"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    favorite_game: Mapped[str | None] = mapped_column(String(32), nullable=True)
    favorite_character: Mapped[str | None] = mapped_column(String(128), nullable=True)
    preferences_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


@dataclass(slots=True)
class UserProfileData:
    platform: str
    user_id: str
    favorite_game: str | None = None
    favorite_character: str | None = None
    preferences: dict[str, Any] = field(default_factory=dict)
    updated_at: datetime | None = None


class ShortTermMemory:
    """Sliding conversation window & rolling summary per (platform, chat_type, channel_id, user_id).

    Supports Redis with sliding TTL (default 12h) and graceful fallback to in-memory storage
    with matching TTL expiration.
    """

    def __init__(
        self,
        *,
        window_size: int = 100,
        redis_url: str = "",
        ttl_seconds: int = 43200,
        clock: Callable[[], float] = time.monotonic,
        redis_client: Any = None,
    ) -> None:
        self.window_size = max(2, int(window_size))
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._clock = clock
        self._store: dict[SessionKey, deque[dict[str, Any]]] = {}
        self._summaries: dict[SessionKey, str] = {}
        self._last_access: dict[SessionKey, float] = {}
        self._redis: Any = redis_client
        self._owns_redis: bool = redis_client is None

        if self._redis is None and redis_url:
            try:
                import redis.asyncio as aioredis  # type: ignore[import-not-found]

                self._redis = aioredis.from_url(redis_url, decode_responses=True)
            except Exception as exc:
                logger.warning(
                    "Redis short-term memory unavailable (%s); falling back to in-memory window.",
                    exc,
                )
                self._redis = None

    @staticmethod
    def _redis_key(key: SessionKey) -> str:
        return f"ggmate:stm:{key[0]}:{key[1]}:{key[2]}:{key[3]}"

    @staticmethod
    def _redis_summary_key(key: SessionKey) -> str:
        return f"ggmate:sum:{key[0]}:{key[1]}:{key[2]}:{key[3]}"

    def _evict_if_expired(self, key: SessionKey) -> None:
        last = self._last_access.get(key)
        if last is not None and (self._clock() - last) > self.ttl_seconds:
            self._store.pop(key, None)
            self._summaries.pop(key, None)
            self._last_access.pop(key, None)

    def _touch(self, key: SessionKey) -> None:
        self._last_access[key] = self._clock()

    async def get_history(self, key: SessionKey) -> list[dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_items = await self._redis.lrange(self._redis_key(key), -self.window_size, -1)
                return [json.loads(item) for item in raw_items]
            except Exception as exc:
                logger.warning("Redis read failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        self._evict_if_expired(key)
        buf = self._store.get(key)
        return list(buf) if buf else []

    async def get_summary(self, key: SessionKey) -> str:
        if self._redis is not None:
            try:
                val = await self._redis.get(self._redis_summary_key(key))
                return str(val) if val else ""
            except Exception as exc:
                logger.warning("Redis summary read failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        self._evict_if_expired(key)
        return self._summaries.get(key, "")

    async def set_summary(self, key: SessionKey, summary: str) -> None:
        cleaned = (summary or "").strip()
        if self._redis is not None:
            try:
                skey = self._redis_summary_key(key)
                if cleaned:
                    await self._redis.set(skey, cleaned, ex=self.ttl_seconds)
                else:
                    await self._redis.delete(skey)
                return
            except Exception as exc:
                logger.warning("Redis summary write failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        if cleaned:
            self._summaries[key] = cleaned
            self._touch(key)
        else:
            self._summaries.pop(key, None)

    async def append(self, key: SessionKey, role: str, content: str) -> None:
        entry = {"role": role, "content": content}
        if self._redis is not None:
            try:
                rkey = self._redis_key(key)
                await self._redis.rpush(rkey, json.dumps(entry, ensure_ascii=False))
                await self._redis.ltrim(rkey, -self.window_size, -1)
                await self._redis.expire(rkey, self.ttl_seconds)
                skey = self._redis_summary_key(key)
                if await self._redis.exists(skey):
                    await self._redis.expire(skey, self.ttl_seconds)
                return
            except Exception as exc:
                logger.warning("Redis write failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        self._evict_if_expired(key)
        buf = self._store.get(key)
        if buf is None:
            buf = deque(maxlen=self.window_size)
            self._store[key] = buf
        buf.append(entry)
        self._touch(key)

    async def replace_history(self, key: SessionKey, entries: list[dict[str, Any]]) -> None:
        trimmed = entries[-self.window_size :]
        if self._redis is not None:
            try:
                rkey = self._redis_key(key)
                await self._redis.delete(rkey)
                if trimmed:
                    for item in trimmed:
                        await self._redis.rpush(rkey, json.dumps(item, ensure_ascii=False))
                    await self._redis.expire(rkey, self.ttl_seconds)
                return
            except Exception as exc:
                logger.warning("Redis replace failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        self._store[key] = deque(trimmed, maxlen=self.window_size)
        self._touch(key)

    async def append_turn(self, key: SessionKey, user_text: str, assistant_text: str) -> None:
        if user_text:
            await self.append(key, "user", user_text)
        if assistant_text:
            await self.append(key, "assistant", assistant_text)

    async def clear(self, key: SessionKey) -> None:
        if self._redis is not None:
            try:
                await self._redis.delete(self._redis_key(key))
                await self._redis.delete(self._redis_summary_key(key))
            except Exception as exc:
                logger.warning("Redis clear failed (%s); clearing local store.", exc)
                self._redis = None
        self._store.pop(key, None)
        self._summaries.pop(key, None)
        self._last_access.pop(key, None)

    async def aclose(self) -> None:
        if self._redis is not None and self._owns_redis:
            with suppress(Exception):
                await self._redis.aclose()
            self._redis = None


class LongTermMemory:
    """Async CRUD on UserProfile + safe read-only view of bound UIDs from AccountStore.

    NEVER exposes decrypted cookies to the LLM or memory prompts.
    """

    def __init__(
        self,
        db: Database,
        account_store: AccountStore | None = None,
    ) -> None:
        self._db = db
        self._account_store = account_store

    @staticmethod
    def _row_to_data(row: UserProfile) -> UserProfileData:
        try:
            prefs = json.loads(row.preferences_json or "{}")
            if not isinstance(prefs, dict):
                prefs = {}
        except json.JSONDecodeError:
            prefs = {}
        return UserProfileData(
            platform=row.platform,
            user_id=row.user_id,
            favorite_game=row.favorite_game,
            favorite_character=row.favorite_character,
            preferences=prefs,
            updated_at=row.updated_at,
        )

    async def get_profile(self, *, platform: str, user_id: str) -> UserProfileData | None:
        async with self._db.session_factory() as session:
            stmt = select(UserProfile).where(
                UserProfile.platform == platform,
                UserProfile.user_id == user_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            return self._row_to_data(row) if row else None

    async def upsert_profile(
        self,
        *,
        platform: str,
        user_id: str,
        favorite_game: str | None = None,
        favorite_character: str | None = None,
        preferences: dict[str, Any] | None = None,
    ) -> UserProfileData:
        async with self._db.session_factory() as session:
            stmt = select(UserProfile).where(
                UserProfile.platform == platform,
                UserProfile.user_id == user_id,
            )
            existing = (await session.execute(stmt)).scalar_one_or_none()
            if existing is None:
                row = UserProfile(
                    platform=platform,
                    user_id=user_id,
                    favorite_game=favorite_game,
                    favorite_character=favorite_character,
                    preferences_json=json.dumps(preferences or {}, ensure_ascii=False),
                )
                session.add(row)
            else:
                if favorite_game is not None:
                    existing.favorite_game = favorite_game
                if favorite_character is not None:
                    existing.favorite_character = favorite_character
                if preferences is not None:
                    try:
                        current_prefs = json.loads(existing.preferences_json or "{}")
                        if not isinstance(current_prefs, dict):
                            current_prefs = {}
                    except json.JSONDecodeError:
                        current_prefs = {}
                    current_prefs.update(preferences)
                    existing.preferences_json = json.dumps(current_prefs, ensure_ascii=False)
                existing.updated_at = datetime.now(UTC)
                row = existing

            await session.commit()
            await session.refresh(row)
            return self._row_to_data(row)

    async def delete_profile(self, *, platform: str, user_id: str) -> bool:
        async with self._db.session_factory() as session:
            stmt = select(UserProfile).where(
                UserProfile.platform == platform,
                UserProfile.user_id == user_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True

    async def get_bound_accounts_summary(
        self, *, platform: str, user_id: str
    ) -> list[dict[str, Any]]:
        """Read bound UIDs from AccountStore without EVER returning cookie contents."""
        if self._account_store is None:
            return []
        records = await self._account_store.get_user_accounts(
            platform=platform, user_id=user_id
        )
        return [
            {
                "game": rec.game,
                "uid": rec.uid,
                "region": rec.region,
                "has_cookie": bool(rec.cookie),
                "auto_checkin": rec.auto_checkin,
                "checkin_streak": rec.checkin_streak,
            }
            for rec in records
        ]


class MemoryManager:
    """Combines short-term sliding history, rolling summary compression, and long-term profile."""

    def __init__(
        self,
        *,
        short_term: ShortTermMemory,
        long_term: LongTermMemory,
        summarizer: SummaryCallback | None = None,
        compress_threshold_tokens: int = 150000,
        keep_recent_messages: int = 10,
        assistant_summary_threshold_chars: int = 600,
        observability: ObservabilityManager | None = None,
    ) -> None:
        self.short_term = short_term
        self.long_term = long_term
        self.summarizer = summarizer
        self.compress_threshold_tokens = max(1000, int(compress_threshold_tokens))
        self.keep_recent_messages = max(2, int(keep_recent_messages))
        self.assistant_summary_threshold_chars = max(0, int(assistant_summary_threshold_chars))
        self.observability = observability or ObservabilityManager()
        self._locks: dict[SessionKey, asyncio.Lock] = {}
        self._epochs: dict[SessionKey, int] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    @classmethod
    def from_config(
        cls,
        config: MemoryConfig,
        db: Database,
        account_store: AccountStore | None = None,
        summarizer: SummaryCallback | None = None,
        observability: ObservabilityManager | None = None,
    ) -> MemoryManager:
        return cls(
            short_term=ShortTermMemory(
                window_size=config.short_term_window,
                redis_url=config.redis_url,
                ttl_seconds=config.ttl_seconds,
            ),
            long_term=LongTermMemory(db=db, account_store=account_store),
            summarizer=summarizer,
            compress_threshold_tokens=config.compress_threshold_tokens,
            keep_recent_messages=config.keep_recent_messages,
            assistant_summary_threshold_chars=config.assistant_summary_threshold_chars,
            observability=observability,
        )

    def _get_lock(self, key: SessionKey) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    def _spawn_background(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def wait_background_tasks(self) -> None:
        if not self._bg_tasks:
            return
        await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)

    @staticmethod
    def make_session_key(
        *, platform: str, chat_type: str, channel_id: str, user_id: str
    ) -> SessionKey:
        return (platform, chat_type, channel_id, user_id)

    async def format_memory_context(self, *, platform: str, user_id: str) -> str:
        lines: list[str] = []
        profile = await self.long_term.get_profile(platform=platform, user_id=user_id)
        if profile is not None:
            if profile.favorite_game:
                lines.append(f"- Favorite game: {profile.favorite_game}")
            if profile.favorite_character:
                lines.append(f"- Favorite character: {profile.favorite_character}")
            if profile.preferences:
                prefs_str = ", ".join(f"{k}={v}" for k, v in profile.preferences.items())
                lines.append(f"- Preferences: {prefs_str}")

        accounts = await self.long_term.get_bound_accounts_summary(
            platform=platform, user_id=user_id
        )
        if accounts:
            acct_parts = [
                f"{a['game']}: UID {a['uid']} ({a['region']}, cookie_bound={'yes' if a['has_cookie'] else 'no'})"
                for a in accounts
            ]
            lines.append("- Bound game accounts: " + "; ".join(acct_parts))

        if not lines:
            return ""
        return "Known user context (trusted system data):\n" + "\n".join(lines)

    async def load_context(
        self,
        *,
        platform: str,
        chat_type: str,
        channel_id: str,
        user_id: str,
        include_short_term: bool = True,
    ) -> tuple[list[dict[str, Any]], str]:
        key = self.make_session_key(
            platform=platform,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
        )
        history = await self.short_term.get_history(key) if include_short_term else []
        summary = await self.short_term.get_summary(key) if include_short_term else ""
        profile_prompt = await self.format_memory_context(platform=platform, user_id=user_id)

        parts: list[str] = []
        if profile_prompt:
            parts.append(profile_prompt)
        if summary:
            parts.append(f"[Earlier Conversation Summary]\n{summary}")
        return history, "\n\n".join(parts)

    async def _summarize_long_assistant_reply(
        self,
        key: SessionKey,
        original_text: str,
        *,
        expected_epoch: int = 0,
        obs_user_id: str | None = None,
        obs_session_id: str | None = None,
        parent_trace_id: str | None = None,
    ) -> None:
        if self.summarizer is None:
            return
        with self.observability.trace(
            "ggmate.memory.summarize_reply",
            user_id=obs_user_id,
            session_id=obs_session_id,
            tags=["memory", "summarize_reply"],
            input={"original_chars": len(original_text)},
            metadata={"parent_trace_id": parent_trace_id},
            detached=True,
        ) as trace_obs:
            try:
                prompt = (
                    "请将以下机器人长回复压缩为 120~200 字的精炼要点摘要，保留核心结论、关键数值、配队/装备建议，"
                    "省略客套话与展开细节：\n\n"
                    f"{original_text}"
                )
                condensed = (await self.summarizer(prompt)).strip()
                if not condensed:
                    trace_obs.update(output={"replaced": False, "reason": "empty_summary"})
                    return
                replacement = f"[长回复摘要] {condensed}"
                async with self._get_lock(key):
                    if self._epochs.get(key, 0) != expected_epoch:
                        trace_obs.update(output={"replaced": False, "reason": "context_reset"})
                        return
                    history = await self.short_term.get_history(key)
                    replaced = False
                    for idx in range(len(history) - 1, -1, -1):
                        if (
                            history[idx].get("role") == "assistant"
                            and history[idx].get("content") == original_text
                        ):
                            history[idx] = {"role": "assistant", "content": replacement}
                            replaced = True
                            break
                    if replaced:
                        await self.short_term.replace_history(key, history)
                trace_obs.update(
                    output={
                        "replaced": replaced,
                        "original_chars": len(original_text),
                        "summary_chars": len(condensed),
                    }
                )
            except Exception as exc:
                logger.warning("Async assistant reply summary failed: %s", exc)
                trace_obs.update(level="WARNING", status_message=str(exc))

    async def _compress_if_needed(
        self,
        key: SessionKey,
        *,
        extra_tokens: int = 0,
        expected_epoch: int = 0,
        obs_user_id: str | None = None,
        obs_session_id: str | None = None,
        parent_trace_id: str | None = None,
    ) -> None:
        async with self._get_lock(key):
            if self._epochs.get(key, 0) != expected_epoch:
                return
            history = await self.short_term.get_history(key)
            if len(history) <= self.keep_recent_messages:
                return
            existing_summary = await self.short_term.get_summary(key)
            total_tokens = (
                estimate_messages_tokens(history, extra_text=existing_summary) + extra_tokens
            )
            if total_tokens <= self.compress_threshold_tokens:
                return
            to_compress = history[: -self.keep_recent_messages]
            snapshot_len = len(history)

        with self.observability.trace(
            "ggmate.memory.compress_history",
            user_id=obs_user_id,
            session_id=obs_session_id,
            tags=["memory", "compress_history"],
            input={
                "estimated_tokens": total_tokens,
                "threshold_tokens": self.compress_threshold_tokens,
                "messages_to_compress": len(to_compress),
                "keep_recent": self.keep_recent_messages,
            },
            metadata={"parent_trace_id": parent_trace_id},
            detached=True,
        ) as trace_obs:
            # Run summarization outside the lock so new incoming messages aren't blocked.
            new_summary = ""
            used_fallback = False
            if self.summarizer is not None:
                try:
                    transcript = "\n".join(
                        f"{'用户' if m.get('role') == 'user' else '助手'}: {m.get('content', '')}"
                        for m in to_compress
                    )
                    prompt = (
                        "请将以下较早的对话记录与已有摘要合并，生成一份简洁连贯的中文上下文摘要（300字以内），"
                        "保留用户前提、关键结论、提到的角色/任务和媒体索引（[图片索引]/[文件索引]），去除寒暄：\n\n"
                        f"【已有摘要】\n{existing_summary or '（无）'}\n\n"
                        f"【新增待压缩对话】\n{transcript}"
                    )
                    new_summary = (await self.summarizer(prompt)).strip()
                except Exception as exc:
                    logger.warning(
                        "Rolling context compression LLM failed (%s); using fallback.", exc
                    )
                    trace_obs.update(level="WARNING", status_message=str(exc))

            if not new_summary:
                used_fallback = True
                new_summary = _fallback_compress_lines(existing_summary, to_compress)

            async with self._get_lock(key):
                if self._epochs.get(key, 0) != expected_epoch:
                    trace_obs.update(output={"aborted": True, "reason": "context_reset"})
                    return
                latest_history = await self.short_term.get_history(key)
                drop_count = len(to_compress)
                # Keep the last keep_recent_messages from snapshot PLUS any newer messages arrived during compression
                if len(latest_history) >= snapshot_len:
                    kept = latest_history[drop_count:]
                else:
                    kept = latest_history[-self.keep_recent_messages :]
                await self.short_term.set_summary(key, new_summary)
                await self.short_term.replace_history(key, kept)

            trace_obs.update(
                output={
                    "used_fallback": used_fallback,
                    "summary_chars": len(new_summary),
                    "kept_messages": len(kept),
                }
            )

    async def save_turn(
        self,
        *,
        platform: str,
        chat_type: str,
        channel_id: str,
        user_id: str,
        user_text: str,
        assistant_text: str,
        user_segments: list[MediaSegment] | None = None,
        extra_tokens: int = 0,
        parent_trace_id: str | None = None,
    ) -> None:
        key = self.make_session_key(
            platform=platform,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
        )
        indexed_user_text = format_media_index_text(user_text, user_segments)
        async with self._get_lock(key):
            epoch = self._epochs.get(key, 0)
            await self.short_term.append_turn(key, indexed_user_text, assistant_text)

        should_summarize_reply = (
            self.assistant_summary_threshold_chars > 0
            and len(assistant_text) > self.assistant_summary_threshold_chars
            and self.summarizer is not None
        )
        obs_user_id = self.observability.build_user_id(platform=platform, user_id=user_id)
        obs_session_id = self.observability.build_session_id(
            platform=platform,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
        )
        resolved_parent_tid = parent_trace_id or self.observability.current_trace_id()

        async def _post_process() -> None:
            if should_summarize_reply:
                await self._summarize_long_assistant_reply(
                    key,
                    assistant_text,
                    expected_epoch=epoch,
                    obs_user_id=obs_user_id,
                    obs_session_id=obs_session_id,
                    parent_trace_id=resolved_parent_tid,
                )
            await self._compress_if_needed(
                key,
                extra_tokens=extra_tokens,
                expected_epoch=epoch,
                obs_user_id=obs_user_id,
                obs_session_id=obs_session_id,
                parent_trace_id=resolved_parent_tid,
            )

        self._spawn_background(_post_process())

    async def clear_context(
        self,
        *,
        platform: str,
        chat_type: str,
        channel_id: str,
        user_id: str,
    ) -> None:
        """Start a fresh conversation: drop short-term history/summary and abort stale background writes."""
        key = self.make_session_key(
            platform=platform,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
        )
        async with self._get_lock(key):
            self._epochs[key] = self._epochs.get(key, 0) + 1
            await self.short_term.clear(key)
