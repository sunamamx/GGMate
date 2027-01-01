"""Short-term sliding-window memory and long-term SQLAlchemy user profile memory."""

from __future__ import annotations

import json
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint, select
from sqlalchemy.orm import Mapped, mapped_column

from ggmate.config import MemoryConfig
from ggmate.core.storage import AccountStore, Base, Database

logger = logging.getLogger(__name__)

SessionKey = tuple[str, str, str, str]  # (platform, chat_type, channel_id, user_id)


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
    """Sliding conversation window per (platform, chat_type, channel_id, user_id).

    Defaults to in-memory storage; supports optional Redis URL with graceful fallback
    if ``redis`` is not installed or unavailable.
    """

    def __init__(self, *, window_size: int = 12, redis_url: str = "") -> None:
        self.window_size = max(2, int(window_size))
        self._store: dict[SessionKey, deque[dict[str, Any]]] = {}
        self._redis: Any = None

        if redis_url:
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

    async def get_history(self, key: SessionKey) -> list[dict[str, Any]]:
        if self._redis is not None:
            try:
                raw_items = await self._redis.lrange(self._redis_key(key), -self.window_size, -1)
                return [json.loads(item) for item in raw_items]
            except Exception as exc:
                logger.warning("Redis read failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        buf = self._store.get(key)
        return list(buf) if buf else []

    async def append(self, key: SessionKey, role: str, content: str) -> None:
        entry = {"role": role, "content": content}
        if self._redis is not None:
            try:
                rkey = self._redis_key(key)
                await self._redis.rpush(rkey, json.dumps(entry, ensure_ascii=False))
                await self._redis.ltrim(rkey, -self.window_size, -1)
                return
            except Exception as exc:
                logger.warning("Redis write failed (%s); falling back to in-memory store.", exc)
                self._redis = None

        buf = self._store.get(key)
        if buf is None:
            buf = deque(maxlen=self.window_size)
            self._store[key] = buf
        buf.append(entry)

    async def append_turn(self, key: SessionKey, user_text: str, assistant_text: str) -> None:
        if user_text:
            await self.append(key, "user", user_text)
        if assistant_text:
            await self.append(key, "assistant", assistant_text)

    async def clear(self, key: SessionKey) -> None:
        if self._redis is not None:
            try:
                await self._redis.delete(self._redis_key(key))
            except Exception as exc:
                logger.warning("Redis clear failed (%s); clearing local store.", exc)
                self._redis = None
        self._store.pop(key, None)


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
    """Combines short-term sliding history and long-term user profile / bound UID context."""

    def __init__(
        self,
        *,
        short_term: ShortTermMemory,
        long_term: LongTermMemory,
    ) -> None:
        self.short_term = short_term
        self.long_term = long_term

    @classmethod
    def from_config(
        cls,
        config: MemoryConfig,
        db: Database,
        account_store: AccountStore | None = None,
    ) -> MemoryManager:
        return cls(
            short_term=ShortTermMemory(
                window_size=config.short_term_window,
                redis_url=config.redis_url,
            ),
            long_term=LongTermMemory(db=db, account_store=account_store),
        )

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
    ) -> tuple[list[dict[str, Any]], str]:
        key = self.make_session_key(
            platform=platform,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
        )
        history = await self.short_term.get_history(key)
        memory_prompt = await self.format_memory_context(platform=platform, user_id=user_id)
        return history, memory_prompt

    async def save_turn(
        self,
        *,
        platform: str,
        chat_type: str,
        channel_id: str,
        user_id: str,
        user_text: str,
        assistant_text: str,
    ) -> None:
        key = self.make_session_key(
            platform=platform,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
        )
        await self.short_term.append_turn(key, user_text, assistant_text)
