"""Shared SQLAlchemy 2.0 Async storage (SQLite WAL default + PostgreSQL asyncpg) and encrypted AccountStore."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import Boolean, DateTime, Integer, String, Text, UniqueConstraint, event, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Shared declarative base across plugins, memory, and scheduler."""


class AccountBinding(Base):
    """Maps (platform, user_id, game) -> bound UID, region, and Fernet-encrypted cookies."""

    __tablename__ = "account_bindings"
    __table_args__ = (
        UniqueConstraint("platform", "user_id", "game", name="uq_account_platform_user_game"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    channel_id: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    chat_type: Mapped[str] = mapped_column(String(32), nullable=False, default="private")
    game: Mapped[str] = mapped_column(String(32), nullable=False)  # "genshin" | "hsr"
    uid: Mapped[str] = mapped_column(String(32), nullable=False)
    region: Mapped[str] = mapped_column(String(8), nullable=False, default="cn")  # "cn" | "os"
    encrypted_cookie: Mapped[str | None] = mapped_column(Text, nullable=True)
    auto_checkin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    checkin_streak: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_checkin_date: Mapped[str | None] = mapped_column(String(16), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


@dataclass(slots=True)
class AccountRecord:
    platform: str
    user_id: str
    channel_id: str
    chat_type: str
    game: str
    uid: str
    region: str
    cookie: str | None
    auto_checkin: bool
    checkin_streak: int
    last_checkin_date: str | None


def _build_fernet(secret_key: str) -> Fernet:
    """Build a Fernet instance from either a valid Fernet key or an arbitrary passphrase."""
    raw = secret_key.encode("utf-8")
    try:
        return Fernet(raw)
    except (ValueError, TypeError):
        digest = hashlib.sha256(raw).digest()
        return Fernet(base64.urlsafe_b64encode(digest))


def detect_region_from_uid(uid: str) -> str:
    """Detect HoYoverse region ('cn' vs 'os') from UID prefix."""
    cleaned = uid.strip()
    if cleaned and cleaned[0] in {"6", "7", "8", "9"}:
        return "os"
    return "cn"


class Database:
    """Shared async database manager supporting SQLite (WAL) and PostgreSQL (asyncpg)."""

    def __init__(self, database_url: str, *, echo: bool = False) -> None:
        self.database_url = database_url
        self._is_sqlite = database_url.startswith("sqlite")
        if self._is_sqlite:
            self._ensure_sqlite_parent_dir(database_url)

        connect_args: dict[str, Any] = {}
        if self._is_sqlite:
            connect_args["check_same_thread"] = False

        self.engine: AsyncEngine = create_async_engine(
            database_url,
            echo=echo,
            future=True,
            connect_args=connect_args,
        )

        if self._is_sqlite:
            @event.listens_for(self.engine.sync_engine, "connect")
            def _set_sqlite_pragma(dbapi_conn: Any, _conn_record: Any) -> None:
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA synchronous=NORMAL")
                cursor.close()

        self.session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            self.engine,
            expire_on_commit=False,
        )

    @staticmethod
    def _ensure_sqlite_parent_dir(database_url: str) -> None:
        if ":memory:" in database_url:
            return
        # Handle sqlite+aiosqlite:///./data/ggmate.db or sqlite+aiosqlite:///C:/...
        parts = database_url.split("///", 1)
        if len(parts) == 2 and parts[1]:
            db_path = Path(parts[1])
            if db_path.parent and str(db_path.parent) not in {".", ""}:
                db_path.parent.mkdir(parents=True, exist_ok=True)

    async def init_db(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()


class AccountStore:
    """Encrypted storage for user game UID bindings and HoYoverse check-in cookies."""

    def __init__(self, db: Database, secret_key: str) -> None:
        self._db = db
        self._fernet = _build_fernet(secret_key)

    def encrypt_cookie(self, cookie: str) -> str:
        return self._fernet.encrypt(cookie.encode("utf-8")).decode("utf-8")

    def decrypt_cookie(self, encrypted_cookie: str | None) -> str | None:
        if not encrypted_cookie:
            return None
        try:
            return self._fernet.decrypt(encrypted_cookie.encode("utf-8")).decode("utf-8")
        except InvalidToken:
            return None

    def _to_record(self, row: AccountBinding) -> AccountRecord:
        return AccountRecord(
            platform=row.platform,
            user_id=row.user_id,
            channel_id=row.channel_id,
            chat_type=row.chat_type,
            game=row.game,
            uid=row.uid,
            region=row.region,
            cookie=self.decrypt_cookie(row.encrypted_cookie),
            auto_checkin=row.auto_checkin,
            checkin_streak=row.checkin_streak,
            last_checkin_date=row.last_checkin_date,
        )

    async def bind_account(
        self,
        *,
        platform: str,
        user_id: str,
        game: str,
        uid: str,
        cookie: str | None = None,
        region: str | None = None,
        channel_id: str = "",
        chat_type: str = "private",
        auto_checkin: bool = True,
    ) -> AccountRecord:
        resolved_region = region or detect_region_from_uid(uid)
        enc_cookie = self.encrypt_cookie(cookie) if cookie else None

        async with self._db.session_factory() as session:
            stmt = select(AccountBinding).where(
                AccountBinding.platform == platform,
                AccountBinding.user_id == user_id,
                AccountBinding.game == game,
            )
            existing = (await session.execute(stmt)).scalar_one_or_none()
            if existing is None:
                row = AccountBinding(
                    platform=platform,
                    user_id=user_id,
                    channel_id=channel_id or user_id,
                    chat_type=chat_type,
                    game=game,
                    uid=uid,
                    region=resolved_region,
                    encrypted_cookie=enc_cookie,
                    auto_checkin=auto_checkin,
                )
                session.add(row)
            else:
                existing.uid = uid
                existing.region = resolved_region
                if cookie is not None:
                    existing.encrypted_cookie = enc_cookie
                if channel_id:
                    existing.channel_id = channel_id
                existing.chat_type = chat_type
                existing.auto_checkin = auto_checkin
                existing.updated_at = datetime.now(UTC)
                row = existing

            await session.commit()
            await session.refresh(row)
            return self._to_record(row)

    async def get_account(
        self, *, platform: str, user_id: str, game: str
    ) -> AccountRecord | None:
        async with self._db.session_factory() as session:
            stmt = select(AccountBinding).where(
                AccountBinding.platform == platform,
                AccountBinding.user_id == user_id,
                AccountBinding.game == game,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            return self._to_record(row) if row else None

    async def get_user_accounts(
        self, *, platform: str, user_id: str
    ) -> list[AccountRecord]:
        async with self._db.session_factory() as session:
            stmt = select(AccountBinding).where(
                AccountBinding.platform == platform,
                AccountBinding.user_id == user_id,
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_record(r) for r in rows]

    async def list_auto_checkin_accounts(self) -> list[AccountRecord]:
        async with self._db.session_factory() as session:
            stmt = select(AccountBinding).where(
                AccountBinding.auto_checkin.is_(True),
                AccountBinding.encrypted_cookie.is_not(None),
            )
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_record(r) for r in rows]

    async def update_checkin_status(
        self,
        *,
        platform: str,
        user_id: str,
        game: str,
        checkin_date: str,
        streak: int,
    ) -> None:
        async with self._db.session_factory() as session:
            stmt = select(AccountBinding).where(
                AccountBinding.platform == platform,
                AccountBinding.user_id == user_id,
                AccountBinding.game == game,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is not None:
                row.last_checkin_date = checkin_date
                row.checkin_streak = streak
                row.updated_at = datetime.now(UTC)
                await session.commit()

    async def unbind_account(self, *, platform: str, user_id: str, game: str) -> bool:
        async with self._db.session_factory() as session:
            stmt = select(AccountBinding).where(
                AccountBinding.platform == platform,
                AccountBinding.user_id == user_id,
                AccountBinding.game == game,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True
