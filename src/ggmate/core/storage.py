"""Shared SQLAlchemy 2.0 Async storage (SQLite WAL default + PostgreSQL asyncpg) and encrypted AccountStore."""

from __future__ import annotations

import base64
import hashlib
import json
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


class KBDocument(Base):
    """Canonical source-of-truth table for RAG knowledge base documents (PG / SQLite)."""

    __tablename__ = "kb_documents"

    doc_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    game: Mapped[str] = mapped_column(String(32), nullable=False, default="", index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    entity_name: Mapped[str] = mapped_column(String(256), nullable=False, default="", index=True)
    source: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    source_url: Mapped[str] = mapped_column(String(1024), nullable=False, default="")
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    raw_content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


@dataclass(slots=True)
class KBDocumentRecord:
    doc_id: str
    title: str
    game: str
    category: str
    entity_name: str
    source: str
    source_url: str
    content_hash: str
    raw_content: str
    metadata: dict[str, Any]
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class KBImage(Base):
    """Metadata index for locally stored knowledge-base images (infographics, build cards)."""

    __tablename__ = "kb_images"

    image_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    game: Mapped[str] = mapped_column(String(32), nullable=False, default="", index=True)
    category: Mapped[str] = mapped_column(
        String(64), nullable=False, default="infographic", index=True
    )
    entity_name: Mapped[str] = mapped_column(String(256), nullable=False, default="", index=True)
    aliases: Mapped[str] = mapped_column(Text, nullable=False, default="")
    source: Mapped[str] = mapped_column(String(256), nullable=False, default="")
    version: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(64), nullable=False, default="image/jpeg")
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="", index=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


@dataclass(slots=True)
class KBImageRecord:
    image_id: str
    title: str
    game: str
    category: str
    entity_name: str
    aliases: list[str]
    source: str
    version: str
    file_path: str
    mime_type: str
    file_hash: str
    summary: str
    created_at: datetime
    updated_at: datetime


class PlayerPanelCache(Base):
    """Persistent merged character showcase cache per (game, uid)."""

    __tablename__ = "player_panel_cache"
    __table_args__ = (UniqueConstraint("game", "uid", name="uq_panel_cache_game_uid"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    uid: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    profile_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    characters_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class GroupChatSetting(Base):
    """Persistent per-group proactive chat toggle overrides (#chat on / #chat off)."""

    __tablename__ = "group_chat_settings"
    __table_args__ = (
        UniqueConstraint("platform", "channel_id", name="uq_group_chat_platform_channel"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    channel_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    proactive_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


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


class KBDocumentStore:
    """Persistent canonical store for knowledge base raw documents and metadata."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _to_record(row: KBDocument) -> KBDocumentRecord:
        meta: dict[str, Any] = {}
        if row.metadata_json:
            try:
                parsed = json.loads(row.metadata_json)
                if isinstance(parsed, dict):
                    meta = parsed
            except json.JSONDecodeError:
                meta = {}
        return KBDocumentRecord(
            doc_id=row.doc_id,
            title=row.title,
            game=row.game,
            category=row.category,
            entity_name=row.entity_name,
            source=row.source,
            source_url=row.source_url,
            content_hash=row.content_hash,
            raw_content=row.raw_content,
            metadata=meta,
            chunk_count=row.chunk_count,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def list_hashes(self) -> dict[str, str]:
        """Return `{doc_id: content_hash}` for fast incremental ingestion diffing."""
        async with self._db.session_factory() as session:
            stmt = select(KBDocument.doc_id, KBDocument.content_hash)
            rows = (await session.execute(stmt)).all()
            return {str(doc_id): str(content_hash) for doc_id, content_hash in rows}

    async def upsert_document(
        self,
        *,
        doc_id: str,
        title: str,
        raw_content: str,
        content_hash: str,
        source: str = "",
        source_url: str = "",
        game: str = "",
        category: str = "",
        entity_name: str = "",
        metadata: dict[str, Any] | None = None,
        chunk_count: int = 0,
    ) -> KBDocumentRecord:
        now = datetime.now(UTC)
        meta_str = json.dumps(metadata or {}, ensure_ascii=False)
        async with self._db.session_factory() as session:
            row = await session.get(KBDocument, doc_id)
            if row is None:
                row = KBDocument(
                    doc_id=doc_id,
                    title=title,
                    game=game,
                    category=category,
                    entity_name=entity_name,
                    source=source,
                    source_url=source_url,
                    content_hash=content_hash,
                    raw_content=raw_content,
                    metadata_json=meta_str,
                    chunk_count=chunk_count,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
            else:
                row.title = title
                row.game = game
                row.category = category
                row.entity_name = entity_name
                row.source = source
                row.source_url = source_url
                row.content_hash = content_hash
                row.raw_content = raw_content
                row.metadata_json = meta_str
                row.chunk_count = chunk_count
                row.updated_at = now
            await session.commit()
            await session.refresh(row)
            return self._to_record(row)

    async def get_document(self, doc_id: str) -> KBDocumentRecord | None:
        async with self._db.session_factory() as session:
            row = await session.get(KBDocument, doc_id)
            return self._to_record(row) if row is not None else None

    async def list_documents(
        self,
        *,
        game: str | None = None,
        category: str | None = None,
    ) -> list[KBDocumentRecord]:
        async with self._db.session_factory() as session:
            stmt = select(KBDocument).order_by(KBDocument.doc_id)
            if game:
                stmt = stmt.where(KBDocument.game == game)
            if category:
                stmt = stmt.where(KBDocument.category == category)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_record(r) for r in rows]

    async def delete_document(self, doc_id: str) -> bool:
        async with self._db.session_factory() as session:
            row = await session.get(KBDocument, doc_id)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True


def _parse_aliases(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]


class KBImageStore:
    """Persistent metadata index for locally stored KB images (disk file + DB metadata)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    @staticmethod
    def _to_record(row: KBImage) -> KBImageRecord:
        return KBImageRecord(
            image_id=row.image_id,
            title=row.title,
            game=row.game,
            category=row.category,
            entity_name=row.entity_name,
            aliases=_parse_aliases(row.aliases),
            source=row.source,
            version=row.version,
            file_path=row.file_path,
            mime_type=row.mime_type,
            file_hash=row.file_hash,
            summary=row.summary,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    async def list_hashes(self) -> dict[str, str]:
        """Return `{image_id: file_hash}` for incremental image directory sync."""
        async with self._db.session_factory() as session:
            stmt = select(KBImage.image_id, KBImage.file_hash)
            rows = (await session.execute(stmt)).all()
            return {str(img_id): str(fhash) for img_id, fhash in rows}

    async def upsert_image(
        self,
        *,
        image_id: str,
        title: str,
        file_path: str,
        game: str = "",
        category: str = "infographic",
        entity_name: str = "",
        aliases: list[str] | str = "",
        source: str = "",
        version: str = "",
        mime_type: str = "image/jpeg",
        file_hash: str = "",
        summary: str = "",
    ) -> KBImageRecord:
        now = datetime.now(UTC)
        alias_str = (
            ",".join(a.strip() for a in aliases if a.strip())
            if isinstance(aliases, list)
            else ",".join(_parse_aliases(aliases))
        )
        async with self._db.session_factory() as session:
            row = await session.get(KBImage, image_id)
            if row is None:
                row = KBImage(
                    image_id=image_id,
                    title=title,
                    game=game,
                    category=category,
                    entity_name=entity_name,
                    aliases=alias_str,
                    source=source,
                    version=version,
                    file_path=file_path,
                    mime_type=mime_type,
                    file_hash=file_hash,
                    summary=summary,
                    created_at=now,
                    updated_at=now,
                )
                session.add(row)
            else:
                row.title = title
                row.game = game
                row.category = category
                row.entity_name = entity_name
                if alias_str:
                    row.aliases = alias_str
                if source:
                    row.source = source
                if version:
                    row.version = version
                row.file_path = file_path
                row.mime_type = mime_type
                row.file_hash = file_hash
                if summary:
                    row.summary = summary
                row.updated_at = now
            await session.commit()
            await session.refresh(row)
            return self._to_record(row)

    async def get_image(self, image_id: str) -> KBImageRecord | None:
        async with self._db.session_factory() as session:
            row = await session.get(KBImage, image_id)
            return self._to_record(row) if row is not None else None

    async def list_images(
        self,
        *,
        game: str | None = None,
        category: str | None = None,
    ) -> list[KBImageRecord]:
        async with self._db.session_factory() as session:
            stmt = select(KBImage).order_by(KBImage.updated_at.desc(), KBImage.image_id)
            if game:
                stmt = stmt.where(KBImage.game == game)
            if category:
                stmt = stmt.where(KBImage.category == category)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_record(r) for r in rows]

    async def search_images(
        self,
        query: str,
        *,
        game: str | None = None,
        limit: int = 3,
    ) -> list[KBImageRecord]:
        """Match images by entity name, aliases, title, image_id, source, or summary."""
        q = query.strip().lower()
        if not q or limit <= 0:
            return []
        records = await self.list_images(game=game)
        scored: list[tuple[int, KBImageRecord]] = []
        for rec in records:
            entity_l = rec.entity_name.lower()
            aliases_l = [a.lower() for a in rec.aliases]
            title_l = rec.title.lower()
            id_l = rec.image_id.lower()
            summary_l = rec.summary.lower()
            source_l = rec.source.lower()

            score = 0
            if q in (entity_l, id_l) or q in aliases_l:
                score = 100
            elif (
                (entity_l and (q in entity_l or (len(entity_l) >= 2 and entity_l in q)))
                or any(q in a or (len(a) >= 2 and a in q) for a in aliases_l)
            ):
                score = 80
            elif q in title_l or q in id_l:
                score = 60
            elif q in summary_l or q in source_l:
                score = 40

            if score > 0:
                scored.append((score, rec))

        scored.sort(key=lambda item: (item[0], item[1].updated_at), reverse=True)
        return [rec for _, rec in scored[:limit]]

    async def delete_image(self, image_id: str) -> bool:
        async with self._db.session_factory() as session:
            row = await session.get(KBImage, image_id)
            if row is None:
                return False
            await session.delete(row)
            await session.commit()
            return True


class PanelCacheStore:
    """Persist and merge player character showcase data across refreshes (like Miao-Plugin)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def merge_panel(self, panel: dict[str, Any]) -> dict[str, Any]:
        """Merge newly fetched showcase characters with cached history and return merged panel."""
        game = str(panel.get("game", "genshin"))
        uid = str(panel.get("uid", ""))
        if not uid:
            return panel

        profile = {
            "nickname": panel.get("nickname", "Unknown"),
            "level": panel.get("level", 0),
            "world_level": panel.get("world_level", 0),
            "signature": panel.get("signature", ""),
            "abyss": panel.get("abyss", ""),
            "source": panel.get("source", ""),
            "fetched_at": panel.get("fetched_at", datetime.now(UTC).isoformat()),
        }
        incoming_chars = panel.get("characters") or []
        updated_ids: list[str] = []

        async with self._db.session_factory() as session:
            stmt = select(PlayerPanelCache).where(
                PlayerPanelCache.game == game,
                PlayerPanelCache.uid == uid,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            existing_map: dict[str, dict[str, Any]] = {}
            if row is not None:
                try:
                    loaded = json.loads(row.characters_json)
                    if isinstance(loaded, dict):
                        existing_map = loaded
                except json.JSONDecodeError:
                    existing_map = {}

            for ch in incoming_chars:
                cid = str(ch.get("id") or "")
                if not cid:
                    continue
                updated_ids.append(cid)
                existing_map[cid] = ch

            chars_serialized = json.dumps(existing_map, ensure_ascii=False)
            profile_serialized = json.dumps(profile, ensure_ascii=False)
            now = datetime.now(UTC)

            if row is None:
                row = PlayerPanelCache(
                    game=game,
                    uid=uid,
                    profile_json=profile_serialized,
                    characters_json=chars_serialized,
                    updated_at=now,
                )
                session.add(row)
            else:
                row.profile_json = profile_serialized
                row.characters_json = chars_serialized
                row.updated_at = now
            await session.commit()

        # Keep newly updated characters first, followed by previously cached ones
        ordered_chars: list[dict[str, Any]] = []
        seen: set[str] = set()
        for cid in updated_ids:
            if cid in existing_map and cid not in seen:
                ordered_chars.append(existing_map[cid])
                seen.add(cid)
        for cid, ch in existing_map.items():
            if cid not in seen:
                ordered_chars.append(ch)
                seen.add(cid)

        merged = dict(panel)
        merged["characters"] = ordered_chars
        merged["updated_ids"] = updated_ids
        return merged

    async def get_cached_panel(self, game: str, uid: str) -> dict[str, Any] | None:
        async with self._db.session_factory() as session:
            stmt = select(PlayerPanelCache).where(
                PlayerPanelCache.game == game,
                PlayerPanelCache.uid == uid,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None
            profile = json.loads(row.profile_json) if row.profile_json else {}
            char_map = json.loads(row.characters_json) if row.characters_json else {}
            return {
                "game": game,
                "uid": uid,
                **profile,
                "characters": list(char_map.values()),
                "updated_ids": [],
            }


class GroupChatSettingStore:
    """Persist per-group proactive chat overrides (#chat on / #chat off) across restarts."""

    def __init__(self, db: Database) -> None:
        self._db = db

    async def load_all(self) -> dict[tuple[str, str], bool]:
        async with self._db.session_factory() as session:
            rows = (await session.execute(select(GroupChatSetting))).scalars().all()
            return {(row.platform, row.channel_id): bool(row.proactive_enabled) for row in rows}

    async def set_enabled(self, platform: str, channel_id: str, enabled: bool) -> None:
        now = datetime.now(UTC)
        async with self._db.session_factory() as session:
            stmt = select(GroupChatSetting).where(
                GroupChatSetting.platform == platform,
                GroupChatSetting.channel_id == channel_id,
            )
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                row = GroupChatSetting(
                    platform=platform,
                    channel_id=channel_id,
                    proactive_enabled=bool(enabled),
                    updated_at=now,
                )
                session.add(row)
            else:
                row.proactive_enabled = bool(enabled)
                row.updated_at = now
            await session.commit()
