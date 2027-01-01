"""Unattended APScheduler engine: daily HoYoverse auto check-in, reminders, and news feeds."""

from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger
from pydantic import BaseModel, Field
from sqlalchemy import Boolean, DateTime, Integer, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from ggmate.config import NewsFeedConfig, SchedulerConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
    ToolContext,
)
from ggmate.core.plugin_sdk import BasePlugin, command, tool
from ggmate.core.storage import Base, Database
from ggmate.plugins.hoyo_checkin.plugin import HoyoCheckinPlugin

logger = logging.getLogger(__name__)

SummarizerFn = Callable[[str, str], Awaitable[str]]

_DURATION_TOKEN_RE = re.compile(r"(\d+)\s*([smhd])", re.IGNORECASE)
_ATOM_NS = "{http://www.w3.org/2005/Atom}"


def _resolve_timezone(tz_name: str) -> tzinfo:
    """Resolve IANA timezone name with safe fallback when tzdata is absent."""
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        try:
            import pytz  # type: ignore[import-untyped]

            return pytz.timezone(tz_name)
        except Exception:
            logger.warning("Timezone '%s' unavailable; falling back to UTC", tz_name)
            return UTC


def parse_duration(spec: str) -> timedelta | None:
    """Parse duration strings like '30m', '2h', '1d', '1h30m' into a timedelta."""
    cleaned = spec.strip()
    if not cleaned:
        return None
    matches = list(_DURATION_TOKEN_RE.finditer(cleaned))
    if not matches:
        return None
    # Ensure the entire string consists solely of matched duration tokens
    reconstructed = "".join(m.group(0) for m in matches)
    if reconstructed.replace(" ", "") != cleaned.replace(" ", ""):
        return None

    total_seconds = 0
    unit_seconds = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    for m in matches:
        amount = int(m.group(1))
        unit = m.group(2).lower()
        total_seconds += amount * unit_seconds[unit]
    if total_seconds <= 0:
        return None
    return timedelta(seconds=total_seconds)


class ReminderRecord(Base):
    """Persisted user reminder scheduled via /remind or set_reminder tool."""

    __tablename__ = "reminders"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    platform: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    chat_type: Mapped[str] = mapped_column(String(32), nullable=False, default="private")
    channel_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    trigger_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    fired: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
    )


class ReminderInput(BaseModel):
    delay_minutes: int | None = Field(
        default=None,
        ge=1,
        description="Number of minutes from now before triggering the reminder.",
    )
    trigger_at_iso: str | None = Field(
        default=None,
        description="ISO-8601 timestamp (e.g. '2026-05-01T08:00:00+08:00') to trigger the reminder.",
    )
    message: str = Field(..., min_length=1, description="Reminder message to send when triggered.")


def _extract_feed_items(response: httpx.Response) -> list[dict[str, str]]:
    """Parse RSS 2.0, Atom, or JSON feeds into normalized item dicts."""
    content_type = response.headers.get("content-type", "").lower()
    raw_text = response.text.strip()
    if not raw_text:
        return []

    is_json = "json" in content_type or raw_text.startswith("{") or raw_text.startswith("[")
    if is_json:
        data = response.json()
        raw_items: list[Any]
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            raw_items = (
                data.get("items")
                or data.get("entries")
                or data.get("articles")
                or data.get("data")
                or []
            )
        else:
            raw_items = []

        items: list[dict[str, str]] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            link = str(entry.get("url") or entry.get("link") or "").strip()
            title = str(entry.get("title") or "Untitled").strip()
            item_id = str(entry.get("id") or link or title).strip()
            summary = str(
                entry.get("summary")
                or entry.get("description")
                or entry.get("content_text")
                or ""
            ).strip()
            if item_id:
                items.append(
                    {"id": item_id, "title": title, "link": link, "summary": summary}
                )
        return items

    # XML: RSS 2.0 or Atom
    root = ET.fromstring(raw_text)
    items = []

    # RSS 2.0: <rss><channel><item>
    rss_items = root.findall(".//item")
    if rss_items:
        for elem in rss_items:
            title = (elem.findtext("title") or "Untitled").strip()
            link = (elem.findtext("link") or "").strip()
            guid = (elem.findtext("guid") or link or title).strip()
            summary = (elem.findtext("description") or "").strip()
            if guid:
                items.append({"id": guid, "title": title, "link": link, "summary": summary})
        return items

    # Atom: <feed><entry>
    atom_entries = root.findall(f".//{_ATOM_NS}entry") or root.findall(".//entry")
    for elem in atom_entries:
        title = (
            elem.findtext(f"{_ATOM_NS}title") or elem.findtext("title") or "Untitled"
        ).strip()
        link_elem = elem.find(f"{_ATOM_NS}link")
        if link_elem is None:
            link_elem = elem.find("link")
        link = (link_elem.attrib.get("href") or (link_elem.text or "")).strip() if link_elem is not None else ""
        entry_id = (
            elem.findtext(f"{_ATOM_NS}id") or elem.findtext("id") or link or title
        ).strip()
        summary = (
            elem.findtext(f"{_ATOM_NS}summary")
            or elem.findtext("summary")
            or elem.findtext(f"{_ATOM_NS}content")
            or elem.findtext("content")
            or ""
        ).strip()
        if entry_id:
            items.append({"id": entry_id, "title": title, "link": link, "summary": summary})
    return items


class SchedulerEngine:
    """AsyncIO scheduler managing daily check-in cron jobs, reminders, and news feed polling."""

    def __init__(
        self,
        config: SchedulerConfig,
        db: Database,
        bus: EventBus,
        *,
        checkin_plugin: HoyoCheckinPlugin | None = None,
        http_client: httpx.AsyncClient | None = None,
        summarizer: SummarizerFn | None = None,
    ) -> None:
        self.config = config
        self._db = db
        self._bus = bus
        self._checkin_plugin = checkin_plugin
        self._http_client = http_client
        self._owns_http_client = http_client is None
        self._summarizer = summarizer
        self._tz = _resolve_timezone(config.timezone)
        self._scheduler = AsyncIOScheduler(timezone=self._tz)
        self._seen_feed_items: dict[str, set[str]] = {}

    @property
    def scheduler(self) -> AsyncIOScheduler:
        return self._scheduler

    @property
    def running(self) -> bool:
        return bool(self._scheduler.running)

    def _get_http_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=15.0, follow_redirects=True)
            self._owns_http_client = True
        return self._http_client

    async def start(self) -> None:
        """Register configured cron/interval jobs, restore pending reminders, and start scheduler."""
        if not self.config.enabled:
            logger.info("Scheduler is disabled by configuration.")
            return

        if self.config.auto_checkin_cron:
            trigger = CronTrigger.from_crontab(
                self.config.auto_checkin_cron, timezone=self._tz
            )
            self._scheduler.add_job(
                self.run_auto_checkin_job,
                trigger=trigger,
                id="auto_checkin",
                replace_existing=True,
            )

        for feed in self.config.news_feeds:
            self._scheduler.add_job(
                self.poll_news_feed,
                trigger=IntervalTrigger(
                    minutes=max(1, feed.interval_minutes), timezone=self._tz
                ),
                args=[feed],
                id=f"news_feed:{feed.name}",
                replace_existing=True,
            )

        await self._restore_pending_reminders()

        if not self._scheduler.running:
            self._scheduler.start()
            logger.info("SchedulerEngine started (timezone=%s)", self.config.timezone)

    async def stop(self) -> None:
        """Stop APScheduler and close any owned HTTP client."""
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("SchedulerEngine stopped.")
        if self._owns_http_client and self._http_client is not None:
            await self._http_client.aclose()
            self._http_client = None

    async def _restore_pending_reminders(self) -> None:
        async with self._db.session_factory() as session:
            stmt = select(ReminderRecord).where(ReminderRecord.fired.is_(False))
            rows = (await session.execute(stmt)).scalars().all()

        for rec in rows:
            run_date = rec.trigger_at
            if run_date.tzinfo is None:
                run_date = run_date.replace(tzinfo=UTC)
            self._scheduler.add_job(
                self.fire_reminder,
                trigger=DateTrigger(run_date=run_date, timezone=self._tz),
                args=[rec.id],
                id=f"reminder:{rec.id}",
                replace_existing=True,
            )

    async def run_auto_checkin_job(
        self, *, today: str | None = None
    ) -> list[dict[str, Any]]:
        """Run daily check-in for all auto-checkin accounts and notify users via EventBus."""
        if self._checkin_plugin is None:
            logger.debug("Skipping auto check-in job: no HoyoCheckinPlugin attached.")
            return []

        batch_results = await self._checkin_plugin.run_batch_checkin(today=today)
        summaries: list[dict[str, Any]] = []
        success_statuses = {"claimed", "already_claimed"}

        for rec, res in batch_results:
            is_success = res.status in success_statuses
            should_notify = not (self.config.notify_failure_only and is_success)
            notified = False

            if should_notify:
                streak_part = f" (Streak: {res.streak}d)" if res.streak else ""
                text = (
                    f"[Auto Check-in | {res.game.upper()} {res.uid}] "
                    f"{res.status}: {res.message}{streak_part}"
                )
                msg = OutboundMessage(
                    platform=Platform(rec.platform),
                    chat_type=ChatType(rec.chat_type or ChatType.PRIVATE.value),
                    channel_id=rec.channel_id or rec.user_id,
                    user_id=rec.user_id,
                    segments=[MediaSegment.from_text(text)],
                )
                try:
                    await self._bus.send(msg)
                    notified = True
                except LookupError:
                    logger.warning(
                        "Cannot deliver auto check-in notice: adapter '%s' not registered",
                        rec.platform,
                    )

            summaries.append(
                {
                    "platform": rec.platform,
                    "user_id": rec.user_id,
                    "channel_id": rec.channel_id,
                    "chat_type": rec.chat_type,
                    "game": res.game,
                    "uid": res.uid,
                    "status": res.status,
                    "message": res.message,
                    "reward": res.reward,
                    "streak": res.streak,
                    "notified": notified,
                }
            )
        return summaries

    async def schedule_reminder(
        self,
        *,
        platform: Platform | str,
        chat_type: ChatType | str,
        channel_id: str,
        user_id: str,
        message: str,
        trigger_at: datetime,
    ) -> ReminderRecord:
        """Persist a reminder to SQLAlchemy storage and register a DateTrigger job."""
        plat_str = platform.value if isinstance(platform, Platform) else str(platform)
        chat_str = chat_type.value if isinstance(chat_type, ChatType) else str(chat_type)
        aware_trigger = (
            trigger_at.replace(tzinfo=UTC) if trigger_at.tzinfo is None else trigger_at
        )

        record = ReminderRecord(
            platform=plat_str,
            chat_type=chat_str,
            channel_id=channel_id,
            user_id=user_id,
            message=message,
            trigger_at=aware_trigger,
            fired=False,
        )
        async with self._db.session_factory() as session:
            session.add(record)
            await session.commit()
            await session.refresh(record)

        self._scheduler.add_job(
            self.fire_reminder,
            trigger=DateTrigger(run_date=aware_trigger, timezone=self._tz),
            args=[record.id],
            id=f"reminder:{record.id}",
            replace_existing=True,
        )
        return record

    async def fire_reminder(self, reminder_id: int) -> bool:
        """Mark reminder as fired and deliver it to the target channel via EventBus."""
        async with self._db.session_factory() as session:
            record = await session.get(ReminderRecord, reminder_id)
            if record is None or record.fired:
                return False
            record.fired = True
            await session.commit()

        msg = OutboundMessage(
            platform=Platform(record.platform),
            chat_type=ChatType(record.chat_type),
            channel_id=record.channel_id,
            user_id=record.user_id,
            segments=[MediaSegment.from_text(f"Reminder: {record.message}")],
        )
        await self._bus.send(msg)
        return True

    async def poll_news_feed(self, feed: NewsFeedConfig) -> int:
        """Fetch an RSS/Atom/JSON feed, deduplicate seen items, and push new items to targets."""
        client = self._get_http_client()
        response = await client.get(feed.url)
        response.raise_for_status()

        items = _extract_feed_items(response)
        seen = self._seen_feed_items.setdefault(feed.name, set())
        pushed_count = 0

        for item in items:
            dedup_key = item["id"] or item["link"]
            if not dedup_key or dedup_key in seen:
                continue
            seen.add(dedup_key)

            title = item["title"]
            summary = item["summary"]
            if feed.summarize and self._summarizer is not None:
                summary = await self._summarizer(title, summary)

            lines = [f"[{feed.name}] {title}"]
            if summary:
                lines.append(summary)
            if item["link"]:
                lines.append(item["link"])
            text = "\n".join(lines)

            for target in feed.targets:
                plat = Platform(target["platform"])
                chat = ChatType(target.get("chat_type", ChatType.GROUP.value))
                channel_id = target["channel_id"]
                user_id = target.get("user_id")
                msg = OutboundMessage(
                    platform=plat,
                    chat_type=chat,
                    channel_id=channel_id,
                    user_id=user_id,
                    segments=[MediaSegment.from_text(text)],
                )
                await self._bus.send(msg)
            pushed_count += 1

        return pushed_count


class SchedulerPlugin(BasePlugin):
    """Plugin exposing /remind command and set_reminder LLM tool."""

    name = "scheduler"
    version = "1.0.0"
    description = "Timed reminders via #remind command and autonomous set_reminder tool"

    def __init__(
        self,
        registry: Any = None,
        *,
        engine: SchedulerEngine | None = None,
    ) -> None:
        super().__init__(registry)
        self._engine = engine

    def _get_engine(self) -> SchedulerEngine:
        if self._engine is not None:
            return self._engine
        if self.registry and "scheduler" in self.registry.services:
            return self.registry.services["scheduler"]
        raise RuntimeError("SchedulerEngine is not available in PluginRegistry.services")

    @tool(
        name="set_reminder",
        description="Schedule a reminder for the calling user/channel after a delay or at an ISO-8601 timestamp.",
        args_schema=ReminderInput,
    )
    async def tool_set_reminder(
        self, args: ReminderInput, ctx: ToolContext
    ) -> dict[str, Any]:
        engine = self._get_engine()

        if args.trigger_at_iso:
            try:
                trigger_at = datetime.fromisoformat(args.trigger_at_iso)
            except ValueError:
                return {"error": f"Invalid ISO-8601 timestamp: {args.trigger_at_iso}"}
            if trigger_at.tzinfo is None:
                trigger_at = trigger_at.replace(tzinfo=UTC)
        elif args.delay_minutes is not None:
            trigger_at = datetime.now(UTC) + timedelta(minutes=args.delay_minutes)
        else:
            return {"error": "Either 'delay_minutes' or 'trigger_at_iso' must be provided."}

        record = await engine.schedule_reminder(
            platform=ctx.platform,
            chat_type=ctx.chat_type,
            channel_id=ctx.channel_id,
            user_id=ctx.user_id,
            message=args.message,
            trigger_at=trigger_at,
        )
        return {
            "reminder_id": record.id,
            "trigger_at": record.trigger_at.isoformat(),
            "message": record.message,
        }

    @command(
        "remind",
        aliases=("timer",),
        help="Set a timed reminder (e.g., #remind 30m Resin is full, #remind 2h Abyss reset)",
    )
    async def cmd_remind(
        self, event: MessageEvent, args: str, ctx: ToolContext
    ) -> str:
        parts = args.strip().split(maxsplit=1)
        if len(parts) < 2:
            return "Usage: #remind <duration: 30m|2h|1d> <message>"

        duration_str, message = parts[0], parts[1].strip()
        delta = parse_duration(duration_str)
        if delta is None:
            return f"Invalid duration '{duration_str}'. Examples: 10m, 2h, 1d, 1h30m."

        engine = self._get_engine()
        trigger_at = datetime.now(UTC) + delta
        record = await engine.schedule_reminder(
            platform=ctx.platform,
            chat_type=ctx.chat_type,
            channel_id=ctx.channel_id,
            user_id=ctx.user_id,
            message=message,
            trigger_at=trigger_at,
        )
        return (
            f"Reminder #{record.id} scheduled for {record.trigger_at.strftime('%Y-%m-%d %H:%M:%S UTC')}: "
            f"{record.message}"
        )
