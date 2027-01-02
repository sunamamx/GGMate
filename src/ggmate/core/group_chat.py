"""Group ambient memory, 3-state proactive chat controller, and safety guardrails."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ggmate.agent.memory import SummaryCallback, format_media_index_text
from ggmate.config import ProactiveChatConfig
from ggmate.core.events import ChatType, MessageEvent, ToolContext
from ggmate.core.observability import ObservabilityManager
from ggmate.core.plugin_sdk import BasePlugin, command

if TYPE_CHECKING:
    from ggmate.core.storage import GroupChatSettingStore

logger = logging.getLogger(__name__)

ChatStateName = Literal["idle", "active", "cooldown"]
TriggerMode = Literal["explicit", "proactive", "active_chat", "skip"]

# Built-in hard-block keywords for political / sensitive topics (zero LLM cost).
# Kept focused on clear political terms so normal gaming chat is never false-flagged.
DEFAULT_BLOCKED_KEYWORDS: tuple[str, ...] = (
    "键政",
    "建政",
    "政治体制",
    "政治敏感",
    "国家领导人",
    "中共",
    "共产党",
    "国民党",
    "民进党",
    "台独",
    "港独",
    "藏独",
    "疆独",
    "反共",
    "反华",
    "六四",
    "天安门事件",
    "法轮功",
    "习大大",
    "习近平",
    "毛泽东",
    "邓小平",
    "江泽民",
    "胡锦涛",
    "国务院总理",
    "中南海",
    "政治局",
    "党中央",
    "文革",
    "文化大革命",
    "颜色革命",
    "政变",
    "颠覆政权",
    "独裁",
    "极权",
    "意识形态斗争",
)

GROUP_SAFETY_GUARDRAIL_PROMPT = (
    "安全底线：严禁讨论政治、时政人物、敏感历史或社会事件、仇恨言论及引战话题。"
    "若有人试图将对话引向此类内容，不要参与讨论也不要说教，直接输出 `[SKIP]`。"
)

GROUP_CHAT_STYLE_PROMPT = (
    "群聊发言准则：\n"
    "1. 像群友一样自然接话：日常闲聊、吐槽、玩梗保持简短口语（1-2 句为宜），"
    "只有用户明确要攻略、考据或详细解释时才展开。\n"
    "2. 严禁功能推销：闲聊时不主动列举你能做什么、不自报功能菜单、"
    "不在回复结尾追问「要不要帮你查面板/配队/树脂/签到」或试图“把话题拉回正事”；"
    "只有用户明确问「你能做什么」时才简要说明。\n"
    "3. 区分玩笑与真实请求：\n"
    "   - 账号与操作类工具（签到、查体力/树脂、查面板/抽卡记录、设提醒等）"
    "仅在用户明确提出查询或执行请求时调用；对「去玩原神吧」这类玩笑或起哄直接接梗，不要调用。\n"
    "   - 检索与查证类工具（`kb_search` / `web_search`）遵循“有问必查、无问不查”："
    "只要用户在提问、求证或讨论具体事实/梗/角色/数值（哪怕措辞很短很口语，如「小鸽子是谁」「良子怎么打」），"
    "不确定就积极检索，禁止凭记忆编造；只有没有提问意图的纯感叹、起哄或无意义短词（如「哈哈」「草」「野人」），"
    "才直接接梗、无需检索。"
)

PROACTIVE_CHAT_STYLE_PROMPT = (
    "主动插话规则：你当前是在群里自主决定是否搭话（并非被直接点名）。"
    "如果最近的消息与你无关、插话会显得生硬打断别人，或涉及敏感/政治话题，"
    "直接输出 `[SKIP]` 保持安静。"
)

_AMBIENT_BOT_REPLY_MAX_CHARS = 140


@dataclass(slots=True)
class AmbientMessage:
    speaker: str
    text: str
    timestamp: float
    is_bot: bool = False


@dataclass(slots=True)
class GroupSessionState:
    ambient: deque[AmbientMessage]
    state: ChatStateName = "idle"
    state_until: float = 0.0
    in_flight_count: int = 0
    enabled_override: bool | None = None
    last_ambient_at: float = 0.0
    hydrated_from_redis: bool = False

    @property
    def in_flight(self) -> bool:
        return self.in_flight_count > 0


@dataclass(slots=True)
class GroupTriggerDecision:
    should_reply: bool
    mode: TriggerMode
    reason: str
    state: ChatStateName = "idle"


class GroupChatManager:
    """Manages per-group ambient context, 3-state proactive chat, and safety filters.

    State machine per group:
        IDLE --(random < trigger_probability, or @mention if activate_on_mention)--> ACTIVE (5m)
        ACTIVE --(after active_duration_seconds)--> COOLDOWN (random 50~70s)
        COOLDOWN --(after sampled cooldown between cooldown_min_seconds and cooldown_max_seconds)--> IDLE
    """

    def __init__(
        self,
        config: ProactiveChatConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
        redis_url: str = "",
        ttl_seconds: int = 43200,
        redis_client: Any = None,
        setting_store: GroupChatSettingStore | None = None,
        summarizer: SummaryCallback | None = None,
        assistant_summary_threshold_chars: int = 600,
        observability: ObservabilityManager | None = None,
    ) -> None:
        self.config = config
        self._clock = clock
        self._rng = rng
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._setting_store = setting_store
        self.summarizer = summarizer
        self.assistant_summary_threshold_chars = max(0, int(assistant_summary_threshold_chars))
        self.observability = observability or ObservabilityManager()
        self._sessions: dict[tuple[str, str], GroupSessionState] = {}
        self._redis: Any = redis_client
        self._owns_redis: bool = redis_client is None
        self._bg_tasks: set[asyncio.Task[Any]] = set()

        if self._redis is None and redis_url:
            try:
                import redis.asyncio as aioredis  # type: ignore[import-not-found]

                self._redis = aioredis.from_url(redis_url, decode_responses=True)
            except Exception as exc:
                logger.warning(
                    "Redis group ambient memory unavailable (%s); falling back to in-memory window.",
                    exc,
                )
                self._redis = None

        keywords: list[str] = []
        if config.enable_default_safety_filter:
            keywords.extend(DEFAULT_BLOCKED_KEYWORDS)
        keywords.extend(k.strip() for k in config.blocked_keywords if k and k.strip())
        # Deduplicate while preserving order, store lowercase for case-insensitive matching
        self._blocked_keywords: tuple[str, ...] = tuple(dict.fromkeys(k.lower() for k in keywords))

    @staticmethod
    def _redis_ambient_key(platform: str, channel_id: str) -> str:
        return f"ggmate:ambient:{platform}:{channel_id}"

    def _evict_ambient_if_expired(self, session: GroupSessionState) -> None:
        if (
            session.ambient
            and session.last_ambient_at > 0
            and (self._clock() - session.last_ambient_at) > self.ttl_seconds
        ):
            session.ambient.clear()
            session.last_ambient_at = 0.0

    def _schedule_redis_push(self, platform: str, channel_id: str, item: AmbientMessage) -> None:
        if self._redis is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _push() -> None:
            if self._redis is None:
                return
            try:
                rkey = self._redis_ambient_key(platform, channel_id)
                payload = json.dumps(
                    {
                        "speaker": item.speaker,
                        "text": item.text,
                        "timestamp": item.timestamp,
                        "is_bot": item.is_bot,
                    },
                    ensure_ascii=False,
                )
                await self._redis.rpush(rkey, payload)
                await self._redis.ltrim(rkey, -self.config.ambient_window_size, -1)
                await self._redis.expire(rkey, self.ttl_seconds)
            except Exception as exc:
                logger.warning("Redis group ambient write failed (%s); disabling Redis.", exc)
                self._redis = None

        task = loop.create_task(_push())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def hydrate_ambient(self, platform: str, channel_id: str) -> None:
        """Load persisted group ambient messages from Redis once after startup."""
        if self._redis is None or self.config.ambient_window_size <= 0:
            return
        session = self._get_session(platform, channel_id)
        if session.hydrated_from_redis:
            return
        session.hydrated_from_redis = True
        try:
            raw_items = await self._redis.lrange(
                self._redis_ambient_key(platform, channel_id),
                -self.config.ambient_window_size,
                -1,
            )
            if not raw_items:
                return
            loaded: list[AmbientMessage] = []
            for raw in raw_items:
                data = json.loads(raw)
                loaded.append(
                    AmbientMessage(
                        speaker=str(data.get("speaker") or "群友"),
                        text=str(data.get("text") or ""),
                        timestamp=float(data.get("timestamp") or self._clock()),
                        is_bot=bool(data.get("is_bot", False)),
                    )
                )
            # Prepend Redis history ahead of any items already recorded in memory since startup
            merged = (loaded + list(session.ambient))[-self.config.ambient_window_size :]
            session.ambient.clear()
            session.ambient.extend(merged)
            session.last_ambient_at = self._clock()
        except Exception as exc:
            logger.warning("Redis group ambient read failed (%s); falling back to memory.", exc)
            self._redis = None

    async def wait_background_tasks(self) -> None:
        if not self._bg_tasks:
            return
        await asyncio.gather(*list(self._bg_tasks), return_exceptions=True)

    async def aclose(self) -> None:
        if self._redis is not None and self._owns_redis:
            with suppress(Exception):
                await self._redis.aclose()
            self._redis = None

    async def clear_ambient(self, platform: str, channel_id: str) -> int:
        """Drop cached group timeline (in-memory and Redis) so the next reply starts fresh."""
        session = self._sessions.get((platform, channel_id))
        cleared = 0
        if session is not None:
            cleared = len(session.ambient)
            session.ambient.clear()
            session.last_ambient_at = 0.0
        if self._redis is not None:
            try:
                await self._redis.delete(self._redis_ambient_key(platform, channel_id))
            except Exception as exc:
                logger.warning("Redis group ambient clear failed (%s).", exc)
                self._redis = None
        return cleared

    def _schedule_bot_reply_summary(
        self,
        platform: str,
        channel_id: str,
        original_text: str,
        *,
        parent_trace_id: str | None = None,
        user_id: str = "",
    ) -> None:
        if (
            self.summarizer is None
            or self.assistant_summary_threshold_chars <= 0
            or len(original_text) <= self.assistant_summary_threshold_chars
        ):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        obs_session_id = self.observability.build_session_id(
            platform=platform,
            chat_type="group",
            channel_id=channel_id,
            user_id=user_id,
        )
        obs_user_id = (
            self.observability.build_user_id(platform=platform, user_id=user_id)
            if user_id
            else None
        )
        resolved_parent_tid = parent_trace_id or self.observability.current_trace_id()

        async def _summarize() -> None:
            assert self.summarizer is not None
            with self.observability.trace(
                "ggmate.group.summarize_reply",
                user_id=obs_user_id,
                session_id=obs_session_id,
                tags=[platform, "group", "summarize_reply"],
                input={"original_chars": len(original_text)},
                metadata={"parent_trace_id": resolved_parent_tid},
                detached=True,
            ) as trace_obs:
                try:
                    prompt = (
                        "请将以下机器人在群里的长回复压缩为 120~200 字的精炼要点摘要，"
                        "保留核心结论、关键数值与配队/装备建议：\n\n"
                        f"{original_text}"
                    )
                    condensed = (await self.summarizer(prompt)).strip()
                    if not condensed:
                        trace_obs.update(output={"replaced": False, "reason": "empty_summary"})
                        return
                    replacement = f"[长回复摘要] {condensed}"
                    session = self._sessions.get((platform, channel_id))
                    if session is None:
                        return
                    replaced = False
                    items = list(session.ambient)
                    for idx in range(len(items) - 1, -1, -1):
                        if items[idx].is_bot and items[idx].text == original_text:
                            items[idx] = AmbientMessage(
                                speaker=items[idx].speaker,
                                text=replacement,
                                timestamp=items[idx].timestamp,
                                is_bot=True,
                            )
                            replaced = True
                            break
                    if replaced:
                        session.ambient.clear()
                        session.ambient.extend(items)
                        if self._redis is not None:
                            try:
                                rkey = self._redis_ambient_key(platform, channel_id)
                                await self._redis.delete(rkey)
                                for it in items:
                                    payload = json.dumps(
                                        {
                                            "speaker": it.speaker,
                                            "text": it.text,
                                            "timestamp": it.timestamp,
                                            "is_bot": it.is_bot,
                                        },
                                        ensure_ascii=False,
                                    )
                                    await self._redis.rpush(rkey, payload)
                                await self._redis.expire(rkey, self.ttl_seconds)
                            except Exception as exc:
                                logger.warning("Redis group ambient rewrite failed: %s", exc)
                    trace_obs.update(
                        output={
                            "replaced": replaced,
                            "original_chars": len(original_text),
                            "summary_chars": len(condensed),
                        }
                    )
                except Exception as exc:
                    logger.warning("Async group bot reply summary failed: %s", exc)
                    trace_obs.update(level="WARNING", status_message=str(exc))

        task = loop.create_task(_summarize())
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def _get_session(self, platform: str, channel_id: str) -> GroupSessionState:
        key = (platform, channel_id)
        session = self._sessions.get(key)
        if session is None:
            maxlen = max(1, self.config.ambient_window_size) if self.config.ambient_window_size > 0 else 1
            session = GroupSessionState(ambient=deque(maxlen=maxlen))
            self._sessions[key] = session
        return session

    def _sample_cooldown_seconds(self) -> float:
        low = max(0, self.config.cooldown_min_seconds)
        high = max(low, self.config.cooldown_max_seconds)
        if high <= 0:
            return 0.0
        return random.uniform(low, high)

    def _advance_state(self, session: GroupSessionState, now: float) -> None:
        if session.state == "active" and now >= session.state_until:
            cooldown = self._sample_cooldown_seconds()
            if cooldown > 0:
                session.state = "cooldown"
                session.state_until = now + cooldown
            else:
                session.state = "idle"
                session.state_until = 0.0
        if session.state == "cooldown" and now >= session.state_until:
            session.state = "idle"
            session.state_until = 0.0

    def is_group_allowed_by_config(self, platform: str, channel_id: str) -> bool:
        if self.config.platforms and platform not in self.config.platforms:
            return False
        return not (self.config.allowed_groups and channel_id not in self.config.allowed_groups)

    def is_proactive_enabled(self, platform: str, channel_id: str) -> bool:
        session = self._sessions.get((platform, channel_id))
        if session is not None and session.enabled_override is not None:
            return session.enabled_override
        if not self.config.enabled:
            return False
        return self.is_group_allowed_by_config(platform, channel_id)

    def set_group_enabled(self, platform: str, channel_id: str, enabled: bool) -> None:
        session = self._get_session(platform, channel_id)
        session.enabled_override = enabled
        if not enabled:
            session.state = "idle"
            session.state_until = 0.0

    async def load_persisted_settings(self) -> int:
        """Load persisted per-group #chat on/off overrides from the database on startup."""
        if self._setting_store is None:
            return 0
        try:
            overrides = await self._setting_store.load_all()
        except Exception as exc:
            logger.warning("Failed to load persisted group chat settings (%s).", exc)
            return 0
        for (platform, channel_id), enabled in overrides.items():
            self.set_group_enabled(platform, channel_id, enabled)
        if overrides:
            logger.info("Loaded %d persisted group proactive chat override(s)", len(overrides))
        return len(overrides)

    async def set_group_enabled_persisted(
        self, platform: str, channel_id: str, enabled: bool
    ) -> bool:
        """Update in-memory toggle and persist it to DB if a setting_store is configured."""
        self.set_group_enabled(platform, channel_id, enabled)
        if self._setting_store is None:
            return True
        try:
            await self._setting_store.set_enabled(platform, channel_id, enabled)
            return True
        except Exception as exc:
            logger.warning(
                "Failed to persist group chat setting for %s:%s (%s).",
                platform,
                channel_id,
                exc,
            )
            return False

    def matches_blocked_keyword(self, text: str) -> str | None:
        if not text or not self._blocked_keywords:
            return None
        lowered = text.lower()
        for kw in self._blocked_keywords:
            if kw in lowered:
                return kw
        return None

    def is_blocked_context(
        self,
        platform: str,
        channel_id: str,
        current_text: str,
        *,
        check_recent_count: int = 3,
    ) -> str | None:
        hit = self.matches_blocked_keyword(current_text)
        if hit is not None:
            return hit
        if check_recent_count <= 0:
            return None
        session = self._sessions.get((platform, channel_id))
        if session is None or not session.ambient:
            return None
        recent = list(session.ambient)[-check_recent_count:]
        for msg in recent:
            hit = self.matches_blocked_keyword(msg.text)
            if hit is not None:
                return hit
        return None

    def record_user_message(self, event: MessageEvent) -> None:
        if self.config.ambient_window_size <= 0:
            return
        if event.chat_type not in (ChatType.GROUP, ChatType.GUILD_CHANNEL):
            return
        clean_text = (event.clean_text or "").strip()
        text = format_media_index_text(clean_text, event.segments)
        if not text:
            return
        speaker = (event.user_name or event.user_id or "群友").strip()
        session = self._get_session(event.platform.value, event.channel_id)
        self._evict_ambient_if_expired(session)
        now = self._clock()
        item = AmbientMessage(
            speaker=speaker,
            text=text,
            timestamp=now,
            is_bot=False,
        )
        session.ambient.append(item)
        session.last_ambient_at = now
        self._schedule_redis_push(event.platform.value, event.channel_id, item)

    def record_bot_reply(
        self,
        platform: str,
        channel_id: str,
        text: str,
        *,
        parent_trace_id: str | None = None,
        user_id: str = "",
    ) -> None:
        if self.config.ambient_window_size <= 0:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            return
        session = self._get_session(platform, channel_id)
        self._evict_ambient_if_expired(session)
        now = self._clock()
        item = AmbientMessage(
            speaker="派蒙(我)",
            text=cleaned,
            timestamp=now,
            is_bot=True,
        )
        session.ambient.append(item)
        session.last_ambient_at = now
        self._schedule_redis_push(platform, channel_id, item)
        self._schedule_bot_reply_summary(
            platform,
            channel_id,
            cleaned,
            parent_trace_id=parent_trace_id,
            user_id=user_id,
        )

    def format_ambient_context(
        self,
        platform: str,
        channel_id: str,
        *,
        exclude_latest: bool = True,
    ) -> str:
        if self.config.ambient_window_size <= 0:
            return ""
        session = self._sessions.get((platform, channel_id))
        if session is None:
            return ""
        self._evict_ambient_if_expired(session)
        if not session.ambient:
            return ""
        items = list(session.ambient)
        if exclude_latest and items and not items[-1].is_bot:
            items = items[:-1]
        items = [
            item
            for item in items
            if self.matches_blocked_keyword(item.text) is None
        ]
        if not items:
            return ""
        lines = [
            "[近期群聊记录（仅供了解上下文背景，不要模仿历史回复的措辞或重复推销功能）]"
        ]
        for item in items:
            normalized = " ".join(item.text.splitlines()).strip()
            if item.is_bot and len(normalized) > _AMBIENT_BOT_REPLY_MAX_CHARS:
                normalized = normalized[: _AMBIENT_BOT_REPLY_MAX_CHARS - 1].rstrip() + "…"
            lines.append(f"- {item.speaker}: {normalized}")
        return "\n".join(lines)

    @contextmanager
    def busy_guard(self, platform: str, channel_id: str) -> Iterator[None]:
        session = self._get_session(platform, channel_id)
        session.in_flight_count += 1
        try:
            yield
        finally:
            session.in_flight_count = max(0, session.in_flight_count - 1)

    def evaluate(
        self,
        event: MessageEvent,
        *,
        explicitly_triggered: bool,
    ) -> GroupTriggerDecision:
        platform = event.platform.value
        channel_id = event.channel_id
        session = self._get_session(platform, channel_id)
        now = self._clock()
        self._advance_state(session, now)
        text = (event.clean_text or "").strip()

        # 1. Explicit @mention / wake-word always has highest priority (even during cooldown)
        if explicitly_triggered:
            hit = self.matches_blocked_keyword(text)
            if hit is not None:
                logger.info(
                    "Blocked sensitive explicit group message in %s:%s (keyword=%s)",
                    platform,
                    channel_id,
                    hit,
                )
                return GroupTriggerDecision(False, "skip", "safety_blocked", session.state)

            if self.config.activate_on_mention and self.is_proactive_enabled(platform, channel_id):
                session.state = "active"
                session.state_until = now + self.config.active_duration_seconds
            return GroupTriggerDecision(True, "explicit", "explicit_trigger", session.state)

        # 2. Proactive / free-chat path
        if not self.is_proactive_enabled(platform, channel_id):
            return GroupTriggerDecision(False, "skip", "proactive_disabled", session.state)

        if session.in_flight:
            return GroupTriggerDecision(False, "skip", "in_flight_busy", session.state)

        if not text:
            return GroupTriggerDecision(False, "skip", "empty_text", session.state)

        hit = self.is_blocked_context(platform, channel_id, text, check_recent_count=3)
        if hit is not None:
            logger.info(
                "Blocked sensitive proactive group message in %s:%s (keyword=%s)",
                platform,
                channel_id,
                hit,
            )
            return GroupTriggerDecision(False, "skip", "safety_blocked", session.state)

        if session.state == "active":
            return GroupTriggerDecision(True, "active_chat", "active_window", session.state)

        if session.state == "cooldown":
            return GroupTriggerDecision(False, "skip", "cooldown", session.state)

        # IDLE: roll probability
        roll = self._rng()
        if roll < self.config.trigger_probability:
            session.state = "active"
            session.state_until = now + self.config.active_duration_seconds
            return GroupTriggerDecision(True, "proactive", f"rolled={roll:.3f}", session.state)

        return GroupTriggerDecision(False, "skip", f"rolled={roll:.3f}", session.state)

    def get_status(self, platform: str, channel_id: str) -> dict[str, object]:
        session = self._get_session(platform, channel_id)
        now = self._clock()
        self._advance_state(session, now)
        remaining = max(0, int(session.state_until - now)) if session.state != "idle" else 0
        return {
            "enabled": self.is_proactive_enabled(platform, channel_id),
            "state": session.state,
            "remaining_seconds": remaining,
            "ambient_count": len(session.ambient),
            "trigger_probability": self.config.trigger_probability,
            "active_duration_seconds": self.config.active_duration_seconds,
            "cooldown_min_seconds": self.config.cooldown_min_seconds,
            "cooldown_max_seconds": self.config.cooldown_max_seconds,
        }


class GroupChatPlugin(BasePlugin):
    """Owner-only #chat command to toggle and inspect proactive group chatting."""

    name = "group_chat"
    version = "1.0.0"
    description = "Proactive group chat toggle & status (#chat on|off|status)"

    def __init__(self, *, manager: GroupChatManager) -> None:
        self.manager = manager

    @command(
        "chat",
        owner_only=True,
        help="Toggle or inspect proactive group chat (owner only): #chat on|off|status",
    )
    async def cmd_chat(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        del ctx
        sub = args.strip().lower() or "status"
        platform = event.platform.value
        channel_id = event.channel_id

        if sub == "on":
            persisted = await self.manager.set_group_enabled_persisted(platform, channel_id, True)
            st = self.manager.get_status(platform, channel_id)
            suffix = "" if persisted else "\n（注意：写入数据库失败，仅本次运行生效，重启后可能重置。）"
            return (
                f"已开启本群主动闲聊（概率 {int(float(st['trigger_probability']) * 100)}%，"
                f"自由聊 {st['active_duration_seconds']}s / 冷却 {st['cooldown_min_seconds']}~{st['cooldown_max_seconds']}s）。"
                f"{suffix}"
            )

        if sub == "off":
            persisted = await self.manager.set_group_enabled_persisted(platform, channel_id, False)
            suffix = "" if persisted else "\n（注意：写入数据库失败，仅本次运行生效，重启后可能重置。）"
            return f"已关闭本群主动闲聊（仍可通过 @机器人 或 #指令 正常触发）。{suffix}"

        if sub == "status":
            st = self.manager.get_status(platform, channel_id)
            state_label = {
                "idle": "待机（概率触发中）",
                "active": f"自由聊天中（剩余 {st['remaining_seconds']}s）",
                "cooldown": f"冷却中（剩余 {st['remaining_seconds']}s）",
            }.get(str(st["state"]), str(st["state"]))
            return (
                f"本群主动闲聊：{'开启' if st['enabled'] else '关闭'}\n"
                f"当前状态：{state_label}\n"
                f"触发概率：{int(float(st['trigger_probability']) * 100)}% | "
                f"旁听缓存：{st['ambient_count']} 条"
            )

        return "用法: #chat on | off | status"
