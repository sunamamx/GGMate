"""Group ambient memory, 3-state proactive chat controller, and safety guardrails."""

from __future__ import annotations

import logging
import random
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

from ggmate.config import ProactiveChatConfig
from ggmate.core.events import ChatType, MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command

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
    "Safety guardrail: Strictly avoid discussing politics, current political affairs, "
    "political figures, sensitive historical/social incidents, hate speech, or flame wars. "
    "If anyone tries to steer the conversation toward politics or sensitive topics, do NOT "
    "engage or lecture—simply output `[SKIP]`."
)

PROACTIVE_CHAT_STYLE_PROMPT = (
    "You are casually chatting with friends in a QQ group (not answering a formal support ticket). "
    "Keep your reply short, natural, and conversational (1-2 sentences). Do not write long essays "
    "unless someone specifically asks for a guide. If the recent messages are unrelated to you, "
    "awkward to butt into, or touch any sensitive/political topic, output `[SKIP]` to stay quiet."
)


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
        ACTIVE --(after active_duration_seconds)--> COOLDOWN (2m)
        COOLDOWN --(after cooldown_duration_seconds)--> IDLE
    """

    def __init__(
        self,
        config: ProactiveChatConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.config = config
        self._clock = clock
        self._rng = rng
        self._sessions: dict[tuple[str, str], GroupSessionState] = {}

        keywords: list[str] = []
        if config.enable_default_safety_filter:
            keywords.extend(DEFAULT_BLOCKED_KEYWORDS)
        keywords.extend(k.strip() for k in config.blocked_keywords if k and k.strip())
        # Deduplicate while preserving order, store lowercase for case-insensitive matching
        self._blocked_keywords: tuple[str, ...] = tuple(dict.fromkeys(k.lower() for k in keywords))

    def _get_session(self, platform: str, channel_id: str) -> GroupSessionState:
        key = (platform, channel_id)
        session = self._sessions.get(key)
        if session is None:
            maxlen = max(1, self.config.ambient_window_size) if self.config.ambient_window_size > 0 else 1
            session = GroupSessionState(ambient=deque(maxlen=maxlen))
            self._sessions[key] = session
        return session

    def _advance_state(self, session: GroupSessionState, now: float) -> None:
        if session.state == "active" and now >= session.state_until:
            if self.config.cooldown_duration_seconds > 0:
                session.state = "cooldown"
                session.state_until = now + self.config.cooldown_duration_seconds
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
        text = (event.clean_text or event.raw_text or "").strip()
        if not text:
            return
        speaker = (event.user_name or event.user_id or "群友").strip()
        session = self._get_session(event.platform.value, event.channel_id)
        session.ambient.append(
            AmbientMessage(
                speaker=speaker,
                text=text,
                timestamp=self._clock(),
                is_bot=False,
            )
        )

    def record_bot_reply(self, platform: str, channel_id: str, text: str) -> None:
        if self.config.ambient_window_size <= 0:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            return
        session = self._get_session(platform, channel_id)
        session.ambient.append(
            AmbientMessage(
                speaker="GGMate(我)",
                text=cleaned,
                timestamp=self._clock(),
                is_bot=True,
            )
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
        if session is None or not session.ambient:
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
        lines = ["[Recent Group Chat Context (for background awareness)]"]
        for item in items:
            lines.append(f"- {item.speaker}: {item.text}")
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
        text = (event.clean_text or event.raw_text or "").strip()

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
            "cooldown_duration_seconds": self.config.cooldown_duration_seconds,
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
            self.manager.set_group_enabled(platform, channel_id, True)
            st = self.manager.get_status(platform, channel_id)
            return (
                f"已开启本群主动闲聊（概率 {int(float(st['trigger_probability']) * 100)}%，"
                f"自由聊 {st['active_duration_seconds']}s / 冷却 {st['cooldown_duration_seconds']}s）。"
            )

        if sub == "off":
            self.manager.set_group_enabled(platform, channel_id, False)
            return "已关闭本群主动闲聊（仍可通过 @机器人 或 #指令 正常触发）。"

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
