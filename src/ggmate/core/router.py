"""Hybrid Router: fast-path command matching + group AI trigger policy + autonomous AI fallback."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ggmate.config import RouterConfig
from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, ToolContext
from ggmate.core.group_chat import GroupChatManager
from ggmate.core.guard import Guard
from ggmate.core.observability import ObservabilityManager
from ggmate.core.plugin_sdk import PluginRegistry

logger = logging.getLogger(__name__)

AIFallbackHandler = Callable[[MessageEvent, ToolContext], Awaitable[OutboundMessage | None]]


class HybridRouter:
    """Routes fast-path commands directly (zero LLM cost) and delegates natural language to AI."""

    def __init__(
        self,
        config: RouterConfig,
        registry: PluginRegistry,
        guard: Guard,
        ai_fallback_handler: AIFallbackHandler | None = None,
        group_chat: GroupChatManager | None = None,
        observability: ObservabilityManager | None = None,
    ) -> None:
        self._config = config
        self._registry = registry
        self._guard = guard
        self.ai_fallback_handler = ai_fallback_handler
        self.group_chat = group_chat
        self.observability = observability or ObservabilityManager()

    def _strip_prefix(self, text: str) -> tuple[bool, str]:
        stripped = text.strip()
        for prefix in self._config.command_prefixes:
            if stripped.startswith(prefix):
                return True, stripped[len(prefix) :].strip()
        return False, stripped

    def _should_trigger_group_ai(self, event: MessageEvent) -> bool:
        trigger = self._config.group_ai_trigger
        if not trigger.require_mention:
            return True
        if event.is_mentioned:
            return True
        lower_text = event.clean_text.lower()
        return any(word.lower() in lower_text for word in trigger.wake_words)

    @staticmethod
    def _summarize_outbound(reply: OutboundMessage | None) -> dict[str, Any]:
        if reply is None:
            return {"replied": False, "text_chars": 0, "image_count": 0}
        text = reply.text or ""
        image_count = sum(1 for seg in reply.segments if seg.type == "image")
        return {
            "replied": True,
            "text_preview": text[:300],
            "text_chars": len(text),
            "image_count": image_count,
        }

    async def route(self, event: MessageEvent) -> OutboundMessage | None:
        ctx = ToolContext(
            platform=event.platform,
            chat_type=event.chat_type,
            channel_id=event.channel_id,
            user_id=event.user_id,
            bot_id=event.bot_id,
            is_owner=self._guard.is_owner(event.user_id),
        )
        obs = self.observability
        obs_user_id = obs.build_user_id(platform=event.platform.value, user_id=event.user_id)
        obs_session_id = obs.build_session_id(
            platform=event.platform.value,
            chat_type=event.chat_type.value,
            channel_id=event.channel_id,
            user_id=event.user_id,
        )

        has_prefix, body = self._strip_prefix(event.clean_text)

        # 1. Fast-path command matching (requires configured prefix)
        if has_prefix and body:
            for cmd in self._registry.commands:
                match = cmd.pattern.match(body)
                if match is None:
                    continue

                if cmd.owner_only and not ctx.is_owner:
                    return OutboundMessage.reply_text(
                        event, "Permission denied: this command is restricted to bot owners."
                    )

                if cmd.private_only and event.chat_type != ChatType.PRIVATE:
                    return OutboundMessage.reply_text(
                        event,
                        f"For your security, '#{cmd.name}' can only be used in a private chat.",
                    )

                args_text = match.group(1)
                if args_text is None:
                    # Suffix-style match (e.g. '#火神面板'): combine named groups.
                    args_text = " ".join(v for v in match.groupdict().values() if v)
                args_text = (args_text or "").strip()
                assert cmd.handler is not None

                if obs.config.trace_commands:
                    with (
                        obs.trace(
                            "ggmate.turn",
                            user_id=obs_user_id,
                            session_id=obs_session_id,
                            tags=[event.platform.value, event.chat_type.value, "command", cmd.name],
                            input={
                                "text": event.clean_text,
                                "command": cmd.name,
                                "args": args_text,
                            },
                            metadata={
                                "event_id": event.event_id,
                                "bot_id": event.bot_id,
                                "is_owner": ctx.is_owner,
                            },
                        ) as trace_obs,
                        obs.span(
                            f"command.{cmd.name}",
                            input={"args": args_text},
                        ) as cmd_obs,
                    ):
                        try:
                            result = await cmd.handler(event, args_text, ctx)
                        except Exception as exc:
                            cmd_obs.update(level="ERROR", status_message=str(exc))
                            trace_obs.update(level="ERROR", status_message=str(exc))
                            raise
                        if result is None:
                            outbound: OutboundMessage | None = None
                        elif isinstance(result, OutboundMessage):
                            outbound = result
                        else:
                            outbound = OutboundMessage.reply_text(event, str(result))
                        summary = self._summarize_outbound(outbound)
                        cmd_obs.update(output=summary)
                        trace_obs.update(output=summary)
                        return outbound

                result = await cmd.handler(event, args_text, ctx)
                if result is None:
                    return None
                if isinstance(result, OutboundMessage):
                    return result
                return OutboundMessage.reply_text(event, str(result))

        # 2. Natural-language AI fallback with group trigger gating & proactive chat
        if event.chat_type in (ChatType.GROUP, ChatType.GUILD_CHANNEL):
            explicit = self._should_trigger_group_ai(event)
            if self.group_chat is not None:
                await self.group_chat.hydrate_ambient(event.platform.value, event.channel_id)
                self.group_chat.record_user_message(event)
                decision = self.group_chat.evaluate(event, explicitly_triggered=explicit)
                if not decision.should_reply:
                    if obs.config.trace_ignored_group_messages:
                        with obs.trace(
                            "ggmate.turn",
                            user_id=obs_user_id,
                            session_id=obs_session_id,
                            tags=[event.platform.value, event.chat_type.value, "ignored"],
                            input={"text": event.clean_text},
                            metadata={
                                "event_id": event.event_id,
                                "explicit": explicit,
                                "decision_reason": decision.reason,
                            },
                        ) as ignored_obs:
                            ignored_obs.update(output={"replied": False, "reason": decision.reason})
                    return None
                if self.ai_fallback_handler is None:
                    return None
                event.raw_payload["_ggmate_chat_mode"] = decision.mode
                with obs.trace(
                    "ggmate.turn",
                    user_id=obs_user_id,
                    session_id=obs_session_id,
                    tags=[event.platform.value, event.chat_type.value, decision.mode or "group"],
                    input={
                        "text": event.clean_text,
                        "user_name": event.user_name,
                        "media_count": sum(1 for s in event.segments if s.type != "text"),
                    },
                    metadata={
                        "event_id": event.event_id,
                        "bot_id": event.bot_id,
                        "chat_mode": decision.mode,
                        "explicit": explicit,
                        "decision_reason": decision.reason,
                        "is_owner": ctx.is_owner,
                    },
                ) as trace_obs:
                    with obs.span(
                        "group_chat.evaluate",
                        input={"explicit": explicit},
                    ) as eval_obs:
                        eval_obs.update(
                            output={
                                "should_reply": decision.should_reply,
                                "mode": decision.mode,
                                "reason": decision.reason,
                            }
                        )
                    with self.group_chat.busy_guard(event.platform.value, event.channel_id):
                        reply = await self.ai_fallback_handler(event, ctx)
                    summary = self._summarize_outbound(reply)
                    trace_obs.update(
                        output=summary,
                        metadata={"skipped": not summary["replied"]},
                    )
                    if reply is not None and reply.text:
                        self.group_chat.record_bot_reply(
                            event.platform.value,
                            event.channel_id,
                            reply.text,
                            parent_trace_id=trace_obs.trace_id,
                            user_id=event.user_id,
                        )
                    return reply

            if not explicit:
                return None

        if self.ai_fallback_handler is not None:
            with obs.trace(
                "ggmate.turn",
                user_id=obs_user_id,
                session_id=obs_session_id,
                tags=[event.platform.value, event.chat_type.value, "private"],
                input={
                    "text": event.clean_text,
                    "media_count": sum(1 for s in event.segments if s.type != "text"),
                },
                metadata={
                    "event_id": event.event_id,
                    "bot_id": event.bot_id,
                    "is_owner": ctx.is_owner,
                },
            ) as trace_obs:
                reply = await self.ai_fallback_handler(event, ctx)
                trace_obs.update(output=self._summarize_outbound(reply))
                return reply

        return None
