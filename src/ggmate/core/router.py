"""Hybrid Router: fast-path command matching + group AI trigger policy + autonomous AI fallback."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from ggmate.config import RouterConfig
from ggmate.core.events import ChatType, MessageEvent, OutboundMessage, ToolContext
from ggmate.core.group_chat import GroupChatManager
from ggmate.core.guard import Guard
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
    ) -> None:
        self._config = config
        self._registry = registry
        self._guard = guard
        self.ai_fallback_handler = ai_fallback_handler
        self.group_chat = group_chat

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

    async def route(self, event: MessageEvent) -> OutboundMessage | None:
        ctx = ToolContext(
            platform=event.platform,
            chat_type=event.chat_type,
            channel_id=event.channel_id,
            user_id=event.user_id,
            bot_id=event.bot_id,
            is_owner=self._guard.is_owner(event.user_id),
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

                args_text = (match.group(1) or "").strip()
                assert cmd.handler is not None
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
                    return None
                if self.ai_fallback_handler is None:
                    return None
                event.raw_payload["_ggmate_chat_mode"] = decision.mode
                with self.group_chat.busy_guard(event.platform.value, event.channel_id):
                    reply = await self.ai_fallback_handler(event, ctx)
                if reply is not None and reply.text:
                    self.group_chat.record_bot_reply(
                        event.platform.value, event.channel_id, reply.text
                    )
                return reply

            if not explicit:
                return None

        if self.ai_fallback_handler is not None:
            return await self.ai_fallback_handler(event, ctx)

        return None
