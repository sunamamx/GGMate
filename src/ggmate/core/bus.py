"""Async EventBus: Guard -> Router/Handler -> Adapter send()."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ggmate.adapters.base import BaseAdapter
from ggmate.core.events import MessageEvent, OutboundMessage, Platform
from ggmate.core.guard import Guard

logger = logging.getLogger(__name__)

MessageHandler = Callable[[MessageEvent], Awaitable[OutboundMessage | None]]


class EventBus:
    """Central async message bus connecting platform adapters, guard, and router."""

    def __init__(self, guard: Guard, handler: MessageHandler | None = None) -> None:
        self.guard = guard
        self._handler: MessageHandler | None = handler
        self._adapters: dict[Platform, BaseAdapter] = {}

    def register_adapter(self, adapter: BaseAdapter) -> None:
        self._adapters[adapter.platform] = adapter

    def get_adapter(self, platform: Platform) -> BaseAdapter | None:
        return self._adapters.get(platform)

    @property
    def adapters(self) -> dict[Platform, BaseAdapter]:
        return dict(self._adapters)

    def set_handler(self, handler: MessageHandler) -> None:
        self._handler = handler

    async def start_adapters(self) -> None:
        for adapter in self._adapters.values():
            await adapter.start()

    async def stop_adapters(self) -> None:
        for adapter in self._adapters.values():
            await adapter.stop()

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        adapter = self._adapters.get(msg.platform)
        if adapter is None:
            raise LookupError(f"No adapter registered for platform '{msg.platform.value}'")
        return await adapter.send(msg)

    async def publish(self, event: MessageEvent) -> OutboundMessage | None:
        decision = self.guard.check(event)
        if not decision.allowed:
            logger.debug(
                "Event %s blocked by guard: %s (user=%s, channel=%s)",
                event.event_id,
                decision.reason,
                event.user_id,
                event.channel_id,
            )
            return None

        if self._handler is None:
            reply = OutboundMessage.reply_text(event, f"Echo: {event.clean_text}")
        else:
            reply = await self._handler(event)

        if reply is None:
            return None

        if reply.platform in self._adapters:
            await self._adapters[reply.platform].send(reply)
        return reply
