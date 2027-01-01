"""Frozen BaseAdapter contract for all platform integrations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ggmate.core.events import OutboundMessage, Platform


class BaseAdapter(ABC):
    platform: Platform

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def send(self, msg: OutboundMessage) -> dict[str, Any]: ...
