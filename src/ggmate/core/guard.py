"""Lightweight anti-spam guard (owner checks, ignore lists, per-user rate limiting)."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass

from ggmate.config import GuardConfig
from ggmate.core.events import ChatType, MessageEvent


@dataclass(slots=True)
class GuardDecision:
    allowed: bool
    reason: str | None = None


class Guard:
    """Zero-approval lightweight guard for autonomous bot execution."""

    def __init__(self, config: GuardConfig) -> None:
        self._config = config
        self._owner_ids = set(config.owner_ids)
        self._ignored_groups = set(config.ignored_groups)
        self._ignored_users = set(config.ignored_users)
        self._history: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    def is_owner(self, user_id: str) -> bool:
        return user_id in self._owner_ids

    def check(self, event: MessageEvent, *, now: float | None = None) -> GuardDecision:
        if event.user_id in self._ignored_users:
            return GuardDecision(allowed=False, reason="ignored_user")

        if (
            event.chat_type in (ChatType.GROUP, ChatType.GUILD_CHANNEL)
            and event.channel_id in self._ignored_groups
        ):
            return GuardDecision(allowed=False, reason="ignored_group")

        # Owners bypass rate limiting
        if self.is_owner(event.user_id):
            return GuardDecision(allowed=True)

        max_req = self._config.rate_limit.max_requests
        window = self._config.rate_limit.window_seconds
        if max_req <= 0 or window <= 0:
            return GuardDecision(allowed=True)

        ts = time.monotonic() if now is None else now
        key = (event.platform.value, event.user_id)
        bucket = self._history[key]
        cutoff = ts - window
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= max_req:
            return GuardDecision(allowed=False, reason="rate_limited")

        bucket.append(ts)
        return GuardDecision(allowed=True)

    def reset_rate_limit(self, platform: str | None = None, user_id: str | None = None) -> None:
        if platform is None or user_id is None:
            self._history.clear()
        else:
            self._history.pop((platform, user_id), None)
