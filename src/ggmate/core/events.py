"""Unified event, message, and runtime security context schemas (frozen shared contracts)."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class Platform(StrEnum):
    QQ_OFFICIAL = "qq_official"
    ONEBOT_V11 = "onebot_v11"
    WECHAT_KEAIMAO = "wechat_keaimao"
    WECHAT_PADPRO = "wechat_padpro"
    WECOM = "wecom"
    MOCK_CLI = "mock_cli"


class ChatType(StrEnum):
    PRIVATE = "private"
    GROUP = "group"
    GUILD_CHANNEL = "guild_channel"


SegmentType = Literal["text", "image", "audio", "at", "reply", "file"]


class MediaSegment(BaseModel):
    type: SegmentType
    text: str | None = None
    url: str | None = None
    base64_data: str | None = None
    mime_type: str | None = None
    target_id: str | None = None

    @classmethod
    def from_text(cls, text: str) -> MediaSegment:
        return cls(type="text", text=text)

    @classmethod
    def from_image(
        cls,
        *,
        url: str | None = None,
        base64_data: str | None = None,
        mime_type: str = "image/png",
    ) -> MediaSegment:
        return cls(type="image", url=url, base64_data=base64_data, mime_type=mime_type)

    @classmethod
    def from_audio(
        cls,
        *,
        url: str | None = None,
        base64_data: str | None = None,
        mime_type: str = "audio/mpeg",
    ) -> MediaSegment:
        return cls(type="audio", url=url, base64_data=base64_data, mime_type=mime_type)


class MessageEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: uuid4().hex)
    platform: Platform
    bot_id: str = "ggmate"
    chat_type: ChatType = ChatType.PRIVATE
    channel_id: str
    user_id: str
    user_name: str = ""
    raw_text: str = ""
    clean_text: str = ""
    segments: list[MediaSegment] = Field(default_factory=list)
    is_mentioned: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    raw_payload: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.raw_text and self.segments:
            self.raw_text = "".join(
                seg.text for seg in self.segments if seg.type == "text" and seg.text
            ).strip()
        if not self.clean_text and self.raw_text and "clean_text" not in self.model_fields_set:
            self.clean_text = self.raw_text.strip()
        if not self.segments and self.raw_text and "segments" not in self.model_fields_set:
            self.segments = [MediaSegment.from_text(self.raw_text)]


class OutboundMessage(BaseModel):
    platform: Platform
    bot_id: str = "ggmate"
    chat_type: ChatType = ChatType.PRIVATE
    channel_id: str
    user_id: str | None = None
    reply_to_id: str | None = None
    segments: list[MediaSegment] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(
            seg.text for seg in self.segments if seg.type == "text" and seg.text
        )

    @classmethod
    def reply_text(
        cls,
        event: MessageEvent,
        text: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> OutboundMessage:
        return cls(
            platform=event.platform,
            bot_id=event.bot_id,
            chat_type=event.chat_type,
            channel_id=event.channel_id,
            user_id=event.user_id,
            reply_to_id=event.event_id,
            segments=[MediaSegment.from_text(text)],
            extra=extra or {},
        )


class ToolContext(BaseModel):
    """Runtime-injected caller identity for plugin tools.

    Tools accessing user bindings or cookies MUST read user_id from ToolContext,
    never from LLM-generated arguments.
    """

    platform: Platform
    chat_type: ChatType
    channel_id: str
    user_id: str
    bot_id: str = "ggmate"
    is_owner: bool = False
