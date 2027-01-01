"""Active Push REST API (POST /api/v1/send) with Bearer token authentication."""

from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from ggmate.core.bus import EventBus
from ggmate.core.events import ChatType, MediaSegment, OutboundMessage, Platform


class PushSendRequest(BaseModel):
    platform: Platform
    chat_type: ChatType = ChatType.PRIVATE
    channel_id: str
    user_id: str | None = None
    reply_to_id: str | None = None
    bot_id: str = "ggmate"
    text: str | None = None
    segments: list[MediaSegment] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class PushSendResponse(BaseModel):
    ok: bool
    platform: str
    result: dict[str, Any]


def build_push_router(bus: EventBus, token: str) -> APIRouter:
    """Create FastAPI router exposing POST /api/v1/send with Bearer token auth."""
    router = APIRouter(prefix="/api/v1", tags=["push"])

    @router.post("/send", response_model=PushSendResponse)
    async def push_send(req: PushSendRequest, request: Request) -> PushSendResponse:
        if not token:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Push API token is not configured",
            )

        auth = request.headers.get("authorization")
        if not auth or not auth.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing Bearer token",
            )

        provided = auth[7:].strip()
        if not hmac.compare_digest(provided, token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Invalid Bearer token",
            )

        segments = list(req.segments)
        if req.text:
            segments.insert(0, MediaSegment.from_text(req.text))
        if not segments:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Either 'text' or 'segments' must be provided",
            )

        msg = OutboundMessage(
            platform=req.platform,
            bot_id=req.bot_id,
            chat_type=req.chat_type,
            channel_id=req.channel_id,
            user_id=req.user_id,
            reply_to_id=req.reply_to_id,
            segments=segments,
            extra=req.extra,
        )

        try:
            result = await bus.send(msg)
        except LookupError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        return PushSendResponse(ok=True, platform=msg.platform.value, result=result)

    return router
