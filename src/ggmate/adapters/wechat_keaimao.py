"""WeChat KeAiMao (可爱猫) HTTP webhook & outbound adapter."""

from __future__ import annotations

import hmac
from typing import Any
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, status

from ggmate.adapters.base import BaseAdapter
from ggmate.config import WeChatAdapterConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
)


class WeChatKeAiMaoAdapter(BaseAdapter):
    """Adapter for WeChat KeAiMao (可爱猫) HTTP callback and send API."""

    platform: Platform = Platform.WECHAT_KEAIMAO

    def __init__(
        self,
        config: WeChatAdapterConfig,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self.running: bool = False

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        self.running = True

    async def stop(self) -> None:
        self.running = False
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        return self._client

    def _verify_token(
        self,
        authorization: str | None,
        header_token: str | None,
        payload_token: str | None,
    ) -> bool:
        expected = self.config.api_token
        if not expected:
            return True
        provided = ""
        if authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        elif header_token:
            provided = header_token.strip()
        elif payload_token:
            provided = payload_token.strip()
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def parse_event(self, payload: dict[str, Any]) -> MessageEvent | None:
        """Normalize a KeAiMao private/group webhook payload into MessageEvent."""
        event_name = str(payload.get("event", ""))
        if event_name in {"EventGroupMsg", "group"}:
            chat_type = ChatType.GROUP
            channel_id = str(payload.get("from_wxid") or "")
            user_id = str(payload.get("final_from_wxid") or channel_id)
            user_name = str(payload.get("final_from_name") or payload.get("from_name") or "")
        elif event_name in {"EventPrivateChat", "private"}:
            chat_type = ChatType.PRIVATE
            user_id = str(payload.get("from_wxid") or payload.get("final_from_wxid") or "")
            channel_id = user_id
            user_name = str(payload.get("from_name") or payload.get("final_from_name") or "")
        else:
            return None

        robot_wxid = str(payload.get("robot_wxid") or "wechat_bot")
        robot_name = str(payload.get("robot_name") or "")
        msg_type = int(payload.get("type", 1))
        raw_msg = str(payload.get("msg") or "")

        segments: list[MediaSegment] = []
        if msg_type == 3:
            segments.append(MediaSegment.from_image(url=raw_msg))
            clean_text = ""
        elif msg_type == 34:
            segments.append(MediaSegment.from_audio(url=raw_msg))
            clean_text = ""
        else:
            clean_text = raw_msg.strip()
            if clean_text:
                segments.append(MediaSegment.from_text(clean_text))

        is_mentioned = False
        if chat_type == ChatType.GROUP:
            if payload.get("is_at") or str(payload.get("at_wxid") or "") == robot_wxid:
                is_mentioned = True
            elif robot_name and f"@{robot_name}" in raw_msg:
                is_mentioned = True
                clean_text = raw_msg.replace(f"@{robot_name}", "").strip()

        event_id = str(payload.get("msgid") or payload.get("msg_id") or uuid4().hex)

        return MessageEvent(
            event_id=event_id,
            platform=self.platform,
            bot_id=robot_wxid,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
            user_name=user_name,
            raw_text=raw_msg,
            clean_text=clean_text,
            segments=segments,
            is_mentioned=is_mentioned,
            raw_payload=payload,
        )

    def build_outbound_payload(self, msg: OutboundMessage) -> dict[str, Any]:
        """Serialize OutboundMessage to KeAiMao HTTP API JSON payload."""
        image_seg = next((s for s in msg.segments if s.type == "image" and s.url), None)
        if image_seg is not None and not msg.text:
            event_name = "SendImageMsg"
            content = image_seg.url or ""
        else:
            event_name = "SendTextMsg"
            content = msg.text

        to_wxid = msg.channel_id if msg.chat_type == ChatType.GROUP else (msg.user_id or msg.channel_id)
        payload: dict[str, Any] = {
            "event": event_name,
            "robot_wxid": msg.bot_id,
            "to_wxid": to_wxid,
            "msg": content,
        }
        if self.config.api_token:
            payload["token"] = self.config.api_token
        return payload

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        """Send an OutboundMessage to KeAiMao HTTP API."""
        payload = self.build_outbound_payload(msg)
        client = self._get_client()
        url = self.config.api_base_url.rstrip("/")
        headers: dict[str, str] = {}
        if self.config.api_token:
            headers["Authorization"] = f"Bearer {self.config.api_token}"

        resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        return {"ok": True, "payload": payload, "response": data}

    def build_router(self, bus: EventBus) -> APIRouter:
        """Create FastAPI router exposing KeAiMao HTTP webhook."""
        router = APIRouter(tags=["wechat_keaimao"])

        @router.post(self.config.webhook_path)
        async def wechat_webhook(request: Request) -> dict[str, Any]:
            payload = await request.json()
            auth = request.headers.get("authorization")
            header_token = request.headers.get("x-api-token")
            payload_token = str(payload.get("token")) if isinstance(payload, dict) and payload.get("token") else None
            if not self._verify_token(auth, header_token, payload_token):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or missing WeChat API token",
                )

            event = self.parse_event(payload)
            if event is None:
                return {"status": "ignored"}

            await bus.publish(event)
            return {"status": "ok", "event_id": event.event_id}

        return router
