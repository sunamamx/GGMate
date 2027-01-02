"""OneBot v11 adapter supporting HTTP Webhook, Reverse WebSocket, and HTTP/WS outbound."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect, status

from ggmate.adapters.base import BaseAdapter
from ggmate.config import OneBotAdapterConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
)

logger = logging.getLogger(__name__)

_CQ_TAG_RE = re.compile(r"\[CQ:([a-zA-Z0-9_.-]+)((?:,[^,\[\]]+=[^,\[\]]*)*)\]")


def _cq_unescape(text: str) -> str:
    return (
        text.replace("&#91;", "[")
        .replace("&#93;", "]")
        .replace("&#44;", ",")
        .replace("&amp;", "&")
    )


def parse_cq_string(raw: str) -> list[MediaSegment]:
    """Parse a OneBot v11 CQ-code string into unified MediaSegment objects."""
    segments: list[MediaSegment] = []
    pos = 0
    for match in _CQ_TAG_RE.finditer(raw):
        if match.start() > pos:
            text_part = _cq_unescape(raw[pos : match.start()])
            if text_part:
                segments.append(MediaSegment.from_text(text_part))

        cq_type = match.group(1)
        params_str = match.group(2)
        params: dict[str, str] = {}
        if params_str:
            for item in params_str.lstrip(",").split(","):
                if "=" in item:
                    k, _, v = item.partition("=")
                    params[k.strip()] = _cq_unescape(v)

        seg = _onebot_segment_to_media(cq_type, params)
        if seg is not None:
            segments.append(seg)
        pos = match.end()

    if pos < len(raw):
        tail = _cq_unescape(raw[pos:])
        if tail:
            segments.append(MediaSegment.from_text(tail))

    return segments


def parse_onebot_array(items: list[dict[str, Any]]) -> list[MediaSegment]:
    """Parse a OneBot v11 array-format message into unified MediaSegment objects."""
    segments: list[MediaSegment] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        seg_type = str(item.get("type", ""))
        data = item.get("data") or {}
        if not isinstance(data, dict):
            continue
        seg = _onebot_segment_to_media(seg_type, data)
        if seg is not None:
            segments.append(seg)
    return segments


def _onebot_segment_to_media(seg_type: str, data: dict[str, Any]) -> MediaSegment | None:
    if seg_type == "text":
        text = str(data.get("text", ""))
        return MediaSegment.from_text(text) if text else None
    if seg_type == "at":
        qq = str(data.get("qq", ""))
        raw_name = str(data.get("name", "") or "").strip().lstrip("@")
        return MediaSegment(type="at", target_id=qq, text=raw_name or None)
    if seg_type == "image":
        url = data.get("url") or data.get("file")
        return MediaSegment.from_image(url=str(url) if url else None)
    if seg_type == "record":
        url = data.get("url") or data.get("file")
        return MediaSegment.from_audio(url=str(url) if url else None)
    if seg_type == "reply":
        msg_id = str(data.get("id", ""))
        return MediaSegment(type="reply", target_id=msg_id)
    if seg_type == "file":
        url = data.get("url") or data.get("file")
        return MediaSegment(type="file", url=str(url) if url else None)
    if seg_type == "json":
        summary = _extract_json_card_summary(data.get("data"))
        return MediaSegment.from_text(f"[分享卡片: {summary}]") if summary else None
    return None


def _extract_json_card_summary(raw_data: Any, *, max_chars: int = 80) -> str:
    """Extract a short human-readable summary from a OneBot JSON card / mini-app payload."""
    if not raw_data:
        return ""
    if isinstance(raw_data, dict):
        obj: Any = raw_data
    elif isinstance(raw_data, str):
        try:
            obj = json.loads(raw_data)
        except (ValueError, TypeError):
            return ""
    else:
        return ""
    if not isinstance(obj, dict):
        return ""

    candidates: list[str] = []
    prompt = obj.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        candidates.append(prompt.strip())
    meta = obj.get("meta")
    if isinstance(meta, dict):
        for val in meta.values():
            if not isinstance(val, dict):
                continue
            for key in ("desc", "title"):
                field = val.get(key)
                if isinstance(field, str) and field.strip():
                    candidates.append(field.strip())
            if candidates:
                break

    if not candidates:
        return ""
    summary = re.sub(r"\s+", " ", candidates[0]).strip()
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rstrip() + "…"
    return summary


def _media_to_onebot_segment(seg: MediaSegment) -> dict[str, Any] | None:
    if seg.type == "text":
        return {"type": "text", "data": {"text": seg.text or ""}}
    if seg.type == "at":
        return {"type": "at", "data": {"qq": seg.target_id or ""}}
    if seg.type == "reply":
        return {"type": "reply", "data": {"id": seg.target_id or ""}}
    if seg.type == "image":
        file_val = seg.url or (f"base64://{seg.base64_data}" if seg.base64_data else "")
        return {"type": "image", "data": {"file": file_val}}
    if seg.type == "audio":
        file_val = seg.url or (f"base64://{seg.base64_data}" if seg.base64_data else "")
        return {"type": "record", "data": {"file": file_val}}
    if seg.type == "file":
        return {"type": "file", "data": {"file": seg.url or ""}}
    return None


def _maybe_int(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def _split_forward_chunks(text: str, *, max_chunk_chars: int = 800) -> list[str]:
    """Split long reply text into readable paragraph-grouped nodes for forward messages."""
    cleaned = text.strip()
    if not cleaned:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if len(para) > max_chunk_chars:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(para):
                end = min(start + max_chunk_chars, len(para))
                if end < len(para):
                    nl = para.rfind("\n", start, end)
                    if nl > start + max_chunk_chars // 2:
                        end = nl + 1
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                start = end
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= max_chunk_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para

    if current:
        chunks.append(current)
    return chunks


class OneBotV11Adapter(BaseAdapter):
    """Adapter for OneBot v11 implementations (NapCat, LLOneBot, Lagrange, go-cqhttp)."""

    platform: Platform = Platform.ONEBOT_V11

    _MEMBER_CACHE_MAX = 2000
    _MAX_RESOLVE_MENTIONS_PER_EVENT = 5

    def __init__(
        self,
        config: OneBotAdapterConfig,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self._ws: WebSocket | None = None
        self.running: bool = False
        self._member_name_cache: dict[tuple[str, str], str] = {}
        self._pending_echoes: dict[str, asyncio.Future[dict[str, Any]]] = {}

    def _remember_member_name(self, group_id: str, user_id: str, name: str) -> None:
        cleaned = name.strip().lstrip("@")
        if not group_id or not user_id or not cleaned or user_id.lower() == "all":
            return
        key = (group_id, user_id)
        if key in self._member_name_cache:
            self._member_name_cache[key] = cleaned
            return
        if len(self._member_name_cache) >= self._MEMBER_CACHE_MAX:
            oldest_key = next(iter(self._member_name_cache))
            self._member_name_cache.pop(oldest_key, None)
        self._member_name_cache[key] = cleaned

    def _build_clean_text(
        self,
        segments: list[MediaSegment],
        *,
        self_id: str,
        group_id: str = "",
    ) -> str:
        """Build LLM/router-facing text, stripping @bot while preserving @other mentions."""
        parts: list[str] = []
        prev_was_at = False
        for seg in segments:
            if seg.type == "text" and seg.text:
                text = seg.text
                if prev_was_at and not text[0].isspace():
                    parts.append(" ")
                parts.append(text)
                prev_was_at = False
            elif seg.type == "at":
                target = (seg.target_id or "").strip()
                if not target or target == self_id:
                    continue
                if target.lower() == "all":
                    mention = "@全体成员"
                else:
                    name = (
                        (seg.text or "").strip().lstrip("@")
                        or (self._member_name_cache.get((group_id, target), "") if group_id else "")
                        or target
                    )
                    mention = f"@{name}"
                if parts and not parts[-1][-1].isspace():
                    parts.append(" ")
                parts.append(mention)
                prev_was_at = True
        return "".join(parts).strip()

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        self.running = True

    async def stop(self) -> None:
        self.running = False
        self._ws = None
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        return self._client

    def _verify_token(self, authorization: str | None, query_token: str | None = None) -> bool:
        expected = self.config.access_token
        if not expected:
            return True
        provided = ""
        if authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        elif query_token:
            provided = query_token.strip()
        if not provided:
            return False
        return hmac.compare_digest(provided, expected)

    def parse_event(self, payload: dict[str, Any]) -> MessageEvent | None:
        """Normalize an inbound OneBot v11 event payload into MessageEvent."""
        if payload.get("post_type") != "message":
            return None

        message_type = str(payload.get("message_type", "private"))
        self_id = str(payload.get("self_id", "ggmate"))
        user_id = str(payload.get("user_id", ""))
        if message_type == "group":
            chat_type = ChatType.GROUP
            channel_id = str(payload.get("group_id", ""))
        else:
            chat_type = ChatType.PRIVATE
            channel_id = user_id

        sender = payload.get("sender") or {}
        user_name = str(sender.get("card") or sender.get("nickname") or "")

        raw_msg = payload.get("message")
        if isinstance(raw_msg, list):
            segments = parse_onebot_array(raw_msg)
        elif isinstance(raw_msg, str):
            segments = parse_cq_string(raw_msg)
        else:
            raw_fallback = str(payload.get("raw_message", ""))
            segments = parse_cq_string(raw_fallback) if raw_fallback else []

        if chat_type == ChatType.GROUP:
            self._remember_member_name(channel_id, user_id, user_name)
            for seg in segments:
                if seg.type == "at" and seg.target_id and seg.text:
                    self._remember_member_name(channel_id, seg.target_id, seg.text)

        is_mentioned = any(
            seg.type == "at" and seg.target_id == self_id for seg in segments
        )
        clean_text = self._build_clean_text(
            segments,
            self_id=self_id,
            group_id=channel_id if chat_type == ChatType.GROUP else "",
        )
        raw_text = str(payload.get("raw_message") or clean_text)

        ts_val = payload.get("time")
        timestamp = (
            datetime.fromtimestamp(int(ts_val), tz=UTC)
            if isinstance(ts_val, int | float)
            else datetime.now(UTC)
        )
        event_id = str(payload["message_id"]) if payload.get("message_id") is not None else uuid4().hex

        return MessageEvent(
            event_id=event_id,
            platform=self.platform,
            bot_id=self_id,
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
            user_name=user_name,
            raw_text=raw_text,
            clean_text=clean_text,
            segments=segments,
            is_mentioned=is_mentioned,
            timestamp=timestamp,
            raw_payload=payload,
        )

    def _should_use_forward(self, msg: OutboundMessage) -> bool:
        threshold = self.config.forward_threshold_chars
        if threshold <= 0:
            return False
        text = "".join(
            seg.text for seg in msg.segments if seg.type == "text" and seg.text
        ).strip()
        return len(text) > threshold

    def _should_attach_reply_quote(self, msg: OutboundMessage) -> bool:
        if not msg.reply_to_id:
            return False
        mode = self.config.reply_quote_mode
        if mode == "always":
            return True
        if mode == "group_only":
            return msg.chat_type == ChatType.GROUP
        return False

    def _build_normal_outbound_payload(self, msg: OutboundMessage) -> tuple[str, dict[str, Any]]:
        ob_segments: list[dict[str, Any]] = []
        has_reply = any(seg.type == "reply" for seg in msg.segments)
        if not has_reply and self._should_attach_reply_quote(msg):
            ob_segments.append({"type": "reply", "data": {"id": msg.reply_to_id}})

        for seg in msg.segments:
            converted = _media_to_onebot_segment(seg)
            if converted is not None:
                ob_segments.append(converted)

        if msg.chat_type == ChatType.GROUP:
            action = "send_group_msg"
            params: dict[str, Any] = {
                "group_id": _maybe_int(msg.channel_id),
                "message": ob_segments,
            }
        else:
            action = "send_private_msg"
            target_user = msg.user_id or msg.channel_id
            params = {
                "user_id": _maybe_int(target_user),
                "message": ob_segments,
            }
        return action, params

    def _build_forward_outbound_payload(self, msg: OutboundMessage) -> tuple[str, dict[str, Any]]:
        sender_name = self.config.forward_sender_name or "GGMate"
        sender_uin = msg.bot_id if (msg.bot_id and msg.bot_id.isdigit()) else self.config.forward_sender_uin

        text_body = "".join(
            seg.text for seg in msg.segments if seg.type == "text" and seg.text
        ).strip()
        nodes: list[dict[str, Any]] = []
        for chunk in _split_forward_chunks(text_body):
            nodes.append(
                {
                    "type": "node",
                    "data": {
                        "name": sender_name,
                        "uin": sender_uin,
                        "content": [{"type": "text", "data": {"text": chunk}}],
                    },
                }
            )

        for seg in msg.segments:
            if seg.type in ("text", "reply", "at"):
                continue
            converted = _media_to_onebot_segment(seg)
            if converted is not None:
                nodes.append(
                    {
                        "type": "node",
                        "data": {
                            "name": sender_name,
                            "uin": sender_uin,
                            "content": [converted],
                        },
                    }
                )

        if msg.chat_type == ChatType.GROUP:
            action = "send_group_forward_msg"
            params: dict[str, Any] = {
                "group_id": _maybe_int(msg.channel_id),
                "messages": nodes,
            }
        else:
            action = "send_private_forward_msg"
            target_user = msg.user_id or msg.channel_id
            params = {
                "user_id": _maybe_int(target_user),
                "messages": nodes,
            }
        return action, params

    def build_outbound_payload(self, msg: OutboundMessage) -> tuple[str, dict[str, Any]]:
        """Serialize OutboundMessage into OneBot v11 (action, params)."""
        if self._should_use_forward(msg):
            return self._build_forward_outbound_payload(msg)
        return self._build_normal_outbound_payload(msg)

    async def _dispatch_action(self, action: str, params: dict[str, Any]) -> dict[str, Any]:
        if self._ws is not None:
            echo = uuid4().hex
            await self._ws.send_json({"action": action, "params": params, "echo": echo})
            return {"ok": True, "transport": "ws", "action": action, "echo": echo, "params": params}

        client = self._get_client()
        url = f"{self.config.api_base_url.rstrip('/')}/{action}"
        headers: dict[str, str] = {}
        if self.config.access_token:
            headers["Authorization"] = f"Bearer {self.config.access_token}"

        resp = await client.post(url, json=params, headers=headers)
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        return {"ok": True, "transport": "http", "action": action, "response": data}

    async def _call_api(
        self,
        action: str,
        params: dict[str, Any],
        *,
        timeout: float = 2.0,
    ) -> dict[str, Any] | None:
        """Invoke a OneBot v11 action and await its response over Reverse WS or HTTP."""
        if self._ws is not None:
            echo = uuid4().hex
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[dict[str, Any]] = loop.create_future()
            self._pending_echoes[echo] = fut
            try:
                await self._ws.send_json({"action": action, "params": params, "echo": echo})
                return await asyncio.wait_for(fut, timeout=timeout)
            except Exception as exc:
                logger.debug("OneBot WS API call %s failed: %s", action, exc)
                return None
            finally:
                self._pending_echoes.pop(echo, None)

        if not self.config.api_base_url:
            return None
        client = self._get_client()
        url = f"{self.config.api_base_url.rstrip('/')}/{action}"
        headers: dict[str, str] = {}
        if self.config.access_token:
            headers["Authorization"] = f"Bearer {self.config.access_token}"
        try:
            resp = await client.post(url, json=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json() if resp.content else {}
            return data if isinstance(data, dict) else None
        except Exception as exc:
            logger.debug("OneBot HTTP API call %s failed: %s", action, exc)
            return None

    async def _fetch_group_member_name(self, group_id: str, user_id: str) -> str:
        resp = await self._call_api(
            "get_group_member_info",
            {
                "group_id": _maybe_int(group_id),
                "user_id": _maybe_int(user_id),
                "no_cache": False,
            },
            timeout=2.0,
        )
        if not isinstance(resp, dict):
            return ""
        data = resp.get("data")
        if not isinstance(data, dict):
            return ""
        return str(data.get("card") or data.get("nickname") or "").strip().lstrip("@")

    async def resolve_event_mentions(self, event: MessageEvent) -> MessageEvent:
        """Best-effort resolve unresolved @user mentions in group messages to display names."""
        if event.chat_type != ChatType.GROUP or not event.channel_id:
            return event

        unresolved: list[str] = []
        seen: set[str] = set()
        for seg in event.segments:
            if seg.type != "at":
                continue
            target = (seg.target_id or "").strip()
            if not target or target == event.bot_id or target.lower() == "all":
                continue
            if seg.text or (event.channel_id, target) in self._member_name_cache:
                continue
            if target not in seen:
                seen.add(target)
                unresolved.append(target)
                if len(unresolved) >= self._MAX_RESOLVE_MENTIONS_PER_EVENT:
                    break

        if not unresolved:
            return event

        names = await asyncio.gather(
            *(self._fetch_group_member_name(event.channel_id, qq) for qq in unresolved)
        )
        updated = False
        for qq, name in zip(unresolved, names, strict=True):
            if name:
                self._remember_member_name(event.channel_id, qq, name)
                for seg in event.segments:
                    if seg.type == "at" and (seg.target_id or "").strip() == qq and not seg.text:
                        seg.text = name
                updated = True

        if updated:
            event.clean_text = self._build_clean_text(
                event.segments,
                self_id=event.bot_id,
                group_id=event.channel_id,
            )
        return event

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        """Send an OutboundMessage via active Reverse WS or HTTP API."""
        action, params = self.build_outbound_payload(msg)
        try:
            return await self._dispatch_action(action, params)
        except Exception as exc:
            if action in ("send_group_forward_msg", "send_private_forward_msg"):
                logger.warning(
                    "OneBot forward send (%s) failed (%s); falling back to normal message.",
                    action,
                    exc,
                )
                fallback_action, fallback_params = self._build_normal_outbound_payload(msg)
                return await self._dispatch_action(fallback_action, fallback_params)
            raise

    def build_router(self, bus: EventBus) -> APIRouter:
        """Create FastAPI router exposing OneBot HTTP webhook and Reverse WS endpoint."""
        router = APIRouter(tags=["onebot_v11"])

        @router.post(self.config.webhook_path)
        async def onebot_webhook(request: Request) -> dict[str, Any]:
            auth = request.headers.get("authorization")
            query_token = request.query_params.get("access_token")
            if not self._verify_token(auth, query_token):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or missing OneBot access_token",
                )

            payload = await request.json()
            event = self.parse_event(payload)
            if event is None:
                return {"status": "ignored"}

            await self.resolve_event_mentions(event)
            await bus.publish(event)
            return {"status": "ok", "event_id": event.event_id}

        @router.websocket(self.config.ws_path)
        async def onebot_reverse_ws(websocket: WebSocket) -> None:
            auth = websocket.headers.get("authorization")
            query_token = websocket.query_params.get("access_token")
            if not self._verify_token(auth, query_token):
                await websocket.close(code=1008)
                return

            await websocket.accept()
            self._ws = websocket
            pending_tasks: set[asyncio.Task[Any]] = set()

            async def _dispatch(evt: MessageEvent) -> None:
                try:
                    await self.resolve_event_mentions(evt)
                    await bus.publish(evt)
                except Exception as exc:
                    logger.exception("OneBot Reverse WS event dispatch failed: %s", exc)

            try:
                while True:
                    payload = await websocket.receive_json()
                    if isinstance(payload, dict):
                        echo = payload.get("echo")
                        if isinstance(echo, str) and echo in self._pending_echoes:
                            fut = self._pending_echoes.pop(echo, None)
                            if fut is not None and not fut.done():
                                fut.set_result(payload)
                            continue
                        event = self.parse_event(payload)
                        if event is not None:
                            task = asyncio.create_task(_dispatch(event))
                            pending_tasks.add(task)
                            task.add_done_callback(pending_tasks.discard)
            except WebSocketDisconnect:
                logger.info("OneBot Reverse WS client disconnected")
            finally:
                if self._ws is websocket:
                    self._ws = None
                    for fut in list(self._pending_echoes.values()):
                        if not fut.done():
                            fut.cancel()
                    self._pending_echoes.clear()

        return router
