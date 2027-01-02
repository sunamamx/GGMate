"""Personal WeChat adapter via self-hosted WeChatPadPro (iPad protocol HTTP + WS)."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode, urlparse
from uuid import uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request, status

from ggmate.adapters.base import BaseAdapter
from ggmate.config import WeChatPadProAdapterConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
)

logger = logging.getLogger(__name__)

_SYSTEM_WXIDS: frozenset[str] = frozenset(
    {
        "weixin",
        "newsapp",
        "fmessage",
        "medianote",
        "floatbottle",
        "qmessage",
        "qqmail",
        "tmessage",
        "weibo",
        "brandsessionholder",
        "notifymessage",
        "mphelper",
    }
)

_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)
_GROUP_SENDER_PREFIX_RE = re.compile(r"^([a-zA-Z0-9_@.-]+):\s*\n?(.*)$", re.DOTALL)
_MAX_REMOTE_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap


def _extract_str_field(value: Any) -> str:
    """Normalize WeChatPadPro string fields (plain str or protobuf `{'string': '...'}`)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("string", "String", "str", "value", "Str"):
            inner = value.get(key)
            if isinstance(inner, str):
                return inner
        return ""
    return str(value)


def _extract_bytes_b64(value: Any) -> str:
    """Normalize ImgBuf-style fields (`{'buffer': '<b64>'}` or plain base64 str)."""
    if not value:
        return ""
    if isinstance(value, str):
        return _DATA_URI_RE.sub("", value.strip())
    if isinstance(value, dict):
        for key in ("buffer", "Buffer", "data", "Data", "base64", "Base64"):
            inner = value.get(key)
            if isinstance(inner, str) and inner.strip():
                return _DATA_URI_RE.sub("", inner.strip())
    return ""


def _parse_at_user_list(msg_source_xml: str) -> list[str]:
    """Extract `<atuserlist>` wxids from WeChat `msg_source` XML."""
    if not msg_source_xml or "<" not in msg_source_xml:
        return []
    try:
        root = ET.fromstring(msg_source_xml.strip())
    except ET.ParseError:
        match = re.search(r"<atuserlist>(.*?)</atuserlist>", msg_source_xml, re.DOTALL)
        raw = match.group(1) if match else ""
    else:
        node = root.find(".//atuserlist")
        raw = (node.text or "") if node is not None else ""
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_quote_xml(xml_text: str) -> dict[str, str] | None:
    """Parse WeChat `msg_type=49` appmsg XML when `<type>57</type>` (quote reply)."""
    if not xml_text or "<appmsg" not in xml_text:
        return None
    start = xml_text.find("<msg")
    if start < 0:
        start = xml_text.find("<appmsg")
    snippet = xml_text[start:].strip() if start >= 0 else xml_text.strip()
    try:
        root = ET.fromstring(snippet)
    except ET.ParseError:
        return None

    appmsg = root if root.tag == "appmsg" else root.find(".//appmsg")
    if appmsg is None:
        return None
    app_type = (appmsg.findtext("type") or "").strip()
    if app_type != "57":
        return None

    title = (appmsg.findtext("title") or "").strip()
    refer = appmsg.find("refermsg")
    refer_content = ""
    refer_display_name = ""
    refer_chatusr = ""
    if refer is not None:
        refer_content = (refer.findtext("content") or "").strip()
        refer_display_name = (refer.findtext("displayname") or "").strip()
        refer_chatusr = (refer.findtext("chatusr") or "").strip()
    return {
        "title": title,
        "refer_content": refer_content,
        "refer_display_name": refer_display_name,
        "refer_chatusr": refer_chatusr,
    }


def _strip_bot_mention(text: str, self_nickname: str) -> tuple[str, bool]:
    """Remove `@self_nickname` (handling WeChat's `\\u2005` space) and report if matched."""
    if not text or not self_nickname:
        return text, False
    escaped = re.escape(self_nickname)
    pattern = re.compile(rf"@{escaped}[\s\u2005\u00a0]*")
    new_text, count = pattern.subn("", text)
    return new_text.strip(), count > 0


def _chunk_text(text: str, max_chars: int) -> list[str]:
    """Split long text on paragraph/line boundaries so WeChat does not reject/truncate it."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    chunks: list[str] = []
    remaining = stripped
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        split_at = window.rfind("\n\n")
        if split_at < max_chars // 3:
            split_at = window.rfind("\n")
        if split_at < max_chars // 3:
            split_at = max_chars
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks


class WeChatPadProAdapter(BaseAdapter):
    """WeChatPadPro (iPad protocol) adapter supporting WS sync, Webhook, and HTTP outbound."""

    platform: Platform = Platform.WECHAT_PADPRO
    _MAX_SEEN_IDS = 2048
    _MAX_MEMBER_CACHE_SIZE = 4096
    _ROOM_REFRESH_TTL_SECONDS = 1800.0

    def __init__(
        self,
        config: WeChatPadProAdapterConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        clock: Callable[[], float] = time.time,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self.config = config
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self._clock = clock
        self._rng = rng

        self._self_wxid: str = config.self_wxid.strip()
        self._self_nickname: str = config.self_nickname.strip()

        self._seen_msg_ids: OrderedDict[str, None] = OrderedDict()
        self._member_name_cache: OrderedDict[tuple[str, str], str] = OrderedDict()
        self._room_fetched_at: dict[str, float] = {}

        self._send_lock = asyncio.Lock()
        self._last_send_monotonic: float = 0.0

        self._ws_stop_event = asyncio.Event()
        self._ws_task: asyncio.Task[None] | None = None
        self.running: bool = False

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=20.0, trust_env=False)
        return self._client

    def _build_api_url(self, path: str, *, use_admin_key: bool = False) -> str:
        base = self.config.api_base_url.rstrip("/")
        key = self.config.admin_key if use_admin_key else self.config.auth_key
        clean_path = path if path.startswith("/") else f"/{path}"
        if key:
            return f"{base}{clean_path}?{urlencode({'key': key})}"
        return f"{base}{clean_path}"

    def build_ws_url(self) -> str:
        """Build the WeChatPadPro `/ws/GetSyncMsg?key=...` WebSocket endpoint."""
        if self.config.ws_url.strip():
            base_ws = self.config.ws_url.strip()
        else:
            api = self.config.api_base_url.strip().rstrip("/")
            if api.startswith("https://"):
                ws_base = "wss://" + api[len("https://") :]
            elif api.startswith("http://"):
                ws_base = "ws://" + api[len("http://") :]
            else:
                ws_base = f"ws://{api}"
            base_ws = f"{ws_base}/ws/GetSyncMsg"

        if "key=" in base_ws or not self.config.auth_key:
            return base_ws
        sep = "&" if "?" in base_ws else "?"
        return f"{base_ws}{sep}{urlencode({'key': self.config.auth_key})}"

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=20.0, trust_env=False)
        self.running = True
        if self.config.auth_key and (not self._self_wxid or not self._self_nickname):
            await self.refresh_self_profile()

    async def stop(self) -> None:
        self.running = False
        self._ws_stop_event.set()
        if self._ws_task is not None and not self._ws_task.done():
            self._ws_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ws_task
        self._ws_task = None
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    async def refresh_self_profile(self) -> None:
        """Best-effort fetch of logged-in WeChat account wxid and nickname via `/user/GetProfile`."""
        if not self.config.auth_key:
            return
        try:
            resp = await self._get_client().get(self._build_api_url("/user/GetProfile"))
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            logger.debug("WeChatPadPro /user/GetProfile unavailable: %s", exc)
            return

        data = body.get("Data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            return

        user_info = data.get("userInfo") or data.get("UserInfo") or data
        if not isinstance(user_info, dict):
            return

        wxid = _extract_str_field(
            user_info.get("userName") or user_info.get("UserName") or user_info.get("wxid")
        ).strip()
        nickname = _extract_str_field(
            user_info.get("nickName") or user_info.get("NickName") or user_info.get("nickname")
        ).strip()
        if wxid and not self._self_wxid:
            self._self_wxid = wxid
        if nickname and not self._self_nickname:
            self._self_nickname = nickname
        if self._self_wxid:
            logger.info(
                "WeChatPadPro profile resolved: wxid=%s nickname=%s",
                self._self_wxid,
                self._self_nickname or "<unknown>",
            )

    def _remember_msg_id(self, msg_id: str) -> bool:
        """Return True if msg_id is new; False if already seen (dedupe)."""
        if not msg_id:
            return True
        if msg_id in self._seen_msg_ids:
            self._seen_msg_ids.move_to_end(msg_id)
            return False
        self._seen_msg_ids[msg_id] = None
        while len(self._seen_msg_ids) > self._MAX_SEEN_IDS:
            self._seen_msg_ids.popitem(last=False)
        return True

    def _remember_member_name(self, chatroom_id: str, wxid: str, name: str) -> None:
        cleaned = name.strip()
        if not chatroom_id or not wxid or not cleaned:
            return
        key = (chatroom_id, wxid)
        self._member_name_cache[key] = cleaned
        self._member_name_cache.move_to_end(key)
        while len(self._member_name_cache) > self._MAX_MEMBER_CACHE_SIZE:
            self._member_name_cache.popitem(last=False)

    async def _resolve_group_member_name(self, chatroom_id: str, wxid: str) -> str:
        """Look up a group member's display name with per-room caching."""
        if not chatroom_id or not wxid:
            return ""
        cached = self._member_name_cache.get((chatroom_id, wxid))
        if cached:
            return cached
        last_fetched = self._room_fetched_at.get(chatroom_id, 0.0)
        if not self.config.auth_key or (
            last_fetched > 0.0 and (self._clock() - last_fetched) < self._ROOM_REFRESH_TTL_SECONDS
        ):
            return ""

        try:
            resp = await self._get_client().post(
                self._build_api_url("/group/GetChatroomMemberDetail"),
                json={"ChatRoomName": chatroom_id},
                timeout=5.0,
            )
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            logger.debug("GetChatroomMemberDetail failed for %s: %s", chatroom_id, exc)
            return ""

        self._room_fetched_at[chatroom_id] = self._clock()

        data = body.get("Data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            return ""

        member_data = (
            data.get("NewChatroomData")
            or data.get("newChatroomData")
            or data.get("ChatRoomMember")
            or data
        )
        members: list[Any] = []
        if isinstance(member_data, dict):
            raw_list = (
                member_data.get("chatroom_member_list")
                or member_data.get("ChatRoomMember")
                or member_data.get("memberList")
                or []
            )
            if isinstance(raw_list, list):
                members = raw_list
        elif isinstance(member_data, list):
            members = member_data

        for item in members:
            if not isinstance(item, dict):
                continue
            member_id = _extract_str_field(
                item.get("user_name") or item.get("UserName") or item.get("wxid")
            ).strip()
            display = _extract_str_field(
                item.get("display_name")
                or item.get("DisplayName")
                or item.get("nick_name")
                or item.get("NickName")
                or item.get("nickname")
            ).strip()
            if member_id and display:
                self._remember_member_name(chatroom_id, member_id, display)

        return self._member_name_cache.get((chatroom_id, wxid), "")

    async def _download_inbound_image(self, raw_msg: dict[str, Any]) -> str:
        """Best-effort download of an inbound image via `/message/GetMsgBigImg`."""
        if not self.config.download_inbound_images or not self.config.auth_key:
            return ""
        msg_id = raw_msg.get("msg_id") or raw_msg.get("MsgId") or 0
        from_user = _extract_str_field(
            raw_msg.get("from_user_name") or raw_msg.get("FromUserName")
        ).strip()
        to_user = _extract_str_field(
            raw_msg.get("to_user_name") or raw_msg.get("ToUserName")
        ).strip()
        if not msg_id or not from_user:
            return ""

        total_len = 0
        content_str = _extract_str_field(raw_msg.get("content") or raw_msg.get("Content"))
        len_match = re.search(r'length="(\d+)"', content_str)
        if len_match:
            total_len = int(len_match.group(1))
        if total_len <= 0:
            total_len = 65536

        payload = {
            "CompressType": 0,
            "FromUserName": from_user,
            "MsgId": int(msg_id),
            "Section": {"DataLen": min(total_len, 1024 * 1024), "StartPos": 0},
            "ToUserName": to_user or self._self_wxid,
            "TotalLen": total_len,
        }
        try:
            resp = await self._get_client().post(
                self._build_api_url("/message/GetMsgBigImg"),
                json=payload,
                timeout=10.0,
            )
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            logger.debug("GetMsgBigImg failed for msg_id=%s: %s", msg_id, exc)
            return ""

        data = body.get("Data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, dict):
            return ""
        return _extract_bytes_b64(data.get("Data") or data.get("data") or data.get("ImgBuf"))

    @staticmethod
    def extract_raw_messages(payload: Any) -> list[dict[str, Any]]:
        """Unwrap single-message or batch WS/Webhook payloads into a list of raw message dicts."""
        if payload is None:
            return []
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if not isinstance(payload, dict):
            return []

        # Batch sync envelope: {"Data": {"AddMsgs": [...]}} or {"AddMsgs": [...]}
        for container in (payload, payload.get("Data"), payload.get("data")):
            if not isinstance(container, dict):
                continue
            for key in ("AddMsgs", "add_msgs", "Messages", "messages"):
                items = container.get(key)
                if isinstance(items, list):
                    return [item for item in items if isinstance(item, dict)]

        # Wrapped single message: {"Data": {msg...}} or {"data": {msg...}}
        for key in ("Data", "data"):
            inner = payload.get(key)
            if isinstance(inner, dict) and any(
                k in inner for k in ("from_user_name", "FromUserName", "msg_type", "MsgType")
            ):
                return [inner]

        # Direct message dict
        if any(k in payload for k in ("from_user_name", "FromUserName", "msg_type", "MsgType")):
            return [payload]
        return []

    def parse_event(self, payload: dict[str, Any]) -> MessageEvent | None:
        """Convert a single WeChatPadPro inbound message dict into a unified MessageEvent."""
        raw_msg_type = payload.get("msg_type")
        if raw_msg_type is None:
            raw_msg_type = payload.get("MsgType")
        try:
            msg_type = int(raw_msg_type) if raw_msg_type is not None else 1
        except (TypeError, ValueError):
            return None

        # Keep text (1), image (3), and appmsg/quote (49)
        if msg_type not in (1, 3, 49):
            return None

        from_user = _extract_str_field(
            payload.get("from_user_name") or payload.get("FromUserName")
        ).strip()
        to_user = _extract_str_field(
            payload.get("to_user_name") or payload.get("ToUserName")
        ).strip()
        if not from_user:
            return None

        # Filter system accounts and official accounts
        lower_from = from_user.lower()
        if lower_from in _SYSTEM_WXIDS or lower_from.startswith("gh_"):
            return None

        # Filter self-sent echoes
        if self._self_wxid and from_user == self._self_wxid:
            return None

        # Dedupe by new_msg_id / msg_id
        msg_id = str(
            payload.get("new_msg_id")
            or payload.get("NewMsgId")
            or payload.get("msg_id")
            or payload.get("MsgId")
            or ""
        ).strip()
        if msg_id and not self._remember_msg_id(msg_id):
            return None

        # Drop stale backlog messages on reconnect
        raw_create_time = payload.get("create_time") or payload.get("CreateTime")
        event_ts = datetime.now(UTC)
        if raw_create_time is not None:
            try:
                ts_val = float(raw_create_time)
                if ts_val > 1e12:
                    ts_val /= 1000.0
                if (
                    self.config.max_message_age_seconds > 0
                    and (self._clock() - ts_val) > self.config.max_message_age_seconds
                ):
                    logger.debug(
                        "Dropping stale WeChat message msg_id=%s age=%.1fs",
                        msg_id,
                        self._clock() - ts_val,
                    )
                    return None
                event_ts = datetime.fromtimestamp(ts_val, tz=UTC)
            except (TypeError, ValueError, OSError):
                pass

        content = _extract_str_field(payload.get("content") or payload.get("Content"))
        msg_source = _extract_str_field(payload.get("msg_source") or payload.get("MsgSource"))

        is_group = from_user.endswith("@chatroom")
        chat_type = ChatType.GROUP if is_group else ChatType.PRIVATE
        channel_id = from_user
        sender_id = from_user
        body_text = content

        if is_group:
            # Group message payloads prefix content with `<sender_wxid>:\n<actual_content>`
            match = _GROUP_SENDER_PREFIX_RE.match(content)
            if match:
                sender_id = match.group(1).strip()
                body_text = match.group(2)
            elif payload.get("actual_user_name") or payload.get("ActualUserName"):
                sender_id = _extract_str_field(
                    payload.get("actual_user_name") or payload.get("ActualUserName")
                ).strip()
            if self._self_wxid and sender_id == self._self_wxid:
                return None

        is_mentioned = False
        if is_group:
            at_users = _parse_at_user_list(msg_source)
            if self._self_wxid and self._self_wxid in at_users:
                is_mentioned = True

        segments: list[MediaSegment] = []
        clean_text = ""

        if msg_type == 1:
            stripped_text, matched_nick = _strip_bot_mention(body_text, self._self_nickname)
            if matched_nick:
                is_mentioned = True
            clean_text = stripped_text.strip()
            if not clean_text:
                return None
            segments.append(MediaSegment.from_text(clean_text))

        elif msg_type == 3:
            img_b64 = _extract_bytes_b64(payload.get("img_buf") or payload.get("ImgBuf"))
            if img_b64:
                segments.append(MediaSegment.from_image(base64_data=img_b64, mime_type="image/jpeg"))
            else:
                # Placeholder image segment; hydrate_event() can download via GetMsgBigImg
                segments.append(MediaSegment.from_image(mime_type="image/jpeg"))
            clean_text = ""

        elif msg_type == 49:
            quote = _parse_quote_xml(body_text)
            if quote is None:
                return None
            title, matched_nick = _strip_bot_mention(quote["title"], self._self_nickname)
            if matched_nick:
                is_mentioned = True
            if (self._self_wxid and quote["refer_chatusr"] == self._self_wxid) or (
                self._self_nickname and quote["refer_display_name"] == self._self_nickname
            ):
                is_mentioned = True

            if not title:
                return None
            ref_snippet = quote["refer_content"].strip()
            if len(ref_snippet) > 120:
                ref_snippet = ref_snippet[:120] + "..."
            ref_who = quote["refer_display_name"] or quote["refer_chatusr"]
            if ref_snippet and ref_who:
                clean_text = f"[引用 {ref_who}: {ref_snippet}] {title}"
            elif ref_snippet:
                clean_text = f"[引用: {ref_snippet}] {title}"
            else:
                clean_text = title
            segments.append(MediaSegment.from_text(clean_text))

        user_name = str(
            payload.get("push_content_name")
            or payload.get("sender_nickname")
            or self._member_name_cache.get((channel_id, sender_id), "")
            or ""
        ).strip()

        return MessageEvent(
            event_id=msg_id or uuid4().hex,
            platform=Platform.WECHAT_PADPRO,
            bot_id=self._self_wxid or to_user or "wechat_padpro",
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=sender_id,
            user_name=user_name,
            raw_text=body_text if msg_type == 1 else clean_text,
            clean_text=clean_text,
            segments=segments,
            is_mentioned=is_mentioned,
            timestamp=event_ts,
            raw_payload=payload,
        )

    async def hydrate_event(self, event: MessageEvent) -> MessageEvent:
        """Best-effort enrichment: resolve group sender nickname and download missing image data."""
        if event.chat_type == ChatType.GROUP and not event.user_name:
            name = await self._resolve_group_member_name(event.channel_id, event.user_id)
            if name:
                event.user_name = name

        for seg in event.segments:
            if seg.type == "image" and not seg.base64_data and not seg.url:
                img_b64 = await self._download_inbound_image(event.raw_payload)
                if img_b64:
                    seg.base64_data = img_b64
        return event

    async def _throttle_outbound(self) -> None:
        """Space out outbound messages with random jitter to reduce personal WeChat risk."""
        min_gap = max(0.0, self.config.min_send_interval_seconds)
        max_gap = max(min_gap, self.config.max_send_interval_seconds)
        if max_gap <= 0.0:
            return
        now = time.monotonic()
        if self._last_send_monotonic > 0.0:
            target_gap = min_gap + (max_gap - min_gap) * self._rng()
            elapsed = now - self._last_send_monotonic
            if elapsed < target_gap:
                await asyncio.sleep(target_gap - elapsed)
        self._last_send_monotonic = time.monotonic()

    async def _send_text_item(
        self,
        to_user: str,
        text: str,
        at_wxids: list[str] | None = None,
    ) -> dict[str, Any]:
        await self._throttle_outbound()
        payload = {
            "MsgItem": [
                {
                    "AtWxIDList": at_wxids or [],
                    "ImageContent": "",
                    "MsgType": 1,
                    "TextContent": text,
                    "ToUserName": to_user,
                }
            ]
        }
        resp = await self._get_client().post(
            self._build_api_url("/message/SendTextMessage"),
            json=payload,
        )
        resp.raise_for_status()
        body = resp.json() if resp.content else {"status": "ok"}
        if isinstance(body, dict) and body.get("Code", 200) not in (200, 0, None):
            logger.warning(
                "WeChatPadPro SendTextMessage returned Code=%s Text=%s",
                body.get("Code"),
                body.get("Text", ""),
            )
        return body

    async def _resolve_image_base64(self, seg: MediaSegment) -> str:
        if seg.base64_data:
            return _DATA_URI_RE.sub("", seg.base64_data.strip())
        if not seg.url:
            return ""
        parsed = urlparse(seg.url)
        if parsed.scheme not in ("http", "https"):
            logger.warning("Refusing non-HTTP image URL for WeChatPadPro: %s", seg.url)
            return ""
        resp = await self._get_client().get(seg.url, timeout=10.0, follow_redirects=True)
        resp.raise_for_status()
        if len(resp.content) > _MAX_REMOTE_IMAGE_BYTES:
            raise ValueError(f"Remote image exceeds {_MAX_REMOTE_IMAGE_BYTES} bytes limit")
        return base64.b64encode(resp.content).decode("ascii")

    async def _send_image_item(self, to_user: str, image_b64: str) -> dict[str, Any]:
        await self._throttle_outbound()
        payload = {
            "MsgItem": [
                {
                    "AtWxIDList": [],
                    "ImageContent": image_b64,
                    "MsgType": 2,
                    "TextContent": "",
                    "ToUserName": to_user,
                }
            ]
        }
        client = self._get_client()
        try:
            resp = await client.post(
                self._build_api_url("/message/SendImageNewMessage"),
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json() if resp.content else {"status": "ok"}
            if isinstance(body, dict) and body.get("Code", 200) not in (200, 0, None):
                raise RuntimeError(f"SendImageNewMessage returned Code={body.get('Code')}")
            return body
        except Exception as exc:
            logger.warning("SendImageNewMessage failed (%s); falling back to SendImageMessage", exc)
            resp = await client.post(
                self._build_api_url("/message/SendImageMessage"),
                json=payload,
            )
            resp.raise_for_status()
            return resp.json() if resp.content else {"status": "ok"}

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        """Send text and/or image segments sequentially via WeChatPadPro HTTP API."""
        if not self.config.auth_key:
            logger.warning("WeChatPadPro auth_key is empty; skipping outbound send")
            return {"status": "skipped", "reason": "missing_auth_key"}

        to_user = msg.channel_id
        results: list[dict[str, Any]] = []
        text_parts: list[str] = []
        images: list[MediaSegment] = []

        for seg in msg.segments:
            if seg.type == "text" and seg.text:
                text_parts.append(seg.text)
            elif seg.type == "image" and (seg.base64_data or seg.url):
                images.append(seg)

        combined_text = "\n".join(text_parts).strip()
        async with self._send_lock:
            for chunk in _chunk_text(combined_text, self.config.max_text_chunk_chars):
                results.append(await self._send_text_item(to_user, chunk))

            for img_seg in images:
                img_b64 = await self._resolve_image_base64(img_seg)
                if img_b64:
                    results.append(await self._send_image_item(to_user, img_b64))

        return {"status": "ok", "results": results}

    async def _dispatch_raw_payload(self, bus: EventBus, payload: Any) -> int:
        dispatched = 0
        for raw_msg in self.extract_raw_messages(payload):
            event = self.parse_event(raw_msg)
            if event is None:
                continue
            event = await self.hydrate_event(event)
            await bus.publish(event)
            dispatched += 1
        return dispatched

    def start_ws_listener(self, bus: EventBus) -> asyncio.Task[None] | None:
        """Start background WebSocket listener for `/ws/GetSyncMsg`."""
        if not self.config.auth_key:
            logger.warning(
                "WeChatPadPro auth_key is not configured; WS listener not started. "
                "Set WECHAT_PADPRO_AUTH_KEY after scanning QR login."
            )
            return None
        if self._ws_task is not None and not self._ws_task.done():
            return self._ws_task
        self._ws_stop_event.clear()
        self._ws_task = asyncio.create_task(
            self._run_ws_loop(bus), name="wechat_padpro_ws_listener"
        )
        return self._ws_task

    async def _run_ws_loop(self, bus: EventBus) -> None:
        import websockets

        ws_url = self.build_ws_url()
        backoff = self.config.reconnect_initial_seconds
        consecutive_failures = 0
        pending_tasks: set[asyncio.Task[Any]] = set()

        async def _handle(raw_data: Any) -> None:
            try:
                await self._dispatch_raw_payload(bus, raw_data)
            except Exception as exc:
                logger.exception("WeChatPadPro WS message dispatch failed: %s", exc)

        while not self._ws_stop_event.is_set():
            try:
                async with websockets.connect(
                    ws_url,
                    ping_interval=25,
                    ping_timeout=20,
                    max_size=4 * 1024 * 1024,
                ) as ws:
                    logger.info("Connected to WeChatPadPro WS sync stream")
                    backoff = self.config.reconnect_initial_seconds
                    consecutive_failures = 0
                    if not self._self_wxid:
                        await self.refresh_self_profile()

                    async for raw_frame in ws:
                        if self._ws_stop_event.is_set():
                            break
                        if isinstance(raw_frame, bytes):
                            raw_frame = raw_frame.decode("utf-8", errors="ignore")
                        try:
                            parsed = json.loads(raw_frame)
                        except ValueError:
                            continue
                        task = asyncio.create_task(_handle(parsed))
                        pending_tasks.add(task)
                        task.add_done_callback(pending_tasks.discard)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                consecutive_failures += 1
                log_fn = logger.warning if consecutive_failures <= 3 else logger.debug
                log_fn(
                    "WeChatPadPro WS disconnected (%s); retrying in %.1fs",
                    exc,
                    backoff,
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._ws_stop_event.wait(), timeout=backoff)
                backoff = min(backoff * 2.0, self.config.reconnect_max_seconds)

        for task in list(pending_tasks):
            task.cancel()

    def _verify_webhook_secret(self, request: Request) -> bool:
        expected = self.config.webhook_secret
        if not expected:
            return True
        candidates = [
            request.headers.get("x-webhook-secret", ""),
            request.headers.get("authorization", "").removeprefix("Bearer ").strip(),
            request.query_params.get("secret", ""),
        ]
        return any(cand and hmac.compare_digest(cand, expected) for cand in candidates)

    def build_router(self, bus: EventBus) -> APIRouter:
        """Expose optional Webhook callback route for WeChatPadPro webhook mode."""
        router = APIRouter(tags=["wechat_padpro"])

        @router.post(self.config.webhook_path)
        async def wechat_padpro_webhook(request: Request) -> dict[str, Any]:
            if not self._verify_webhook_secret(request):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or missing WeChatPadPro webhook secret",
                )
            payload = await request.json()
            count = await self._dispatch_raw_payload(bus, payload)
            return {"status": "ok", "dispatched": count}

        return router
