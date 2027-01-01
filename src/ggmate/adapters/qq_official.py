"""QQ Official Bot API v2 adapter (HTTP Webhook + Ed25519 + OAuth2 + Legacy WS helper)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import APIRouter, HTTPException, Request, status

from ggmate.adapters.base import BaseAdapter
from ggmate.config import QQOfficialAdapterConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import (
    ChatType,
    MediaSegment,
    MessageEvent,
    OutboundMessage,
    Platform,
)

logger = logging.getLogger(__name__)

QQ_OAUTH_TOKEN_URL = "https://bots.qq.com/app/getAppAccessToken"
QQ_API_PROD_BASE = "https://api.sgroup.qq.com"
QQ_API_SANDBOX_BASE = "https://sandbox.api.sgroup.qq.com"

_QQ_MENTION_RE = re.compile(r"<@!?\d+>")


def derive_ed25519_key(client_secret: str) -> Ed25519PrivateKey:
    """Derive a 32-byte Ed25519 private key from QQ Official Bot client_secret."""
    seed = client_secret.encode("utf-8")
    if not seed:
        raise ValueError("client_secret must not be empty")
    while len(seed) < 32:
        seed += seed
    return Ed25519PrivateKey.from_private_bytes(seed[:32])


def verify_qq_signature(
    client_secret: str,
    signature_hex: str,
    timestamp: str,
    raw_body: bytes,
) -> bool:
    """Verify QQ Official Bot X-Signature-Ed25519 webhook signature."""
    if not client_secret or not signature_hex or not timestamp:
        return False
    try:
        private_key = derive_ed25519_key(client_secret)
        public_key = private_key.public_key()
        sig_bytes = bytes.fromhex(signature_hex)
        public_key.verify(sig_bytes, timestamp.encode("utf-8") + raw_body)
        return True
    except (InvalidSignature, ValueError):
        return False


def sign_qq_validation_challenge(
    client_secret: str,
    plain_token: str,
    event_ts: str,
) -> dict[str, str]:
    """Sign op=13 webhook URL validation challenge using Ed25519."""
    private_key = derive_ed25519_key(client_secret)
    msg = (event_ts + plain_token).encode("utf-8")
    signature = private_key.sign(msg).hex()
    return {"plain_token": plain_token, "signature": signature}


class QQOfficialAdapter(BaseAdapter):
    """QQ Official Bot API v2 adapter supporting HTTP Webhook and legacy WS mode."""

    platform: Platform = Platform.QQ_OFFICIAL

    def __init__(
        self,
        config: QQOfficialAdapterConfig,
        http_client: httpx.AsyncClient | None = None,
        *,
        token_refresh_buffer_seconds: int = 60,
    ) -> None:
        self.config = config
        self._external_client = http_client is not None
        self._client: httpx.AsyncClient | None = http_client
        self._token_refresh_buffer = token_refresh_buffer_seconds

        self._access_token: str = ""
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()

        # Passive reply sequence counter per inbound msg_id
        self._msg_seq_map: dict[str, int] = {}

        # Legacy WS gateway lifecycle state
        self._ws_stop_event = asyncio.Event()
        self._ws_task: asyncio.Task[None] | None = None
        self.running: bool = False

    @property
    def api_base_url(self) -> str:
        return QQ_API_SANDBOX_BASE if self.config.sandbox else QQ_API_PROD_BASE

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        return self._client

    async def start(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=15.0)
        self._ws_stop_event.clear()
        self.running = True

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

    async def get_access_token(self, *, force_refresh: bool = False) -> str:
        """Fetch or return cached OAuth2 access_token with expiry buffer."""
        now = time.monotonic()
        if not force_refresh and self._access_token and now < self._token_expires_at:
            return self._access_token

        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._access_token and now < self._token_expires_at:
                return self._access_token

            client = self._get_client()
            resp = await client.post(
                QQ_OAUTH_TOKEN_URL,
                json={
                    "appId": self.config.app_id,
                    "clientSecret": self.config.client_secret,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            token = str(data["access_token"])
            expires_in = int(data.get("expires_in", 7200))
            ttl = max(0, expires_in - self._token_refresh_buffer)
            self._access_token = token
            self._token_expires_at = time.monotonic() + ttl
            return self._access_token

    def next_msg_seq(self, msg_id: str) -> int:
        """Increment and return passive reply msg_seq for a given inbound msg_id."""
        seq = self._msg_seq_map.get(msg_id, 0) + 1
        self._msg_seq_map[msg_id] = seq
        return seq

    def parse_event(self, payload: dict[str, Any]) -> MessageEvent | None:
        """Normalize an op=0 QQ Official event payload into MessageEvent."""
        if payload.get("op") != 0:
            return None

        event_type = str(payload.get("t", ""))
        d = payload.get("d")
        if not isinstance(d, dict):
            return None

        author = d.get("author") or {}
        if event_type == "C2C_MESSAGE_CREATE":
            chat_type = ChatType.PRIVATE
            user_id = str(author.get("user_openid") or author.get("id") or "")
            channel_id = user_id
            user_name = str(author.get("username") or "")
        elif event_type == "GROUP_AT_MESSAGE_CREATE":
            chat_type = ChatType.GROUP
            channel_id = str(d.get("group_openid") or "")
            user_id = str(author.get("member_openid") or author.get("id") or "")
            user_name = str(author.get("username") or "")
        elif event_type == "AT_MESSAGE_CREATE":
            chat_type = ChatType.GUILD_CHANNEL
            channel_id = str(d.get("channel_id") or "")
            user_id = str(author.get("id") or "")
            user_name = str(author.get("username") or "")
        else:
            return None

        raw_text = str(d.get("content") or "")
        clean_text = _QQ_MENTION_RE.sub("", raw_text).strip()

        segments: list[MediaSegment] = []
        if clean_text:
            segments.append(MediaSegment.from_text(clean_text))

        for att in d.get("attachments") or []:
            if not isinstance(att, dict):
                continue
            url = att.get("url")
            content_type = str(att.get("content_type") or "")
            if content_type.startswith("image/"):
                segments.append(MediaSegment.from_image(url=str(url) if url else None, mime_type=content_type))
            elif content_type.startswith("audio/"):
                segments.append(MediaSegment.from_audio(url=str(url) if url else None, mime_type=content_type))
            elif url:
                segments.append(MediaSegment(type="file", url=str(url), mime_type=content_type or None))

        ts_raw = d.get("timestamp")
        timestamp = datetime.now(UTC)
        if isinstance(ts_raw, str) and ts_raw:
            with contextlib.suppress(ValueError):
                timestamp = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))

        return MessageEvent(
            event_id=str(d.get("id") or uuid4().hex),
            platform=self.platform,
            bot_id=self.config.app_id or "qq_official",
            chat_type=chat_type,
            channel_id=channel_id,
            user_id=user_id,
            user_name=user_name,
            raw_text=raw_text,
            clean_text=clean_text,
            segments=segments,
            is_mentioned=True,
            timestamp=timestamp,
            raw_payload=payload,
        )

    def build_outbound_request(self, msg: OutboundMessage) -> tuple[str, dict[str, Any]]:
        """Build OpenAPI v2 endpoint URL and JSON body for an OutboundMessage."""
        if msg.chat_type == ChatType.PRIVATE:
            target = msg.user_id or msg.channel_id
            url = f"{self.api_base_url}/v2/users/{target}/messages"
            body: dict[str, Any] = {
                "content": msg.text,
                "msg_type": int(msg.extra.get("msg_type", 0)),
            }
            if msg.reply_to_id:
                body["msg_id"] = msg.reply_to_id
                body["msg_seq"] = self.next_msg_seq(msg.reply_to_id)
        elif msg.chat_type == ChatType.GROUP:
            url = f"{self.api_base_url}/v2/groups/{msg.channel_id}/messages"
            body = {
                "content": msg.text,
                "msg_type": int(msg.extra.get("msg_type", 0)),
            }
            if msg.reply_to_id:
                body["msg_id"] = msg.reply_to_id
                body["msg_seq"] = self.next_msg_seq(msg.reply_to_id)
        else:
            url = f"{self.api_base_url}/channels/{msg.channel_id}/messages"
            body = {"content": msg.text}
            if msg.reply_to_id:
                body["msg_id"] = msg.reply_to_id

        if "media" in msg.extra:
            body["media"] = msg.extra["media"]
        if "markdown" in msg.extra:
            body["markdown"] = msg.extra["markdown"]

        return url, body

    async def _upload_media_file(
        self,
        msg: OutboundMessage,
        seg: MediaSegment,
        token: str,
    ) -> str | None:
        """Upload an image segment to QQ OpenAPI v2 `/files` and return `file_info`."""
        if msg.chat_type == ChatType.PRIVATE:
            target = msg.user_id or msg.channel_id
            upload_url = f"{self.api_base_url}/v2/users/{target}/files"
        elif msg.chat_type == ChatType.GROUP:
            upload_url = f"{self.api_base_url}/v2/groups/{msg.channel_id}/files"
        else:
            return None

        payload: dict[str, Any] = {"file_type": 1, "srv_send_msg": False}
        if seg.base64_data:
            payload["file_data"] = seg.base64_data
        elif seg.url:
            payload["url"] = seg.url
        else:
            return None

        client = self._get_client()
        try:
            resp = await client.post(
                upload_url,
                json=payload,
                headers={"Authorization": f"QQBot {token}"},
            )
            resp.raise_for_status()
            data = resp.json() if resp.content else {}
            file_info = data.get("file_info")
            return str(file_info) if file_info else None
        except Exception as exc:
            logger.warning("QQ Official media upload failed, falling back to text: %s", exc)
            return None

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        """Send an OutboundMessage via QQ OpenAPI v2 REST with OAuth2 token."""
        token = await self.get_access_token()
        url, body = self.build_outbound_request(msg)

        if "media" not in body:
            img_seg = next(
                (s for s in msg.segments if s.type == "image" and (s.base64_data or s.url)),
                None,
            )
            if img_seg is not None:
                file_info = await self._upload_media_file(msg, img_seg, token)
                if file_info:
                    body["msg_type"] = 7
                    body["media"] = {"file_info": file_info}

        client = self._get_client()
        resp = await client.post(
            url,
            json=body,
            headers={"Authorization": f"QQBot {token}"},
        )
        resp.raise_for_status()
        data = resp.json() if resp.content else {}
        return {"ok": True, "url": url, "payload": body, "response": data}

    async def fetch_gateway_url(self) -> str:
        """Fetch legacy WebSocket gateway URL (used when config.mode == 'ws')."""
        token = await self.get_access_token()
        client = self._get_client()
        resp = await client.get(
            f"{self.api_base_url}/gateway",
            headers={"Authorization": f"QQBot {token}"},
        )
        resp.raise_for_status()
        return str(resp.json()["url"])

    def start_ws_gateway(self, bus: EventBus, *, intents: int = 1 << 25) -> asyncio.Task[None]:
        """Start legacy WebSocket gateway background loop when mode == 'ws'."""
        if self.config.mode != "ws":
            raise RuntimeError("start_ws_gateway() requires config.mode == 'ws'")
        self._ws_stop_event.clear()
        self._ws_task = asyncio.create_task(self._ws_gateway_loop(bus, intents=intents))
        return self._ws_task

    async def _ws_gateway_loop(self, bus: EventBus, *, intents: int) -> None:
        import websockets

        backoff = 2.0
        force_refresh = False

        while not self._ws_stop_event.is_set():
            hb_task: asyncio.Task[None] | None = None
            try:
                gateway_url = await self.fetch_gateway_url()
                token = await self.get_access_token(force_refresh=force_refresh)
                force_refresh = False
                logger.info("Connecting QQ Official WS gateway: %s", gateway_url)

                async with websockets.connect(gateway_url) as ws:
                    hello = json.loads(await ws.recv())
                    interval_ms = int((hello.get("d") or {}).get("heartbeat_interval", 45000))
                    await ws.send(
                        json.dumps(
                            {
                                "op": 2,
                                "d": {
                                    "token": f"QQBot {token}",
                                    "intents": intents,
                                    "shard": [0, 1],
                                },
                            }
                        )
                    )
                    seq_state: list[int | None] = [None]

                    async def _heartbeat(
                        conn: Any = ws,
                        sleep_sec: float = interval_ms / 1000.0,
                        state: list[int | None] = seq_state,
                    ) -> None:
                        while not self._ws_stop_event.is_set():
                            await asyncio.sleep(sleep_sec)
                            await conn.send(json.dumps({"op": 1, "d": state[0]}))

                    hb_task = asyncio.create_task(_heartbeat())
                    while not self._ws_stop_event.is_set():
                        raw = await ws.recv()
                        data = json.loads(raw)
                        if data.get("s") is not None:
                            seq_state[0] = int(data["s"])
                        op = data.get("op")
                        if op == 0 and data.get("t") == "READY":
                            backoff = 2.0
                            ready_d = data.get("d") or {}
                            logger.info(
                                "QQ Official WS gateway READY (session_id=%s, user=%s)",
                                ready_d.get("session_id", ""),
                                (ready_d.get("user") or {}).get("username", ""),
                            )
                            continue
                        if op == 7:
                            logger.info("QQ Official WS gateway requested reconnect (op=7)")
                            break
                        if op == 9:
                            logger.warning(
                                "QQ Official WS invalid session (op=9); refreshing token"
                            )
                            force_refresh = True
                            break
                        event = self.parse_event(data)
                        if event is not None:
                            await bus.publish(event)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "QQ Official WS gateway error; reconnecting in %.0fs", backoff
                )
                force_refresh = True
            finally:
                if hb_task is not None:
                    hb_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await hb_task

            if self._ws_stop_event.is_set():
                break
            try:
                await asyncio.wait_for(self._ws_stop_event.wait(), timeout=backoff)
            except TimeoutError:
                backoff = min(backoff * 2.0, 60.0)

    def build_router(self, bus: EventBus) -> APIRouter:
        """Create FastAPI router exposing QQ Official HTTP Webhook callback."""
        router = APIRouter(tags=["qq_official"])

        @router.post(self.config.webhook_path)
        async def qq_webhook(request: Request) -> dict[str, Any]:
            raw_body = await request.body()
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid JSON payload",
                ) from exc

            op = payload.get("op")
            if op == 13:
                d = payload.get("d") or {}
                plain_token = str(d.get("plain_token", ""))
                event_ts = str(d.get("event_ts", ""))
                if not self.config.client_secret:
                    raise HTTPException(
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        detail="QQ client_secret is not configured",
                    )
                return sign_qq_validation_challenge(
                    self.config.client_secret,
                    plain_token,
                    event_ts,
                )

            if self.config.client_secret:
                sig = request.headers.get("x-signature-ed25519", "")
                ts = request.headers.get("x-signature-timestamp", "")
                if not verify_qq_signature(self.config.client_secret, sig, ts, raw_body):
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Invalid QQ Ed25519 webhook signature",
                    )

            if op == 0:
                event = self.parse_event(payload)
                if event is not None:
                    await bus.publish(event)
                return {"op": 12, "d": 0}

            return {"op": 12, "d": 0}

        return router
