"""WeCom (Enterprise WeChat / 企业微信) self-built app adapter for GGMate.

Supports:
- Standard WeCom callback signature verification & AES-256-CBC (32-byte PKCS#7) crypto
- GET callback URL verification (echostr)
- POST encrypted XML inbound webhook with immediate 200 "success" ack & async dispatch
- Inbound text & image messages (media download for multimodal vision)
- Outbound text (UTF-8 byte-safe chunking <= 1900 bytes) & image upload/send
- Access-token caching with automatic refresh & retry on 40014/42001/40001
- Optional fixed egress HTTPS proxy with X-Proxy-Token and custom CA certificate
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import os
import re
import ssl
import struct
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any

import httpx
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

from ggmate.adapters.base import BaseAdapter
from ggmate.config import WeComAdapterConfig
from ggmate.core.bus import EventBus
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, Platform

logger = logging.getLogger(__name__)

_DATA_URI_RE = re.compile(r"^data:([^;]+);base64,", re.IGNORECASE)
_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MiB safety limit
_DEDUPE_MAX_SIZE = 2048
_TOKEN_EXPIRED_ERRCODES = {40001, 40014, 42001}
_PKCS7_BLOCK_SIZE = 32


class WeComCryptoError(ValueError):
    """Raised when WeCom callback signature or AES decryption fails."""


class WeComCrypto:
    """WeCom official callback signature & AES-256-CBC (32-byte PKCS#7) helper."""

    def __init__(self, *, token: str, encoding_aes_key: str, corp_id: str) -> None:
        self.token = token
        self.corp_id = corp_id
        raw_key = base64.b64decode(f"{encoding_aes_key.strip()}=")
        if len(raw_key) != 32:
            raise WeComCryptoError("Invalid WeCom EncodingAESKey length (expected 32 decoded bytes)")
        self._aes_key = raw_key
        self._iv = raw_key[:16]

    def compute_signature(self, timestamp: str, nonce: str, encrypted: str) -> str:
        items = sorted([self.token, timestamp, nonce, encrypted])
        return hashlib.sha1("".join(items).encode("utf-8")).hexdigest()

    def verify_signature(self, signature: str, timestamp: str, nonce: str, encrypted: str) -> bool:
        if not signature or not self.token:
            return False
        expected = self.compute_signature(timestamp, nonce, encrypted)
        return hmac.compare_digest(expected, signature.strip().lower())

    def encrypt(self, plaintext: bytes) -> str:
        """Encrypt plaintext bytes into WeCom base64 ciphertext."""
        random_prefix = os.urandom(16)
        msg_len = struct.pack("!I", len(plaintext))
        raw = random_prefix + msg_len + plaintext + self.corp_id.encode("utf-8")
        pad_len = _PKCS7_BLOCK_SIZE - (len(raw) % _PKCS7_BLOCK_SIZE)
        if pad_len == 0:
            pad_len = _PKCS7_BLOCK_SIZE
        padded = raw + bytes([pad_len]) * pad_len

        cipher = Cipher(algorithms.AES(self._aes_key), modes.CBC(self._iv))
        encryptor = cipher.encryptor()
        encrypted = encryptor.update(padded) + encryptor.finalize()
        return base64.b64encode(encrypted).decode("ascii")

    def decrypt(self, encrypted_b64: str) -> bytes:
        """Decrypt WeCom base64 ciphertext and verify trailing corp_id."""
        try:
            ciphertext = base64.b64decode(encrypted_b64)
        except Exception as exc:
            raise WeComCryptoError("Invalid base64 ciphertext") from exc

        if not ciphertext or len(ciphertext) % 16 != 0:
            raise WeComCryptoError("Ciphertext length is not a multiple of AES block size")

        cipher = Cipher(algorithms.AES(self._aes_key), modes.CBC(self._iv))
        decryptor = cipher.decryptor()
        padded = decryptor.update(ciphertext) + decryptor.finalize()

        if not padded:
            raise WeComCryptoError("Empty decrypted payload")
        pad_len = padded[-1]
        if pad_len < 1 or pad_len > _PKCS7_BLOCK_SIZE or pad_len > len(padded):
            raise WeComCryptoError("Invalid PKCS#7 padding length")
        if padded[-pad_len:] != bytes([pad_len]) * pad_len:
            raise WeComCryptoError("Corrupted PKCS#7 padding bytes")

        plain = padded[:-pad_len]
        if len(plain) < 20:
            raise WeComCryptoError("Decrypted payload too short")

        msg_len = struct.unpack("!I", plain[16:20])[0]
        if 20 + msg_len > len(plain):
            raise WeComCryptoError("Decrypted message length exceeds payload size")

        content = plain[20 : 20 + msg_len]
        received_corp_id = plain[20 + msg_len :].decode("utf-8", errors="replace")
        if self.corp_id and received_corp_id != self.corp_id:
            raise WeComCryptoError("WeCom CorpID mismatch in decrypted payload")
        return content


def _split_utf8_chunks(text: str, max_bytes: int = 1900) -> list[str]:
    """Split text into chunks whose UTF-8 byte length never exceeds max_bytes."""
    raw = text.strip()
    if not raw:
        return []
    if len(raw.encode("utf-8")) <= max_bytes:
        return [raw]

    chunks: list[str] = []
    current_lines: list[str] = []
    current_bytes = 0

    def _flush() -> None:
        nonlocal current_lines, current_bytes
        if current_lines:
            chunks.append("\n".join(current_lines))
            current_lines = []
            current_bytes = 0

    for line in raw.splitlines():
        line_bytes = len(line.encode("utf-8"))
        if line_bytes > max_bytes:
            _flush()
            buf: list[str] = []
            buf_bytes = 0
            for ch in line:
                ch_bytes = len(ch.encode("utf-8"))
                if buf_bytes + ch_bytes > max_bytes and buf:
                    chunks.append("".join(buf))
                    buf = [ch]
                    buf_bytes = ch_bytes
                else:
                    buf.append(ch)
                    buf_bytes += ch_bytes
            if buf:
                chunks.append("".join(buf))
            continue

        sep_bytes = 1 if current_lines else 0
        if current_bytes + sep_bytes + line_bytes > max_bytes:
            _flush()
            current_lines.append(line)
            current_bytes = line_bytes
        else:
            current_lines.append(line)
            current_bytes += sep_bytes + line_bytes

    _flush()
    return chunks


def _xml_text(root: ET.Element, tag: str) -> str:
    node = root.find(tag)
    if node is None or node.text is None:
        return ""
    return node.text.strip()


def _mime_to_ext(mime_type: str) -> str:
    low = mime_type.lower()
    if "jpeg" in low or "jpg" in low:
        return "jpg"
    if "gif" in low:
        return "gif"
    if "webp" in low:
        return "webp"
    return "png"


class WeComAdapter(BaseAdapter):
    """Official WeCom self-built app adapter."""

    platform = Platform.WECOM

    def __init__(self, config: WeComAdapterConfig) -> None:
        self.config = config
        self._http: httpx.AsyncClient | None = None
        self._crypto: WeComCrypto | None = None
        self._token_lock = asyncio.Lock()
        self._access_token: str = ""
        self._token_expires_at: float = 0.0
        self._seen_msg_ids: OrderedDict[str, float] = OrderedDict()
        self._bg_tasks: set[asyncio.Task[Any]] = set()

    def _get_crypto(self) -> WeComCrypto:
        if self._crypto is None:
            if not self.config.token or not self.config.encoding_aes_key or not self.config.corp_id:
                raise WeComCryptoError(
                    "WeCom adapter requires corp_id, token, and encoding_aes_key for callbacks"
                )
            self._crypto = WeComCrypto(
                token=self.config.token,
                encoding_aes_key=self.config.encoding_aes_key,
                corp_id=self.config.corp_id,
            )
        return self._crypto

    def _build_http_client(self) -> httpx.AsyncClient:
        headers: dict[str, str] = {}
        if self.config.proxy_token:
            headers["X-Proxy-Token"] = self.config.proxy_token

        verify: bool | ssl.SSLContext = True
        if self.config.proxy_ca_cert:
            verify = ssl.create_default_context(cafile=self.config.proxy_ca_cert)

        return httpx.AsyncClient(
            timeout=20.0,
            trust_env=False,
            verify=verify,
            headers=headers,
        )

    async def start(self) -> None:
        if self._http is None:
            self._http = self._build_http_client()
        logger.info(
            "WeCom adapter started (api_base_url=%s, agent_id=%s, webhook=%s)",
            self.config.api_base_url,
            self.config.agent_id,
            self.config.webhook_path,
        )

    async def stop(self) -> None:
        pending = list(self._bg_tasks)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self._bg_tasks.clear()
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    def _is_duplicate(self, msg_id: str) -> bool:
        if not msg_id:
            return False
        if msg_id in self._seen_msg_ids:
            self._seen_msg_ids.move_to_end(msg_id)
            return True
        self._seen_msg_ids[msg_id] = time.time()
        while len(self._seen_msg_ids) > _DEDUPE_MAX_SIZE:
            self._seen_msg_ids.popitem(last=False)
        return False

    async def _get_access_token(self, *, force_refresh: bool = False) -> str:
        now = time.monotonic()
        if not force_refresh and self._access_token and now < self._token_expires_at:
            return self._access_token

        async with self._token_lock:
            now = time.monotonic()
            if not force_refresh and self._access_token and now < self._token_expires_at:
                return self._access_token

            if self._http is None:
                self._http = self._build_http_client()

            url = f"{self.config.api_base_url.rstrip('/')}/cgi-bin/gettoken"
            resp = await self._http.get(
                url,
                params={"corpid": self.config.corp_id, "corpsecret": self.config.secret},
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("errcode", 0) != 0 or not data.get("access_token"):
                raise RuntimeError(f"WeCom gettoken failed: {data}")

            self._access_token = str(data["access_token"])
            expires_in = int(data.get("expires_in", 7200))
            self._token_expires_at = time.monotonic() + max(60, expires_in - 300)
            return self._access_token

    async def _api_post(
        self,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._http is None:
            self._http = self._build_http_client()

        base = self.config.api_base_url.rstrip("/")
        url = f"{base}{path}"

        for attempt in range(2):
            token = await self._get_access_token(force_refresh=(attempt == 1))
            merged_params = dict(params or {})
            merged_params["access_token"] = token
            resp = await self._http.post(
                url,
                params=merged_params,
                json=json_body,
                files=files,
            )
            resp.raise_for_status()
            data = resp.json()
            errcode = int(data.get("errcode", 0))
            if errcode in _TOKEN_EXPIRED_ERRCODES and attempt == 0:
                logger.warning("WeCom token rejected (errcode=%s), refreshing and retrying", errcode)
                continue
            if errcode != 0:
                logger.warning("WeCom API %s returned errcode=%s: %s", path, errcode, data.get("errmsg"))
            return data

        return {"errcode": -1, "errmsg": "unexpected retry exit"}

    async def _download_media_b64(self, media_id: str) -> tuple[str, str] | None:
        if not media_id:
            return None
        if self._http is None:
            self._http = self._build_http_client()

        base = self.config.api_base_url.rstrip("/")
        url = f"{base}/cgi-bin/media/get"
        for attempt in range(2):
            token = await self._get_access_token(force_refresh=(attempt == 1))
            resp = await self._http.get(
                url,
                params={"access_token": token, "media_id": media_id},
            )
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if "application/json" in ctype or "text/plain" in ctype:
                try:
                    err = resp.json()
                    if int(err.get("errcode", 0)) in _TOKEN_EXPIRED_ERRCODES and attempt == 0:
                        continue
                    logger.warning("WeCom media/get failed for %s: %s", media_id, err)
                except Exception:
                    logger.warning("WeCom media/get returned non-image body for %s", media_id)
                return None

            raw = resp.content
            if not raw or len(raw) > _MAX_IMAGE_BYTES:
                logger.warning("WeCom media/get skipped (size=%d)", len(raw))
                return None
            mime = ctype.split(";", 1)[0].strip() or "image/jpeg"
            return base64.b64encode(raw).decode("ascii"), mime
        return None

    async def _fetch_external_image(self, url: str) -> tuple[bytes, str] | None:
        try:
            async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                if len(resp.content) > _MAX_IMAGE_BYTES:
                    logger.warning("Outbound image URL exceeds 10 MiB limit: %s", url)
                    return None
                mime = resp.headers.get("content-type", "image/png").split(";", 1)[0].strip()
                return resp.content, mime or "image/png"
        except Exception as exc:
            logger.warning("Failed to fetch outbound image URL %s: %s", url, exc)
            return None

    async def _upload_image_bytes(self, image_bytes: bytes, mime_type: str = "image/png") -> str:
        ext = _mime_to_ext(mime_type)
        data = await self._api_post(
            "/cgi-bin/media/upload",
            params={"type": "image"},
            files={"media": (f"ggmate.{ext}", image_bytes, mime_type)},
        )
        media_id = str(data.get("media_id") or "")
        if not media_id:
            logger.warning("WeCom media/upload returned no media_id: %s", data)
        return media_id

    async def _send_payload(self, msg: OutboundMessage, body: dict[str, Any]) -> dict[str, Any]:
        if msg.chat_type == ChatType.GROUP:
            payload = {"chatid": msg.channel_id, **body}
            return await self._api_post("/cgi-bin/appchat/send", json_body=payload)

        target_user = msg.user_id or msg.channel_id
        payload = {
            "touser": target_user,
            "agentid": self.config.agent_id,
            **body,
        }
        return await self._api_post("/cgi-bin/message/send", json_body=payload)

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        if not self.config.corp_id or not self.config.secret:
            return {"ok": False, "error": "WeCom corp_id or secret is not configured"}

        results: list[dict[str, Any]] = []
        text_parts = [seg.text for seg in msg.segments if seg.type == "text" and seg.text]
        full_text = "\n".join(text_parts).strip()

        if full_text:
            for chunk in _split_utf8_chunks(full_text, self.config.max_text_chunk_bytes):
                res = await self._send_payload(
                    msg,
                    {"msgtype": "text", "text": {"content": chunk}},
                )
                results.append(res)

        for seg in msg.segments:
            if seg.type != "image":
                continue
            image_bytes: bytes | None = None
            mime_type = seg.mime_type or "image/png"
            if seg.base64_data:
                raw_b64 = seg.base64_data.strip()
                m = _DATA_URI_RE.match(raw_b64)
                if m:
                    mime_type = m.group(1)
                    raw_b64 = raw_b64[m.end() :]
                try:
                    image_bytes = base64.b64decode(raw_b64)
                except Exception as exc:
                    logger.warning("Invalid base64 image in OutboundMessage: %s", exc)
                    continue
            elif seg.url:
                fetched = await self._fetch_external_image(seg.url)
                if fetched is not None:
                    image_bytes, mime_type = fetched

            if not image_bytes:
                continue
            if len(image_bytes) > _MAX_IMAGE_BYTES:
                logger.warning("Skipping WeCom outbound image exceeding 10 MiB")
                continue

            media_id = await self._upload_image_bytes(image_bytes, mime_type=mime_type)
            if media_id:
                res = await self._send_payload(
                    msg,
                    {"msgtype": "image", "image": {"media_id": media_id}},
                )
                results.append(res)

        ok = bool(results) and all(int(r.get("errcode", 0)) == 0 for r in results)
        return {"ok": ok, "results": results}

    def parse_xml_event(self, xml_bytes: bytes) -> tuple[MessageEvent | None, str]:
        """Parse decrypted WeCom XML into a MessageEvent and optional image media_id."""
        try:
            root = ET.fromstring(xml_bytes)
        except ET.ParseError as exc:
            logger.warning("Failed to parse WeCom XML: %s", exc)
            return None, ""

        msg_type = _xml_text(root, "MsgType").lower()
        if msg_type not in ("text", "image"):
            logger.debug("Ignoring WeCom MsgType=%s", msg_type)
            return None, ""

        msg_id = _xml_text(root, "MsgId")
        if self._is_duplicate(msg_id):
            logger.debug("Skipping duplicate WeCom MsgId=%s", msg_id)
            return None, ""

        create_time_str = _xml_text(root, "CreateTime")
        try:
            create_ts = int(create_time_str) if create_time_str else int(time.time())
        except ValueError:
            create_ts = int(time.time())

        if (
            self.config.max_message_age_seconds > 0
            and abs(time.time() - create_ts) > self.config.max_message_age_seconds
        ):
            logger.debug("Skipping stale WeCom message MsgId=%s (ts=%s)", msg_id, create_ts)
            return None, ""

        from_user = _xml_text(root, "FromUserName")
        if not from_user:
            return None, ""

        agent_id = _xml_text(root, "AgentID") or str(self.config.agent_id)
        raw_payload: dict[str, Any] = {
            "MsgType": msg_type,
            "FromUserName": from_user,
            "ToUserName": _xml_text(root, "ToUserName"),
            "CreateTime": create_ts,
            "MsgId": msg_id,
            "AgentID": agent_id,
        }

        if msg_type == "text":
            content = _xml_text(root, "Content")
            if not content:
                return None, ""
            raw_payload["Content"] = content
            event = MessageEvent(
                event_id=msg_id or f"wecom-{create_ts}-{from_user}",
                platform=Platform.WECOM,
                bot_id=agent_id,
                chat_type=ChatType.PRIVATE,
                channel_id=from_user,
                user_id=from_user,
                user_name=from_user,
                raw_text=content,
                clean_text=content,
                segments=[MediaSegment.from_text(content)],
                is_mentioned=True,
                timestamp=datetime.fromtimestamp(create_ts, tz=UTC),
                raw_payload=raw_payload,
            )
            return event, ""

        # Image message
        media_id = _xml_text(root, "MediaId")
        pic_url = _xml_text(root, "PicUrl")
        raw_payload["MediaId"] = media_id
        raw_payload["PicUrl"] = pic_url
        segments: list[MediaSegment] = []
        if pic_url:
            segments.append(MediaSegment.from_image(url=pic_url))

        event = MessageEvent(
            event_id=msg_id or f"wecom-img-{create_ts}-{from_user}",
            platform=Platform.WECOM,
            bot_id=agent_id,
            chat_type=ChatType.PRIVATE,
            channel_id=from_user,
            user_id=from_user,
            user_name=from_user,
            raw_text="",
            clean_text="",
            segments=segments,
            is_mentioned=True,
            timestamp=datetime.fromtimestamp(create_ts, tz=UTC),
            raw_payload=raw_payload,
        )
        return event, media_id

    async def _dispatch_async(
        self, bus: EventBus, event: MessageEvent, image_media_id: str
    ) -> None:
        try:
            if image_media_id and self.config.download_inbound_images:
                downloaded = await self._download_media_b64(image_media_id)
                if downloaded is not None:
                    b64_data, mime = downloaded
                    event.segments = [MediaSegment.from_image(base64_data=b64_data, mime_type=mime)]
            await bus.publish(event)
        except Exception:
            logger.exception("Error dispatching WeCom event %s", event.event_id)

    def _spawn_dispatch(self, bus: EventBus, event: MessageEvent, image_media_id: str) -> None:
        task = asyncio.create_task(self._dispatch_async(bus, event, image_media_id))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    def build_router(self, bus: EventBus) -> APIRouter:
        router = APIRouter()

        @router.get(self.config.webhook_path)
        async def wecom_verify(
            msg_signature: str = Query(...),
            timestamp: str = Query(...),
            nonce: str = Query(...),
            echostr: str = Query(...),
        ) -> PlainTextResponse:
            try:
                crypto = self._get_crypto()
                if not crypto.verify_signature(msg_signature, timestamp, nonce, echostr):
                    raise HTTPException(status_code=403, detail="Invalid WeCom signature")
                plaintext = crypto.decrypt(echostr)
            except WeComCryptoError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            return PlainTextResponse(content=plaintext.decode("utf-8", errors="replace"))

        @router.post(self.config.webhook_path)
        async def wecom_webhook(
            request: Request,
            msg_signature: str = Query(...),
            timestamp: str = Query(...),
            nonce: str = Query(...),
        ) -> PlainTextResponse:
            raw_body = await request.body()
            try:
                outer = ET.fromstring(raw_body)
            except ET.ParseError as exc:
                raise HTTPException(status_code=400, detail="Invalid XML payload") from exc

            encrypted = _xml_text(outer, "Encrypt")
            if not encrypted:
                raise HTTPException(status_code=400, detail="Missing Encrypt element")

            try:
                crypto = self._get_crypto()
                if not crypto.verify_signature(msg_signature, timestamp, nonce, encrypted):
                    raise HTTPException(status_code=403, detail="Invalid WeCom signature")
                xml_bytes = crypto.decrypt(encrypted)
            except WeComCryptoError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc

            event, image_media_id = self.parse_xml_event(xml_bytes)
            if event is not None:
                self._spawn_dispatch(bus, event, image_media_id)

            return PlainTextResponse(content="success")

        return router
