"""Multimodal preprocessing pipeline: Vision image blocks, Whisper ASR, and OpenAI-compatible TTS."""

from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

from ggmate.config import MultimodalConfig
from ggmate.core.events import MediaSegment, MessageEvent, ToolContext

logger = logging.getLogger(__name__)

_MIME_TO_EXT: dict[str, str] = {
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/ogg": "ogg",
    "audio/webm": "webm",
    "audio/mp4": "m4a",
    "audio/m4a": "m4a",
    "audio/flac": "flac",
    "audio/amr": "amr",
}


def _strip_data_url_prefix(data: str) -> str:
    if data.startswith("data:") and "," in data:
        return data.split(",", 1)[1]
    return data


def _guess_audio_filename(mime_type: str | None) -> tuple[str, str]:
    clean_mime = (mime_type or "audio/mpeg").split(";")[0].strip().lower() or "audio/mpeg"
    ext = _MIME_TO_EXT.get(clean_mime, "mp3")
    return f"audio.{ext}", clean_mime


class MultimodalPipeline:
    """Handles inbound audio transcription (ASR), outbound TTS, and vision block formatting."""

    def __init__(
        self,
        config: MultimodalConfig | None = None,
        *,
        api_key: str = "",
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.config = config or MultimodalConfig()
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout_seconds)
            self._owns_client = True
        return self._client

    def _auth_headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def transcribe_audio(self, segment: MediaSegment) -> str:
        """Transcribe an inbound audio MediaSegment via an OpenAI-compatible `/audio/transcriptions` API."""
        if segment.type != "audio":
            raise ValueError(f"Expected audio segment, got '{segment.type}'")
        base_url = self.config.asr_base_url.strip().rstrip("/")
        if not base_url:
            raise RuntimeError("ASR endpoint is not configured (asr_base_url is empty).")

        client = self._get_client()
        mime_type = segment.mime_type

        if segment.base64_data:
            raw_b64 = _strip_data_url_prefix(segment.base64_data)
            audio_bytes = base64.b64decode(raw_b64)
        elif segment.url:
            dl_resp = await client.get(segment.url)
            dl_resp.raise_for_status()
            audio_bytes = dl_resp.content
            if not mime_type:
                mime_type = dl_resp.headers.get("content-type", "audio/mpeg")
        else:
            raise ValueError("Audio segment must provide either base64_data or url.")

        filename, resolved_mime = _guess_audio_filename(mime_type)
        endpoint = f"{base_url}/audio/transcriptions"
        resp = await client.post(
            endpoint,
            headers=self._auth_headers(),
            data={"model": self.config.asr_model},
            files={"file": (filename, audio_bytes, resolved_mime)},
        )
        resp.raise_for_status()

        content_type = resp.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            payload = resp.json()
            if isinstance(payload, dict) and "text" in payload:
                return str(payload["text"]).strip()
        return resp.text.strip()

    async def synthesize_speech(self, text: str) -> MediaSegment:
        """Synthesize text to speech via an OpenAI-compatible `/audio/speech` API."""
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")
        base_url = self.config.tts_base_url.strip().rstrip("/")
        if not base_url:
            raise RuntimeError("TTS endpoint is not configured (tts_base_url is empty).")

        client = self._get_client()
        endpoint = f"{base_url}/audio/speech"
        resp = await client.post(
            endpoint,
            headers=self._auth_headers(),
            json={
                "model": self.config.tts_model,
                "voice": self.config.tts_voice,
                "input": clean_text,
                "response_format": "mp3",
            },
        )
        resp.raise_for_status()

        mime_type = (
            resp.headers.get("content-type", "audio/mpeg").split(";")[0].strip() or "audio/mpeg"
        )
        encoded = base64.b64encode(resp.content).decode("ascii")
        return MediaSegment.from_audio(base64_data=encoded, mime_type=mime_type)

    async def preprocess_event(
        self,
        event: MessageEvent,
        ctx: ToolContext | None = None,
    ) -> str | list[dict[str, Any]]:
        """Convert an inbound MessageEvent into text or OpenAI-compatible multimodal content blocks.

        Compatible with `AutonomousAgent.multimodal_preprocessor(event, ctx)` as well as direct
        single-argument `preprocess_event(event)` calls.
        """
        del ctx
        text_parts: list[str] = []
        base_text = (event.clean_text or event.raw_text or "").strip()
        if base_text:
            text_parts.append(base_text)

        asr_configured = bool(self.config.asr_base_url.strip())
        image_blocks: list[dict[str, Any]] = []

        for seg in event.segments:
            if seg.type == "audio" and asr_configured:
                try:
                    transcript = await self.transcribe_audio(seg)
                    if transcript:
                        text_parts.append(transcript)
                except Exception as exc:
                    logger.warning("Audio transcription failed for event %s: %s", event.event_id, exc)
            elif seg.type == "image" and self.config.vision_enabled:
                if seg.url:
                    image_blocks.append({"type": "image_url", "image_url": {"url": seg.url}})
                elif seg.base64_data:
                    if seg.base64_data.startswith("data:"):
                        data_url = seg.base64_data
                    else:
                        mime = seg.mime_type or "image/png"
                        data_url = f"data:{mime};base64,{seg.base64_data}"
                    image_blocks.append({"type": "image_url", "image_url": {"url": data_url}})

        combined_text = "\n".join(text_parts).strip()

        if image_blocks:
            blocks: list[dict[str, Any]] = []
            if combined_text:
                blocks.append({"type": "text", "text": combined_text})
            blocks.extend(image_blocks)
            return blocks

        return combined_text
