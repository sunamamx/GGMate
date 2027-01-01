"""Local Mock CLI & HTTP simulator adapter for instant offline testing."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ggmate.adapters.base import BaseAdapter
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, Platform


class MockMessageRequest(BaseModel):
    text: str = ""
    user_id: str = "mock_user"
    user_name: str = "MockUser"
    channel_id: str = "mock_channel"
    chat_type: ChatType = ChatType.PRIVATE
    is_mentioned: bool = False
    bot_id: str = "ggmate"
    segments: list[MediaSegment] = Field(default_factory=list)


class MockMessageResponse(BaseModel):
    handled: bool
    reply: OutboundMessage | None = None


class MockCLIAdapter(BaseAdapter):
    platform: Platform = Platform.MOCK_CLI

    def __init__(self) -> None:
        self.running: bool = False
        self.sent_messages: list[OutboundMessage] = []

    async def start(self) -> None:
        self.running = True

    async def stop(self) -> None:
        self.running = False

    async def send(self, msg: OutboundMessage) -> dict[str, Any]:
        self.sent_messages.append(msg)
        return {"ok": True, "platform": self.platform.value, "text": msg.text}


def build_mock_router(bus: Any) -> APIRouter:
    """Create FastAPI router exposing POST /api/v1/mock/message."""
    router = APIRouter(prefix="/api/v1/mock", tags=["mock"])

    @router.post("/message", response_model=MockMessageResponse)
    async def mock_message(req: MockMessageRequest) -> MockMessageResponse:
        segments = req.segments or ([MediaSegment.from_text(req.text)] if req.text else [])
        event = MessageEvent(
            platform=Platform.MOCK_CLI,
            bot_id=req.bot_id,
            chat_type=req.chat_type,
            channel_id=req.channel_id,
            user_id=req.user_id,
            user_name=req.user_name,
            raw_text=req.text,
            clean_text=req.text.strip(),
            segments=segments,
            is_mentioned=req.is_mentioned,
        )
        reply = await bus.publish(event)
        return MockMessageResponse(handled=reply is not None, reply=reply)

    return router


async def _interactive_cli_loop() -> None:
    from ggmate.config import load_settings
    from ggmate.core.bus import EventBus
    from ggmate.core.guard import Guard

    settings = load_settings()
    guard = Guard(settings.guard)
    bus = EventBus(guard=guard)
    adapter = MockCLIAdapter()
    bus.register_adapter(adapter)
    await bus.start_adapters()
    print(f"{settings.app.name} Mock CLI ready. Type 'exit' to quit.")
    try:
        while True:
            try:
                line = await asyncio.to_thread(input, "you> ")
            except EOFError:
                break
            text = line.strip()
            if text.lower() in {"exit", "quit"}:
                break
            if not text:
                continue
            event = MessageEvent(
                platform=Platform.MOCK_CLI,
                channel_id="cli_private",
                user_id="cli_user",
                user_name="CLIUser",
                raw_text=text,
            )
            reply = await bus.publish(event)
            if reply:
                print(f"bot> {reply.text}")
            else:
                print("bot> (no reply)")
    finally:
        await bus.stop_adapters()


def run_cli() -> None:
    asyncio.run(_interactive_cli_loop())
