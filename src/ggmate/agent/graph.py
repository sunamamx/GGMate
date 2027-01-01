"""Autonomous LangGraph AI Agent loop with dynamic tool discovery and multi-turn memory."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ggmate.agent.llm import BaseLLMClient, ToolCallRequest
from ggmate.agent.memory import MemoryManager, estimate_tokens
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, ToolContext
from ggmate.core.group_chat import (
    GROUP_SAFETY_GUARDRAIL_PROMPT,
    PROACTIVE_CHAT_STYLE_PROMPT,
    GroupChatManager,
)
from ggmate.core.plugin_sdk import PluginRegistry

logger = logging.getLogger(__name__)

MultimodalPreprocessor = Callable[
    [MessageEvent, ToolContext],
    Awaitable[str | list[dict[str, Any]] | None],
]

DEFAULT_SYSTEM_PROMPT = (
    "You are GGMate, a helpful, concise, autonomous AI assistant specializing in "
    "Genshin Impact, Honkai: Star Rail, and general chat assistance. "
    "When a user asks for game stats, DPS calculations, real-time resin/stamina notes, "
    "daily check-in, knowledge lookup, build cards/infographics, or reminders, invoke the "
    "appropriate tool rather than guessing numbers. When answering character build or team "
    "comp questions, you may also call kb_find_image to attach a saved infographic card if "
    "available. When query_player_panel returns with an attached panel card image, do NOT "
    "output raw Markdown tables (chat apps like WeChat/QQ do not render them); instead give "
    "2-4 concise, insightful sentences highlighting strengths or upgrade priorities. Never "
    "invent damage numbers, character names, or user cookies. Reply in the same language "
    "the user uses."
)

FALLBACK_ERROR_REPLY = (
    "Sorry, I ran into a temporary issue while processing your request. Please try again shortly."
)

MAX_STEPS_FALLBACK_REPLY = (
    "I reached the maximum tool-execution step limit while working on your request. "
    "Please try breaking it down or providing more specific details."
)


class AgentState(TypedDict):
    event: MessageEvent
    ctx: ToolContext
    user_text: str
    user_content: str | list[dict[str, Any]]
    memory_context: str
    messages: list[dict[str, Any]]
    pending_tool_calls: list[ToolCallRequest]
    steps: int
    outbound_images: list[MediaSegment]
    final_reply: str
    error: str | None


def _build_default_user_content(event: MessageEvent) -> tuple[str, str | list[dict[str, Any]]]:
    """Extract plain text and optional OpenAI-compatible multimodal blocks from MessageEvent."""
    text = (event.clean_text or event.raw_text or "").strip()
    image_blocks: list[dict[str, Any]] = []
    for seg in event.segments:
        if seg.type != "image":
            continue
        if seg.url:
            image_blocks.append({"type": "image_url", "image_url": {"url": seg.url}})
        elif seg.base64_data:
            mime = seg.mime_type or "image/png"
            data_url = f"data:{mime};base64,{seg.base64_data}"
            image_blocks.append({"type": "image_url", "image_url": {"url": data_url}})

    if image_blocks:
        blocks: list[dict[str, Any]] = []
        if text:
            blocks.append({"type": "text", "text": text})
        blocks.extend(image_blocks)
        return text or "[image]", blocks

    return text, text


def _serialize_tool_result(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(result)


def _is_skip_reply(text: str) -> bool:
    stripped = text.strip().upper()
    return stripped == "SKIP" or stripped.startswith("[SKIP]")


class AutonomousAgent:
    """Fully autonomous LangGraph agent wired as HybridRouter.ai_fallback_handler.

    Graph topology (zero human-approval interrupts):
        START -> load_memory -> llm_call -> (execute_tools -> llm_call)* -> save_memory -> END
    """

    def __init__(
        self,
        *,
        llm: BaseLLMClient,
        registry: PluginRegistry,
        memory: MemoryManager,
        max_steps: int = 6,
        system_prompt: str | None = None,
        multimodal_preprocessor: MultimodalPreprocessor | None = None,
        group_chat: GroupChatManager | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.memory = memory
        self.max_steps = max(1, int(max_steps))
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.multimodal_preprocessor = multimodal_preprocessor
        self.group_chat = group_chat
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder: StateGraph[AgentState] = StateGraph(AgentState)
        builder.add_node("load_memory", self._node_load_memory)
        builder.add_node("llm_call", self._node_llm_call)
        builder.add_node("execute_tools", self._node_execute_tools)
        builder.add_node("save_memory", self._node_save_memory)

        builder.add_edge(START, "load_memory")
        builder.add_edge("load_memory", "llm_call")
        builder.add_conditional_edges(
            "llm_call",
            self._route_after_llm,
            {
                "execute_tools": "execute_tools",
                "save_memory": "save_memory",
            },
        )
        builder.add_edge("execute_tools", "llm_call")
        builder.add_edge("save_memory", END)
        return builder.compile()

    def _use_group_timeline(self, ctx: ToolContext) -> bool:
        return (
            ctx.chat_type in (ChatType.GROUP, ChatType.GUILD_CHANNEL)
            and self.group_chat is not None
            and self.group_chat.config.ambient_window_size > 0
        )

    async def _node_load_memory(self, state: AgentState) -> dict[str, Any]:
        ctx = state["ctx"]
        use_group_timeline = self._use_group_timeline(ctx)
        if use_group_timeline and self.group_chat is not None:
            await self.group_chat.hydrate_ambient(ctx.platform.value, ctx.channel_id)

        history, memory_ctx = await self.memory.load_context(
            platform=ctx.platform.value,
            chat_type=ctx.chat_type.value,
            channel_id=ctx.channel_id,
            user_id=ctx.user_id,
            include_short_term=not use_group_timeline,
        )

        sys_prompt = self.system_prompt
        if memory_ctx:
            sys_prompt = f"{sys_prompt}\n\n{memory_ctx}"

        event = state["event"]
        chat_mode = str(event.raw_payload.get("_ggmate_chat_mode") or "")
        if ctx.chat_type in (ChatType.GROUP, ChatType.GUILD_CHANNEL) and self.group_chat is not None:
            sys_prompt = f"{sys_prompt}\n\n{GROUP_SAFETY_GUARDRAIL_PROMPT}"
            if chat_mode in ("proactive", "active_chat"):
                sys_prompt = f"{sys_prompt}\n\n{PROACTIVE_CHAT_STYLE_PROMPT}"
            ambient_ctx = self.group_chat.format_ambient_context(
                ctx.platform.value, ctx.channel_id, exclude_latest=True
            )
            if ambient_ctx:
                sys_prompt = f"{sys_prompt}\n\n{ambient_ctx}"

        user_content = state["user_content"]
        if (
            chat_mode in ("proactive", "active_chat")
            and isinstance(user_content, str)
            and event.user_name
        ):
            user_content = f"[{event.user_name}]: {user_content}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_content})

        return {
            "memory_context": memory_ctx,
            "messages": messages,
            "pending_tool_calls": [],
            "steps": 0,
            "final_reply": "",
            "error": None,
        }

    async def _node_llm_call(self, state: AgentState) -> dict[str, Any]:
        # Dynamically fetch tools on every call so tools added later (e.g. RAG/Scheduler) are visible.
        tool_specs = self.registry.get_tools()
        tool_schemas = [spec.json_schema() for spec in tool_specs] if tool_specs else None

        try:
            response = await self.llm.chat(state["messages"], tools=tool_schemas)
        except Exception as exc:
            logger.exception("LLM invocation failed: %s", exc)
            return {
                "pending_tool_calls": [],
                "final_reply": FALLBACK_ERROR_REPLY,
                "error": str(exc),
            }

        if response.tool_calls:
            if state["steps"] >= self.max_steps:
                logger.warning(
                    "AutonomousAgent hit max_steps=%d for user=%s; terminating tool loop.",
                    self.max_steps,
                    state["ctx"].user_id,
                )
                fallback_text = (response.content or "").strip() or MAX_STEPS_FALLBACK_REPLY
                return {
                    "pending_tool_calls": [],
                    "final_reply": fallback_text,
                }

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in response.tool_calls
                ],
            }
            return {
                "messages": [*state["messages"], assistant_msg],
                "pending_tool_calls": response.tool_calls,
            }

        reply_text = (response.content or "").strip()
        return {
            "pending_tool_calls": [],
            "final_reply": reply_text,
        }

    @staticmethod
    def _route_after_llm(state: AgentState) -> str:
        if state.get("pending_tool_calls"):
            return "execute_tools"
        return "save_memory"

    async def _node_execute_tools(self, state: AgentState) -> dict[str, Any]:
        ctx = state["ctx"]
        new_messages = list(state["messages"])
        outbound_images = list(state.get("outbound_images") or [])

        for tc in state["pending_tool_calls"]:
            try:
                result = await self.registry.execute_tool(tc.name, tc.arguments, ctx)
                if isinstance(result, dict) and "_outbound_images" in result:
                    sanitized = dict(result)
                    raw_images = sanitized.pop("_outbound_images", None) or []
                    for item in raw_images:
                        if isinstance(item, MediaSegment):
                            outbound_images.append(item)
                        elif isinstance(item, dict):
                            outbound_images.append(
                                MediaSegment.from_image(
                                    url=item.get("url"),
                                    base64_data=item.get("base64_data"),
                                    mime_type=str(item.get("mime_type") or "image/jpeg"),
                                )
                            )
                    content = _serialize_tool_result(sanitized)
                else:
                    content = _serialize_tool_result(result)
            except Exception as exc:
                logger.warning("Tool '%s' failed: %s", tc.name, exc)
                content = json.dumps({"error": str(exc)}, ensure_ascii=False)

            new_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": content,
                }
            )

        return {
            "messages": new_messages,
            "pending_tool_calls": [],
            "steps": state["steps"] + 1,
            "outbound_images": outbound_images,
        }

    async def _node_save_memory(self, state: AgentState) -> dict[str, Any]:
        final_reply = state.get("final_reply") or ""
        if state.get("error") or not final_reply or _is_skip_reply(final_reply):
            return {}
        ctx = state["ctx"]
        # In group chats with ambient timeline enabled, HybridRouter records the reply into
        # the unified group timeline so we avoid duplicating turns in per-user ShortTermMemory.
        if self._use_group_timeline(ctx):
            return {}
        try:
            sys_msg = state["messages"][0].get("content", "") if state.get("messages") else ""
            await self.memory.save_turn(
                platform=ctx.platform.value,
                chat_type=ctx.chat_type.value,
                channel_id=ctx.channel_id,
                user_id=ctx.user_id,
                user_text=state["user_text"],
                assistant_text=final_reply,
                user_segments=state["event"].segments,
                extra_tokens=estimate_tokens(str(sys_msg)),
            )
        except Exception as exc:
            logger.warning("Failed to persist conversation turn to memory: %s", exc)
        return {}

    async def handle(self, event: MessageEvent, ctx: ToolContext) -> OutboundMessage | None:
        """Handle a natural-language MessageEvent (HybridRouter.ai_fallback_handler contract)."""
        user_text, user_content = _build_default_user_content(event)

        if self.multimodal_preprocessor is not None:
            try:
                processed = await self.multimodal_preprocessor(event, ctx)
                if isinstance(processed, str) and processed.strip():
                    user_text = processed.strip()
                    user_content = user_text
                elif isinstance(processed, list) and processed:
                    user_content = processed
                    text_parts = [
                        str(block.get("text", "")).strip()
                        for block in processed
                        if isinstance(block, dict) and block.get("type") == "text"
                    ]
                    joined = " ".join(p for p in text_parts if p)
                    if joined:
                        user_text = joined
            except Exception as exc:
                logger.warning("Multimodal preprocessor failed (%s); using raw event text.", exc)

        if not user_text and not user_content:
            return None

        initial_state: AgentState = {
            "event": event,
            "ctx": ctx,
            "user_text": user_text,
            "user_content": user_content,
            "memory_context": "",
            "messages": [],
            "pending_tool_calls": [],
            "steps": 0,
            "outbound_images": [],
            "final_reply": "",
            "error": None,
        }

        try:
            final_state = await self._graph.ainvoke(initial_state)
            reply = (final_state.get("final_reply") or "").strip()
            images = list(final_state.get("outbound_images") or [])
            if _is_skip_reply(reply) and not images:
                return None
            if not reply and not images:
                return None
            chat_mode = str(event.raw_payload.get("_ggmate_chat_mode") or "")
            reply_to_id = None if chat_mode in ("proactive", "active_chat") else event.event_id
            if not images:
                return OutboundMessage(
                    platform=event.platform,
                    bot_id=event.bot_id,
                    chat_type=event.chat_type,
                    channel_id=event.channel_id,
                    user_id=event.user_id,
                    reply_to_id=reply_to_id,
                    segments=[MediaSegment.from_text(reply)],
                )
            segments: list[MediaSegment] = []
            if reply and not _is_skip_reply(reply):
                segments.append(MediaSegment.from_text(reply))
            segments.extend(images)
            return OutboundMessage(
                platform=event.platform,
                bot_id=event.bot_id,
                chat_type=event.chat_type,
                channel_id=event.channel_id,
                user_id=event.user_id,
                reply_to_id=reply_to_id,
                segments=segments,
            )
        except Exception as exc:
            logger.exception("AutonomousAgent graph execution failed: %s", exc)
            return OutboundMessage.reply_text(event, FALLBACK_ERROR_REPLY)
