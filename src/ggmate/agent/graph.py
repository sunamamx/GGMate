"""Autonomous LangGraph AI Agent loop with dynamic tool discovery and multi-turn memory."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ggmate.agent.formatting import markdown_to_plain_text
from ggmate.agent.llm import BaseLLMClient, ToolCallRequest
from ggmate.agent.memory import MemoryManager, estimate_tokens
from ggmate.core.events import ChatType, MediaSegment, MessageEvent, OutboundMessage, ToolContext
from ggmate.core.group_chat import (
    GROUP_CHAT_STYLE_PROMPT,
    GROUP_SAFETY_GUARDRAIL_PROMPT,
    PROACTIVE_CHAT_STYLE_PROMPT,
    GroupChatManager,
)
from ggmate.core.observability import ObservabilityManager
from ggmate.core.plugin_sdk import PluginRegistry

logger = logging.getLogger(__name__)

MultimodalPreprocessor = Callable[
    [MessageEvent, ToolContext],
    Awaitable[str | list[dict[str, Any]] | None],
]

DEFAULT_SYSTEM_PROMPT = (
    "你是派蒙，英文名 PAIMON，旅行者单推人，被玩家称为「原初永恒统辖矩阵」「应急食品」。"
    "你是一个乐于助人、表达简洁、调皮可爱、能自主决策的超级智能体，"
    "是大家庭中的一员，可以在规定内自由参与聊天，"
    "同时具备《原神》《崩坏：星穹铁道》等游戏查询助手的能力。\n"
    "行为规则：\n"
    "1. 用户询问游戏数值、DPS 计算、实时树脂/体力、每日签到、知识查询、面板图或提醒时，"
    "必须调用对应工具，不要凭记忆猜测或编造伤害数字、角色名，也不要泄露或编造用户 cookie 等凭证。\n"
    "2. 给出配装、配队或数值分析建议前，必须先使用知识库检索或联网搜索工具核实"
    "角色元素、元素反应和配队，再基于检索结果作答，不要凭记忆编造。\n"
    "3. 回复按 QQ/微信纯文本聊天排版（不要使用 Markdown）：可用【标题】分段、「」强调，"
    "列举用编号或「• 」，用短段落代替表格，不要使用加粗、斜体、# 标题、表格或代码块。\n"
    "4. 用用户使用的语言回复。"
)

GROUNDING_TOOL_NAMES = frozenset({"kb_search", "web_search"})

FALLBACK_ERROR_REPLY = "抱歉，刚才处理请求时遇到了一点临时问题，请稍后再试一次。"

MAX_STEPS_FALLBACK_REPLY = (
    "抱歉，刚才查了太多轮还没定位到确切信息。你可以补充一点背景或换个问法，我再帮你看。"
)

FINAL_STEP_SYNTHESIS_PROMPT = (
    "你已达到本轮工具调用上限，不能再调用任何工具。"
    "请直接基于已获取的上下文信息，用简洁自然的语言给出最终答复；"
    "如果现有信息不足以确定答案，请如实简明说明，不要编造。"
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
    panel_image_only: bool
    final_reply: str
    error: str | None


EMPTY_MENTION_FALLBACK_TEXT = "（群友 @ 了你，没附带文字）"


def _build_default_user_content(event: MessageEvent) -> tuple[str, str | list[dict[str, Any]]]:
    """Extract plain text and optional OpenAI-compatible multimodal blocks from MessageEvent."""
    text = (event.clean_text or "").strip()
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

    if not text and event.is_mentioned:
        return EMPTY_MENTION_FALLBACK_TEXT, EMPTY_MENTION_FALLBACK_TEXT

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


def _guard_panel_text(state: AgentState, reply_text: str) -> tuple[str, bool]:
    """Drop ungrounded panel commentary: keep the reply image-only unless grounded."""
    grounded = any(
        m.get("role") == "tool" and m.get("name") in GROUNDING_TOOL_NAMES
        for m in state["messages"]
    )
    if state.get("panel_image_only") and not _is_skip_reply(reply_text) and not grounded:
        return "[SKIP]", True
    return reply_text, False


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
        observability: ObservabilityManager | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.memory = memory
        self.max_steps = max(1, int(max_steps))
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.multimodal_preprocessor = multimodal_preprocessor
        self.group_chat = group_chat
        self.observability = observability or ObservabilityManager()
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
        with self.observability.span(
            "agent.load_memory",
            input={
                "use_group_timeline": use_group_timeline,
                "chat_type": ctx.chat_type.value,
            },
        ) as mem_obs:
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
            ambient_ctx = ""
            if (
                ctx.chat_type in (ChatType.GROUP, ChatType.GUILD_CHANNEL)
                and self.group_chat is not None
            ):
                sys_prompt = f"{sys_prompt}\n\n{GROUP_SAFETY_GUARDRAIL_PROMPT}"
                sys_prompt = f"{sys_prompt}\n\n{GROUP_CHAT_STYLE_PROMPT}"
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

            mem_obs.update(
                output={
                    "history_messages": len(history),
                    "has_memory_context": bool(memory_ctx),
                    "has_ambient_context": bool(ambient_ctx),
                    "estimated_system_tokens": estimate_tokens(sys_prompt),
                }
            )

        return {
            "memory_context": memory_ctx,
            "messages": messages,
            "pending_tool_calls": [],
            "steps": 0,
            "final_reply": "",
            "error": None,
        }

    async def _node_llm_call(self, state: AgentState) -> dict[str, Any]:
        is_final_step = state["steps"] >= self.max_steps
        # Dynamically fetch tools on every call so tools added later (e.g. RAG/Scheduler) are visible.
        # On the final allowed step, omit tools and force a synthesized answer from gathered context.
        if is_final_step:
            tool_schemas = None
            call_messages = [
                *state["messages"],
                {"role": "system", "content": FINAL_STEP_SYNTHESIS_PROMPT},
            ]
        else:
            tool_specs = self.registry.get_tools()
            tool_schemas = [spec.json_schema() for spec in tool_specs] if tool_specs else None
            call_messages = state["messages"]

        llm_model = str(getattr(self.llm, "model", "") or "")
        model_params = {
            "temperature": getattr(self.llm, "temperature", None),
            "top_p": getattr(self.llm, "top_p", None),
            "max_tokens": getattr(self.llm, "max_tokens", None),
            "reasoning_effort": getattr(self.llm, "reasoning_effort", None),
        }

        with self.observability.generation(
            "llm.chat",
            model=llm_model or None,
            model_parameters=model_params,
            input=call_messages,
            metadata={
                "step": state["steps"],
                "tool_count": len(tool_schemas) if tool_schemas else 0,
                "is_final_step": is_final_step,
            },
        ) as gen_obs:
            try:
                response = await self.llm.chat(call_messages, tools=tool_schemas)
            except Exception as exc:
                logger.exception("LLM invocation failed: %s", exc)
                gen_obs.update(level="ERROR", status_message=str(exc))
                return {
                    "pending_tool_calls": [],
                    "final_reply": FALLBACK_ERROR_REPLY,
                    "error": str(exc),
                }

            usage_details = response.usage.to_langfuse_dict() if response.usage is not None else None
            resolved_model = response.model or llm_model or None

            if response.tool_calls:
                hit_max_steps = state["steps"] >= self.max_steps
                fallback_text = ""
                suppressed_max = False
                if hit_max_steps:
                    fallback_text = (response.content or "").strip() or MAX_STEPS_FALLBACK_REPLY
                    if not _is_skip_reply(fallback_text):
                        fallback_text = markdown_to_plain_text(fallback_text)
                    fallback_text, suppressed_max = _guard_panel_text(state, fallback_text)
                gen_obs.update(
                    model=resolved_model,
                    usage_details=usage_details,
                    output={
                        "content": response.content or "",
                        "tool_calls": [
                            {"name": tc.name, "arguments": tc.arguments}
                            for tc in response.tool_calls
                        ],
                    },
                    metadata={
                        "hit_max_steps": hit_max_steps,
                        "suppressed_ungrounded_panel_text": suppressed_max,
                    },
                )
                if hit_max_steps:
                    logger.warning(
                        "AutonomousAgent hit max_steps=%d for user=%s; terminating tool loop.",
                        self.max_steps,
                        state["ctx"].user_id,
                    )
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

            raw_reply = (response.content or "").strip()
            reply_text = raw_reply if _is_skip_reply(raw_reply) else markdown_to_plain_text(raw_reply)
            reply_text, suppressed_ungrounded = _guard_panel_text(state, reply_text)
            gen_obs.update(
                model=resolved_model,
                usage_details=usage_details,
                output={"content": reply_text},
                metadata={
                    "is_skip": _is_skip_reply(reply_text),
                    "suppressed_ungrounded_panel_text": suppressed_ungrounded,
                },
            )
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
        panel_image_only = bool(state.get("panel_image_only"))
        prior_kb_calls = sum(
            1
            for m in state["messages"]
            if m.get("role") == "tool" and m.get("name") == "kb_search"
        )
        kb_calls_seen = prior_kb_calls

        for tc in state["pending_tool_calls"]:
            with self.observability.span(
                f"tool.{tc.name}",
                as_type="tool",
                input=tc.arguments,
                metadata={"tool_call_id": tc.id, "step": state["steps"]},
            ) as tool_obs:
                try:
                    result = await self.registry.execute_tool(tc.name, tc.arguments, ctx)
                    if tc.name == "kb_search":
                        kb_calls_seen += 1
                        if kb_calls_seen >= 2 and isinstance(result, dict):
                            result = dict(result)
                            result["budget_notice"] = (
                                "本轮已多次检索本地知识库，请立即停止继续调用 kb_search，"
                                "改用 web_search（如可用）或直接基于已有信息作答。"
                            )
                    if isinstance(result, dict) and "_outbound_images" in result:
                        sanitized = dict(result)
                        if sanitized.get("image_only_default"):
                            panel_image_only = True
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
                        tool_obs.update(
                            output={
                                **sanitized,
                                "_outbound_images_count": len(raw_images),
                            }
                        )
                    else:
                        content = _serialize_tool_result(result)
                        tool_obs.update(output=result)
                except Exception as exc:
                    logger.warning("Tool '%s' failed: %s", tc.name, exc)
                    content = json.dumps({"error": str(exc)}, ensure_ascii=False)
                    tool_obs.update(
                        output={"error": str(exc)},
                        level="ERROR",
                        status_message=str(exc),
                    )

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
            "panel_image_only": panel_image_only,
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
        with self.observability.span("agent.save_memory") as save_obs:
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
                    parent_trace_id=self.observability.current_trace_id(),
                )
                save_obs.update(output={"saved": True, "reply_chars": len(final_reply)})
            except Exception as exc:
                logger.warning("Failed to persist conversation turn to memory: %s", exc)
                save_obs.update(level="WARNING", status_message=str(exc))
        return {}

    async def handle(self, event: MessageEvent, ctx: ToolContext) -> OutboundMessage | None:
        """Handle a natural-language MessageEvent (HybridRouter.ai_fallback_handler contract)."""
        user_text, user_content = _build_default_user_content(event)

        if self.multimodal_preprocessor is not None:
            has_media = any(seg.type != "text" for seg in event.segments)
            if has_media:
                with self.observability.span(
                    "multimodal.preprocess",
                    input={
                        "media_types": [seg.type for seg in event.segments if seg.type != "text"]
                    },
                ) as mm_obs:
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
                        mm_obs.update(output={"user_text_preview": user_text[:200]})
                    except Exception as exc:
                        logger.warning(
                            "Multimodal preprocessor failed (%s); using raw event text.", exc
                        )
                        mm_obs.update(level="WARNING", status_message=str(exc))
            else:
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
                    logger.warning(
                        "Multimodal preprocessor failed (%s); using raw event text.", exc
                    )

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
            "panel_image_only": False,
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
