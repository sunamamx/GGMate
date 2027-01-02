"""FastAPI application factory and CLI entrypoint for GGMate."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI

from ggmate import __version__
from ggmate.adapters.mock_cli import MockCLIAdapter, build_mock_router
from ggmate.adapters.onebot_v11 import OneBotV11Adapter
from ggmate.adapters.qq_official import QQOfficialAdapter
from ggmate.adapters.wechat_keaimao import WeChatKeAiMaoAdapter
from ggmate.adapters.wechat_padpro import WeChatPadProAdapter
from ggmate.adapters.wecom import WeComAdapter
from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import OpenAICompatibleLLMClient
from ggmate.agent.memory import LongTermMemory, MemoryManager, ShortTermMemory, UserProfile  # noqa: F401
from ggmate.agent.multimodal import MultimodalPipeline
from ggmate.agent.rag import KnowledgeBase, WikiRAGPlugin
from ggmate.agent.web_search import WebSearchClient, WebSearchPlugin
from ggmate.api.push import build_push_router
from ggmate.config import Settings, load_settings
from ggmate.core.bus import EventBus
from ggmate.core.group_chat import GroupChatManager, GroupChatPlugin
from ggmate.core.guard import Guard
from ggmate.core.observability import ObservabilityManager
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter
from ggmate.core.storage import (
    AccountStore,
    Database,
    GroupChatSettingStore,
    KBDocumentStore,
    KBImageStore,
    PanelCacheStore,
)
from ggmate.plugins.hoyo_checkin.plugin import HoyoCheckinPlugin
from ggmate.plugins.system.plugin import SessionResetPlugin
from ggmate.render.engine import CardRenderer
from ggmate.scheduler.engine import ReminderRecord, SchedulerEngine, SchedulerPlugin  # noqa: F401

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and wire the full GGMate FastAPI application (Parts 1-6)."""
    cfg = settings or load_settings()

    # Core storage & guard
    db = Database(cfg.storage.database_url)
    account_store = AccountStore(db, cfg.storage.secret_key)
    panel_cache = PanelCacheStore(db)
    card_renderer = CardRenderer(
        enabled=cfg.render.enabled,
        assets_dir=cfg.render.assets_dir,
        device_scale_factor=cfg.render.device_scale_factor,
        max_concurrency=cfg.render.max_concurrency,
        idle_timeout_seconds=cfg.render.idle_timeout_seconds,
        timeout_ms=cfg.render.timeout_ms,
    )
    guard = Guard(cfg.guard)
    observability = ObservabilityManager.from_config(cfg.observability, release=__version__)

    # Plugin registry & built-in Genshin/HSR plugins
    registry = PluginRegistry(
        services={
            "settings": cfg,
            "db": db,
            "account_store": account_store,
            "panel_cache": panel_cache,
            "card_renderer": card_renderer,
            "observability": observability,
        }
    )
    registry.load_builtin_plugins(cfg.plugins.enabled)

    # Optional RAG knowledge base plugin
    knowledge_base: KnowledgeBase | None = None
    if cfg.rag.enabled:
        kb_doc_store = KBDocumentStore(db)
        kb_image_store = KBImageStore(db)
        knowledge_base = KnowledgeBase.from_config(
            cfg.rag,
            api_key=cfg.llm.api_key,
            base_url=cfg.llm.base_url,
            database_url=cfg.storage.database_url,
            doc_store=kb_doc_store,
            observability=observability,
        )
        registry.services["kb_doc_store"] = kb_doc_store
        registry.services["kb_image_store"] = kb_image_store
        registry.services["knowledge_base"] = knowledge_base
        registry.register(
            WikiRAGPlugin(
                registry=registry,
                kb=knowledge_base,
                image_store=kb_image_store,
                image_dir=cfg.rag.image_dir,
            )
        )

    # Optional web search tool plugin
    if cfg.web_search.enabled:
        web_search_client = WebSearchClient(
            cfg.web_search,
            fallback_api_key=cfg.llm.api_key,
            llm_base_url=cfg.llm.base_url,
            observability=observability,
        )
        registry.services["web_search_client"] = web_search_client
        registry.register(WebSearchPlugin(registry=registry, client=web_search_client))

    # Autonomous LLM client (initialized early so memory summarizer and scheduler can share it)
    llm_client: OpenAICompatibleLLMClient | None = None
    has_custom_base_url = bool(
        cfg.llm.base_url and cfg.llm.base_url.rstrip("/") != "https://api.openai.com/v1"
    )
    if cfg.llm.api_key or has_custom_base_url:
        llm_client = OpenAICompatibleLLMClient(cfg.llm)

    async def _summarize_memory(prompt: str) -> str:
        assert llm_client is not None
        messages = [
            {
                "role": "system",
                "content": "你是一个精炼的上下文压缩助手，只输出简洁准确的中文摘要，不要额外寒暄。",
            },
            {"role": "user", "content": prompt},
        ]
        with observability.generation(
            "llm.summarize",
            model=llm_client.model,
            input=messages,
        ) as gen_obs:
            resp = await llm_client.chat(messages)
            summary_text = (resp.content or "").strip()
            gen_obs.update(
                model=resp.model or llm_client.model,
                output={"content": summary_text},
                usage_details=resp.usage.to_langfuse_dict() if resp.usage is not None else None,
            )
            return summary_text

    # Multi-turn memory & multimodal pipeline
    memory = MemoryManager.from_config(
        cfg.memory,
        db=db,
        account_store=account_store,
        summarizer=_summarize_memory if llm_client is not None else None,
        observability=observability,
    )
    multimodal = MultimodalPipeline(config=cfg.multimodal, api_key=cfg.llm.api_key)

    # Group ambient memory & proactive chat controller
    group_chat_store = GroupChatSettingStore(db)
    group_chat = GroupChatManager(
        cfg.router.proactive_chat,
        redis_url=cfg.memory.redis_url,
        ttl_seconds=cfg.memory.ttl_seconds,
        setting_store=group_chat_store,
        summarizer=_summarize_memory if llm_client is not None else None,
        assistant_summary_threshold_chars=cfg.memory.assistant_summary_threshold_chars,
        observability=observability,
    )
    registry.register(GroupChatPlugin(manager=group_chat))
    registry.register(SessionResetPlugin(memory=memory, group_chat=group_chat))

    agent: AutonomousAgent | None = None
    if llm_client is not None:
        agent = AutonomousAgent(
            llm=llm_client,
            registry=registry,
            memory=memory,
            max_steps=cfg.llm.max_steps,
            multimodal_preprocessor=multimodal.preprocess_event,
            group_chat=group_chat,
            observability=observability,
        )

    # Hybrid router & EventBus
    router = HybridRouter(
        config=cfg.router,
        registry=registry,
        guard=guard,
        ai_fallback_handler=agent.handle if agent is not None else None,
        group_chat=group_chat,
        observability=observability,
    )
    bus = EventBus(guard=guard, handler=router.route)

    # Platform adapters
    mock_adapter = MockCLIAdapter()
    if cfg.adapters.mock_cli.enabled:
        bus.register_adapter(mock_adapter)

    onebot_adapter: OneBotV11Adapter | None = None
    if cfg.adapters.onebot_v11.enabled:
        onebot_adapter = OneBotV11Adapter(cfg.adapters.onebot_v11)
        bus.register_adapter(onebot_adapter)

    qq_adapter: QQOfficialAdapter | None = None
    if cfg.adapters.qq_official.enabled:
        qq_adapter = QQOfficialAdapter(cfg.adapters.qq_official)
        bus.register_adapter(qq_adapter)

    wechat_adapter: WeChatKeAiMaoAdapter | None = None
    if cfg.adapters.wechat_keaimao.enabled:
        wechat_adapter = WeChatKeAiMaoAdapter(cfg.adapters.wechat_keaimao)
        bus.register_adapter(wechat_adapter)

    wechat_padpro_adapter: WeChatPadProAdapter | None = None
    if cfg.adapters.wechat_padpro.enabled:
        wechat_padpro_adapter = WeChatPadProAdapter(cfg.adapters.wechat_padpro)
        bus.register_adapter(wechat_padpro_adapter)

    wecom_adapter: WeComAdapter | None = None
    if cfg.adapters.wecom.enabled:
        wecom_adapter = WeComAdapter(cfg.adapters.wecom)
        bus.register_adapter(wecom_adapter)

    # Unattended scheduler & /remind / set_reminder plugin
    async def _summarize_news(title: str, body: str) -> str:
        assert llm_client is not None
        messages = [
            {
                "role": "system",
                "content": "Summarize this game news item concisely in 1-2 sentences in the same language.",
            },
            {"role": "user", "content": f"Title: {title}\n\n{body}"},
        ]
        with observability.trace(
            "ggmate.scheduler.summarize_news",
            tags=["scheduler", "news"],
            input={"title": title, "body_chars": len(body)},
            detached=True,
        ) as trace_obs:
            with observability.generation(
                "llm.summarize_news",
                model=llm_client.model,
                input=messages,
            ) as gen_obs:
                resp = await llm_client.chat(messages)
                summary = resp.content.strip() or body
                gen_obs.update(
                    model=resp.model or llm_client.model,
                    output={"content": summary},
                    usage_details=resp.usage.to_langfuse_dict() if resp.usage is not None else None,
                )
            trace_obs.update(output={"summary_chars": len(summary)})
            return summary

    checkin_plugin = registry.plugins.get("hoyo_checkin")
    scheduler_engine = SchedulerEngine(
        config=cfg.scheduler,
        db=db,
        bus=bus,
        checkin_plugin=checkin_plugin if isinstance(checkin_plugin, HoyoCheckinPlugin) else None,
        summarizer=_summarize_news if llm_client is not None else None,
    )
    if cfg.scheduler.enabled:
        registry.services["scheduler"] = scheduler_engine
        registry.register(SchedulerPlugin(registry=registry, engine=scheduler_engine))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await db.init_db()
        await group_chat.load_persisted_settings()
        await bus.start_adapters()
        if qq_adapter is not None and cfg.adapters.qq_official.mode == "ws":
            qq_adapter.start_ws_gateway(bus)
        if wechat_padpro_adapter is not None and cfg.adapters.wechat_padpro.mode == "ws":
            wechat_padpro_adapter.start_ws_listener(bus)
        if cfg.scheduler.enabled:
            await scheduler_engine.start()
        logger.info("%s v%s started", cfg.app.name, __version__)
        try:
            yield
        finally:
            if cfg.scheduler.enabled:
                await scheduler_engine.stop()
            await bus.stop_adapters()
            await card_renderer.aclose()
            await multimodal.aclose()
            await memory.short_term.aclose()
            await group_chat.aclose()
            if llm_client is not None:
                await llm_client.aclose()
            await observability.aclose()
            await db.close()
            logger.info("%s stopped", cfg.app.name)

    app = FastAPI(title=cfg.app.name, version=__version__, lifespan=lifespan)

    # Expose shared runtime components on app.state
    app.state.settings = cfg
    app.state.db = db
    app.state.account_store = account_store
    app.state.panel_cache = panel_cache
    app.state.card_renderer = card_renderer
    app.state.guard = guard
    app.state.observability = observability
    app.state.registry = registry
    app.state.router = router
    app.state.group_chat = group_chat
    app.state.bus = bus
    app.state.memory = memory
    app.state.multimodal = multimodal
    app.state.knowledge_base = knowledge_base
    app.state.agent = agent
    app.state.scheduler = scheduler_engine
    app.state.mock_adapter = mock_adapter
    app.state.onebot_adapter = onebot_adapter
    app.state.qq_adapter = qq_adapter
    app.state.wechat_adapter = wechat_adapter
    app.state.wechat_padpro_adapter = wechat_padpro_adapter
    app.state.wecom_adapter = wecom_adapter

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": cfg.app.name,
            "version": __version__,
            "adapters": [p.value for p in bus.adapters],
            "plugins": list(registry.plugins.keys()),
            "tools": [t.name for t in registry.get_tools()],
        }

    # Mount enabled routers
    if cfg.adapters.mock_cli.enabled:
        app.include_router(build_mock_router(bus))
    if onebot_adapter is not None:
        app.include_router(onebot_adapter.build_router(bus))
    if qq_adapter is not None:
        app.include_router(qq_adapter.build_router(bus))
    if wechat_adapter is not None:
        app.include_router(wechat_adapter.build_router(bus))
    if wechat_padpro_adapter is not None:
        app.include_router(wechat_padpro_adapter.build_router(bus))
    if wecom_adapter is not None:
        app.include_router(wecom_adapter.build_router(bus))
    if cfg.push_api.enabled:
        app.include_router(build_push_router(bus, cfg.push_api.token))

    return app


def cli() -> None:
    cfg = load_settings()
    logging.basicConfig(level=getattr(logging, cfg.app.log_level.upper(), logging.INFO))
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.app.host, port=cfg.app.port)
