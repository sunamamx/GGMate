"""Typed configuration loader combining YAML config and .env / environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    name: str = "GGMate"
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"


class StorageConfig(BaseModel):
    database_url: str = "sqlite+aiosqlite:///./data/ggmate.db"
    secret_key: str = "dev-insecure-change-me"


class RateLimitConfig(BaseModel):
    max_requests: int = 15
    window_seconds: int = 60


class GuardConfig(BaseModel):
    owner_ids: list[str] = Field(default_factory=list)
    ignored_groups: list[str] = Field(default_factory=list)
    ignored_users: list[str] = Field(default_factory=list)
    rate_limit: RateLimitConfig = Field(default_factory=RateLimitConfig)


class GroupAITriggerConfig(BaseModel):
    require_mention: bool = True
    wake_words: list[str] = Field(default_factory=lambda: ["ggmate", "小助手"])


class ProactiveChatConfig(BaseModel):
    enabled: bool = False
    platforms: list[str] = Field(default_factory=lambda: ["onebot_v11"])
    allowed_groups: list[str] = Field(default_factory=list)
    trigger_probability: float = Field(default=0.3, ge=0.0, le=1.0)
    active_duration_seconds: int = Field(default=300, ge=10)
    cooldown_min_seconds: int = Field(default=50, ge=0)
    cooldown_max_seconds: int = Field(default=70, ge=0)
    activate_on_mention: bool = True
    ambient_window_size: int = Field(default=20, ge=0)
    blocked_keywords: list[str] = Field(default_factory=list)
    enable_default_safety_filter: bool = True


class RouterConfig(BaseModel):
    command_prefixes: list[str] = Field(default_factory=lambda: ["#", "/", "!"])
    group_ai_trigger: GroupAITriggerConfig = Field(default_factory=GroupAITriggerConfig)
    proactive_chat: ProactiveChatConfig = Field(default_factory=ProactiveChatConfig)


class MockCLIAdapterConfig(BaseModel):
    enabled: bool = True


class OneBotAdapterConfig(BaseModel):
    enabled: bool = False
    ws_path: str = "/ws/onebot"
    webhook_path: str = "/webhook/onebot"
    api_base_url: str = "http://127.0.0.1:5700"
    access_token: str = ""
    forward_threshold_chars: int = Field(default=320, ge=0)
    forward_sender_name: str = "GGMate"
    forward_sender_uin: str = "10000"
    reply_quote_mode: Literal["never", "group_only", "always"] = "never"


class QQOfficialAdapterConfig(BaseModel):
    enabled: bool = False
    mode: str = "webhook"  # "webhook" or "ws"
    webhook_path: str = "/webhook/qq"
    sandbox: bool = False
    app_id: str = ""
    client_secret: str = ""


class WeChatAdapterConfig(BaseModel):
    enabled: bool = False
    webhook_path: str = "/webhook/wechat"
    api_base_url: str = "http://127.0.0.1:8090"
    api_token: str = ""


class WeChatPadProAdapterConfig(BaseModel):
    enabled: bool = False
    mode: Literal["ws", "webhook"] = "ws"
    api_base_url: str = "http://127.0.0.1:1239"
    ws_url: str = ""
    webhook_path: str = "/webhook/wechat-padpro"
    webhook_secret: str = ""
    auth_key: str = ""
    admin_key: str = ""
    self_wxid: str = ""
    self_nickname: str = ""
    max_message_age_seconds: int = Field(default=120, ge=0)
    min_send_interval_seconds: float = Field(default=1.5, ge=0.0)
    max_send_interval_seconds: float = Field(default=3.0, ge=0.0)
    max_text_chunk_chars: int = Field(default=1800, ge=200)
    reconnect_initial_seconds: float = Field(default=2.0, ge=0.5)
    reconnect_max_seconds: float = Field(default=60.0, ge=1.0)
    download_inbound_images: bool = True


class WeComAdapterConfig(BaseModel):
    enabled: bool = False
    webhook_path: str = "/webhook/wecom"
    corp_id: str = ""
    agent_id: int = 0
    secret: str = ""
    token: str = ""
    encoding_aes_key: str = ""
    api_base_url: str = "https://qyapi.weixin.qq.com"
    proxy_token: str = ""
    proxy_ca_cert: str = ""
    max_message_age_seconds: int = Field(default=120, ge=0)
    max_text_chunk_bytes: int = Field(default=1900, ge=256, le=2048)
    download_inbound_images: bool = True


class AdaptersConfig(BaseModel):
    mock_cli: MockCLIAdapterConfig = Field(default_factory=MockCLIAdapterConfig)
    onebot_v11: OneBotAdapterConfig = Field(default_factory=OneBotAdapterConfig)
    qq_official: QQOfficialAdapterConfig = Field(default_factory=QQOfficialAdapterConfig)
    wechat_keaimao: WeChatAdapterConfig = Field(default_factory=WeChatAdapterConfig)
    wechat_padpro: WeChatPadProAdapterConfig = Field(default_factory=WeChatPadProAdapterConfig)
    wecom: WeComAdapterConfig = Field(default_factory=WeComAdapterConfig)


class LLMConfig(BaseModel):
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    temperature: float = 0.3
    top_p: float | None = None
    max_tokens: int = 1024
    max_completion_tokens: int | None = None
    reasoning_effort: str = ""
    timeout_seconds: int = 30
    max_steps: int = 6


class MemoryConfig(BaseModel):
    short_term_window: int = 100
    redis_url: str = ""
    ttl_seconds: int = Field(default=43200, ge=60)
    compress_threshold_tokens: int = Field(default=150000, ge=1000)
    keep_recent_messages: int = Field(default=10, ge=2)
    assistant_summary_threshold_chars: int = Field(default=600, ge=0)


class RAGConfig(BaseModel):
    enabled: bool = True
    backend: str = "chroma"  # "chroma", "pgvector", or "milvus"
    persist_dir: str = "./data/chroma"
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_token: str = ""
    milvus_db_name: str = "default"
    milvus_collection: str = "ggmate_wiki"
    milvus_hybrid_bm25: bool = True
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 0
    chunk_size: int = 500
    chunk_overlap: int = 50
    parent_child_enabled: bool = True
    parent_chunk_size: int = 1000
    parent_chunk_overlap: int = 120
    child_chunk_size: int = 280
    child_chunk_overlap: int = 50
    top_k: int = 4
    image_dir: str = "./data/kb_images"
    rerank_enabled: bool = False
    rerank_base_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = "bge-reranker-v2-m3"
    rerank_min_score: float = Field(default=0.35, ge=0.0, le=1.0)
    rerank_top_n: int = Field(default=16, ge=1, le=50)
    rerank_timeout_seconds: float = Field(default=8.0, ge=1.0)
    rerank_score_mode: str = "auto"  # "auto", "sigmoid", or "raw"


class WebSearchConfig(BaseModel):
    enabled: bool = False
    provider: str = "minimax"  # "minimax", "bocha", or "tavily"
    api_key: str = ""
    base_url: str = ""
    timeout_seconds: float = Field(default=10.0, ge=1.0)
    max_results: int = Field(default=5, ge=1, le=10)


class MultimodalConfig(BaseModel):
    vision_enabled: bool = True
    asr_base_url: str = ""
    asr_model: str = "whisper-1"
    tts_base_url: str = ""
    tts_model: str = "tts-1"
    tts_voice: str = "alloy"


class NewsFeedConfig(BaseModel):
    name: str
    url: str
    interval_minutes: int = 60
    targets: list[dict[str, str]] = Field(default_factory=list)
    summarize: bool = False


class SchedulerConfig(BaseModel):
    enabled: bool = True
    timezone: str = "Asia/Shanghai"
    auto_checkin_cron: str = "0 8 * * *"
    notify_failure_only: bool = False
    news_feeds: list[NewsFeedConfig] = Field(default_factory=list)


class PushAPIConfig(BaseModel):
    enabled: bool = True
    token: str = ""


class RenderConfig(BaseModel):
    enabled: bool = True
    assets_dir: str = "./data/render_assets"
    meta_dir: str = "./data/meta"
    device_scale_factor: float = 2.5
    max_concurrency: int = 2
    idle_timeout_seconds: int = 300
    timeout_ms: int = 15000


class LangfuseConfig(BaseModel):
    enabled: bool = False
    host: str = "http://192.168.31.174:3000"
    public_key: str = ""
    secret_key: str = ""
    environment: str = "production"
    release: str = ""
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    trace_commands: bool = True
    trace_ignored_group_messages: bool = False
    max_field_chars: int = Field(default=16000, ge=256)
    flush_timeout_seconds: float = Field(default=3.0, ge=0.5)


class ObservabilityConfig(BaseModel):
    langfuse: LangfuseConfig = Field(default_factory=LangfuseConfig)


class PluginsConfig(BaseModel):
    enabled: list[str] = Field(
        default_factory=lambda: ["system", "hoyo_query", "dps_calc", "hoyo_checkin"]
    )
    hoyo_query: dict[str, Any] = Field(
        default_factory=lambda: {
            "enka_base_url": "https://enka.network",
            "enka_fallback_urls": ["https://profile.microgg.cn"],
            "cache_ttl_seconds": 180,
        }
    )


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    adapters: AdaptersConfig = Field(default_factory=AdaptersConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    multimodal: MultimodalConfig = Field(default_factory=MultimodalConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    push_api: PushAPIConfig = Field(default_factory=PushAPIConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    plugins: PluginsConfig = Field(default_factory=PluginsConfig)


def _load_dotenv_file(dotenv_path: Path) -> None:
    """Minimal .env parser that sets missing environment variables without overriding existing ones."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_settings(
    config_path: str | Path | None = None,
    dotenv_path: str | Path | None = ".env",
) -> Settings:
    """Load Settings from YAML file (optional) overlaid with environment variables."""
    if dotenv_path is not None:
        _load_dotenv_file(Path(dotenv_path))

    raw_data: dict[str, Any] = {}
    resolved_path = config_path or os.environ.get("GGMATE_CONFIG") or "config.yaml"
    cfg_file = Path(resolved_path)
    if cfg_file.is_file():
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded

    settings = Settings.model_validate(raw_data)

    # Apply standard environment variable overrides for secrets & deployment settings
    if db_url := os.environ.get("DATABASE_URL"):
        settings.storage.database_url = db_url
    if secret_key := os.environ.get("GGMATE_SECRET_KEY"):
        settings.storage.secret_key = secret_key
    if llm_key := os.environ.get("LLM_API_KEY"):
        settings.llm.api_key = llm_key
    if llm_base := os.environ.get("LLM_BASE_URL"):
        settings.llm.base_url = llm_base
    if llm_model := os.environ.get("LLM_MODEL"):
        settings.llm.model = llm_model
    if push_token := os.environ.get("PUSH_API_TOKEN"):
        settings.push_api.token = push_token
    if ob_token := os.environ.get("ONEBOT_ACCESS_TOKEN"):
        settings.adapters.onebot_v11.access_token = ob_token
    if qq_app_id := os.environ.get("QQ_APP_ID") or os.environ.get("QQ_OFFICIAL_APP_ID"):
        settings.adapters.qq_official.app_id = qq_app_id
    if qq_secret := os.environ.get("QQ_CLIENT_SECRET") or os.environ.get(
        "QQ_OFFICIAL_CLIENT_SECRET"
    ):
        settings.adapters.qq_official.client_secret = qq_secret
    if wc_token := os.environ.get("WECHAT_API_TOKEN"):
        settings.adapters.wechat_keaimao.api_token = wc_token
    if wpp_auth := os.environ.get("WECHAT_PADPRO_AUTH_KEY"):
        settings.adapters.wechat_padpro.auth_key = wpp_auth
    if wpp_admin := os.environ.get("WECHAT_PADPRO_ADMIN_KEY"):
        settings.adapters.wechat_padpro.admin_key = wpp_admin
    if wpp_secret := os.environ.get("WECHAT_PADPRO_WEBHOOK_SECRET"):
        settings.adapters.wechat_padpro.webhook_secret = wpp_secret
    if wpp_api := os.environ.get("WECHAT_PADPRO_API_BASE_URL"):
        settings.adapters.wechat_padpro.api_base_url = wpp_api
    if wpp_wxid := os.environ.get("WECHAT_PADPRO_SELF_WXID"):
        settings.adapters.wechat_padpro.self_wxid = wpp_wxid
    if wpp_nick := os.environ.get("WECHAT_PADPRO_SELF_NICKNAME"):
        settings.adapters.wechat_padpro.self_nickname = wpp_nick
    if wecom_corp := os.environ.get("WECOM_CORP_ID"):
        settings.adapters.wecom.corp_id = wecom_corp
    if wecom_agent := os.environ.get("WECOM_AGENT_ID"):
        settings.adapters.wecom.agent_id = int(wecom_agent)
    if wecom_secret := os.environ.get("WECOM_SECRET"):
        settings.adapters.wecom.secret = wecom_secret
    if wecom_token := os.environ.get("WECOM_TOKEN"):
        settings.adapters.wecom.token = wecom_token
    if wecom_aes := os.environ.get("WECOM_ENCODING_AES_KEY"):
        settings.adapters.wecom.encoding_aes_key = wecom_aes
    if wecom_api := os.environ.get("WECOM_API_BASE_URL"):
        settings.adapters.wecom.api_base_url = wecom_api
    if wecom_proxy_tok := os.environ.get("WECOM_PROXY_TOKEN"):
        settings.adapters.wecom.proxy_token = wecom_proxy_tok
    if wecom_proxy_ca := os.environ.get("WECOM_PROXY_CA_CERT"):
        settings.adapters.wecom.proxy_ca_cert = wecom_proxy_ca
    if milvus_uri := os.environ.get("MILVUS_URI"):
        settings.rag.milvus_uri = milvus_uri
    if milvus_token := os.environ.get("MILVUS_TOKEN"):
        settings.rag.milvus_token = milvus_token
    if milvus_db := os.environ.get("MILVUS_DB_NAME"):
        settings.rag.milvus_db_name = milvus_db
    if milvus_col := os.environ.get("MILVUS_COLLECTION"):
        settings.rag.milvus_collection = milvus_col
    if emb_base := os.environ.get("RAG_EMBEDDING_BASE_URL"):
        settings.rag.embedding_base_url = emb_base
    if emb_key := os.environ.get("RAG_EMBEDDING_API_KEY"):
        settings.rag.embedding_api_key = emb_key
    if emb_model := os.environ.get("RAG_EMBEDDING_MODEL"):
        settings.rag.embedding_model = emb_model
    if emb_dim := os.environ.get("RAG_EMBEDDING_DIMENSION"):
        settings.rag.embedding_dimension = int(emb_dim)
    if rerank_enabled := os.environ.get("RAG_RERANK_ENABLED"):
        settings.rag.rerank_enabled = rerank_enabled.strip().lower() in ("1", "true", "yes", "on")
    if rerank_base := os.environ.get("RAG_RERANK_BASE_URL"):
        settings.rag.rerank_base_url = rerank_base
    if rerank_key := os.environ.get("RAG_RERANK_API_KEY"):
        settings.rag.rerank_api_key = rerank_key
    if rerank_model := os.environ.get("RAG_RERANK_MODEL"):
        settings.rag.rerank_model = rerank_model
    if rerank_min := os.environ.get("RAG_RERANK_MIN_SCORE"):
        settings.rag.rerank_min_score = float(rerank_min)
    if ws_enabled := os.environ.get("WEB_SEARCH_ENABLED"):
        settings.web_search.enabled = ws_enabled.strip().lower() in ("1", "true", "yes", "on")
    if ws_provider := os.environ.get("WEB_SEARCH_PROVIDER"):
        settings.web_search.provider = ws_provider.strip().lower()
    if ws_key := os.environ.get("WEB_SEARCH_API_KEY"):
        settings.web_search.api_key = ws_key
    if ws_base := os.environ.get("WEB_SEARCH_BASE_URL"):
        settings.web_search.base_url = ws_base

    return settings
