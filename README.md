# GGMate

[![CI](https://github.com/sunamamx/GGMate/actions/workflows/ci.yml/badge.svg)](https://github.com/sunamamx/GGMate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

> Lightweight, fully autonomous Python 3.12+ AI Agent Bot with a built-in Genshin Impact & Honkai: Star Rail plugin pack.

[English](README.md) | [简体中文](README.zh-CN.md)

---

## Features

- **Hybrid Command + AI Agent Architecture**: Fast-path prefix commands (`/help`, `/uid`, `/dps`, `/checkin`, `/remind`) execute with zero LLM latency or token cost, while natural-language requests automatically invoke a LangGraph autonomous agent with tool calling.
- **Multi-Platform Adapters**:
  - **Mock CLI** (`ggmate-mock`) for zero-setup local testing
  - **OneBot v11** (Reverse WebSocket & HTTP Webhook for NapCat / LLOneBot / Lagrange)
  - **Official QQ Bot API** (Ed25519 Webhook & WebSocket Gateway)
  - **WeChat KeAiMao** (HTTP Webhook & Active Push)
  - **Active Push REST API** (`POST /api/v1/send` with Bearer token auth)
- **Built-in HoYoverse Plugin Pack**:
  - `hoyo_query`: Genshin Impact (Enka.Network) & Honkai: Star Rail (Mihomo) UID & character build queries
  - `dps_calc`: Pure-Python deterministic Genshin & HSR damage calculator (crit expectation, reactions, DEF/RES multipliers)
  - `hoyo_checkin`: Private-chat `/bind` with Fernet-encrypted cookies at rest + manual & daily auto check-in
- **Memory, RAG & Multimodal**:
  - Short-term sliding-window memory (in-memory or Redis) + SQLAlchemy long-term user profiles
  - Local ChromaDB or PostgreSQL `pgvector` knowledge-base RAG (`kb_search` tool + `/kb` commands)
  - OpenAI-compatible Vision, Whisper ASR, and TTS pipelines
- **Unattended Scheduler**:
  - Daily HoYoverse auto check-in cron job with optional `notify_failure_only` mode
  - Persistent timed reminders via `/remind 30m ...` or the autonomous `set_reminder` tool
  - RSS / Atom / JSON news feed polling with deduplication and optional LLM summarization
- **Zero-Ops Default Storage**: Ships with SQLite WAL (`aiosqlite`) out of the box and scales seamlessly to PostgreSQL (`asyncpg` + `pgvector`) and Redis.

---

## Architecture

```
  OneBot v11 / QQ Official / WeChat / Mock CLI / Push API
                          │
                          ▼
               ┌─────────────────────┐
               │      EventBus       │
               │   (Guard / Rate)    │
               └──────────┬──────────┘
                          ▼
               ┌─────────────────────┐
               │    HybridRouter     │
               ├──────────┬──────────┤
               │ Fast-Path│ Natural  │
               │ @command │ Language │
               └────┬─────┴────┬─────┘
                    │          ▼
                    │   ┌─────────────┐
                    │   │  LangGraph  │◄── Memory / RAG / Multimodal
                    │   │  AI Agent   │
                    │   └──────┬──────┘
                    ▼          ▼
               ┌─────────────────────┐
               │   PluginRegistry    │◄── ToolContext (caller identity)
               │ (@command & @tool)  │
               └──────────┬──────────┘
                          ▼
               ┌─────────────────────┐
               │  Storage & Scheduler│
               │ SQLite/PG + APSched │
               └─────────────────────┘
```

---

## Quickstart

### 1. Local Installation (Python 3.12+)

```bash
git clone https://github.com/sunamamx/GGMate.git
cd GGMate

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
# Optional extras: hoyo (genshin/mihomo), rag (chromadb/pypdf), pg (asyncpg/pgvector), all
# pip install -e ".[all]"
```

### 2. Configure Environment & YAML

```bash
cp config.example.yaml config.yaml
cp .env.example .env
```

Edit `.env` to set `GGMATE_SECRET_KEY`, `LLM_API_KEY`, `PUSH_API_TOKEN`, and any platform credentials you enable.

### 3. Run the Server or Local Mock CLI

```bash
# Start FastAPI server + enabled adapters + scheduler (default: http://0.0.0.0:8000)
ggmate

# Or test interactively in your terminal with zero external services:
ggmate-mock
```

---

## Docker Deployment

### Default (SQLite WAL)

```bash
cp config.example.yaml config.yaml
cp .env.example .env
docker compose up -d --build
```

### With PostgreSQL (`pgvector`) and/or Redis

```bash
# Enable PostgreSQL with pgvector
docker compose --profile postgres up -d

# Enable both PostgreSQL and Redis
docker compose --profile postgres --profile redis up -d
```

Update `DATABASE_URL` in `.env` when using PostgreSQL:

```env
DATABASE_URL=postgresql+asyncpg://ggmate:ggmate@postgres:5432/ggmate
```

---

## Configuration Overview

Configuration is loaded from `config.yaml` (override path with `GGMATE_CONFIG`) and overlaid with `.env` / environment variables:

| Section | Key Options |
| --- | --- |
| `app` | `name`, `host`, `port`, `log_level` |
| `storage` | `database_url` (SQLite WAL or PostgreSQL asyncpg), `GGMATE_SECRET_KEY` |
| `guard` | `owner_ids`, `ignored_groups`, `ignored_users`, `rate_limit` |
| `router` | `command_prefixes` (`/`, `#`, `!`), `group_ai_trigger` (`require_mention`, `wake_words`) |
| `adapters` | `mock_cli`, `onebot_v11`, `qq_official`, `wechat_keaimao` |
| `llm` | `api_key`, `base_url`, `model`, `temperature`, `max_tokens`, `max_steps` |
| `memory` | `short_term_window`, `redis_url` |
| `rag` | `enabled`, `backend` (`chroma` / `pgvector`), `persist_dir`, `top_k` |
| `scheduler` | `enabled`, `timezone`, `auto_checkin_cron`, `notify_failure_only`, `news_feeds` |
| `push_api` | `enabled`, `PUSH_API_TOKEN` |
| `plugins` | `enabled` list + per-plugin settings |

---

## Built-in Commands & Plugins

| Plugin | Commands | Autonomous Tools |
| --- | --- | --- |
| `system` | `/help`, `/ping`, `/status`, `/plugins` | — |
| `session_reset` | `/new` (alias: `/reset`, clears current chat context) | — |
| `hoyo_query` | `/uid <uid>`, `/hsr <uid>` | `query_genshin_uid`, `query_hsr_uid` |
| `dps_calc` | `/dps ...` | `calculate_genshin_dps`, `calculate_hsr_dps` |
| `hoyo_checkin` | `/bind` (private only), `/unbind` (private only), `/checkin` | `run_checkin` |
| `scheduler` | `/remind <30m\|2h\|1d> <msg>` (alias: `/timer`) | `set_reminder` |

See the detailed guides:

- [Plugin Development Guide](docs/PLUGIN_GUIDE.md)
- [Platform Adapters & Push API Guide](docs/ADAPTERS.md)
- [Contributing Guide](CONTRIBUTING.md)

---

## License

Licensed under the [Apache License 2.0](LICENSE).
