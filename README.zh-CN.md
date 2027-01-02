# GGMate

[![CI](https://github.com/sunamamx/GGMate/actions/workflows/ci.yml/badge.svg)](https://github.com/sunamamx/GGMate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

> 轻量级、全自主运行的 Python 3.12+ AI Agent 机器人，内置《原神》与《崩坏：星穹铁道》插件包。

[English](README.md) | [简体中文](README.zh-CN.md)

---

## 核心特性

- **命令快路径 + 自主 AI Agent 混合路由**：前缀指令（`/help`、`/uid`、`/dps`、`/checkin`、`/remind`）零 LLM 延迟与零 Token 消耗直接执行；自然语言消息则自动进入 LangGraph 自主 Agent，按需调用插件工具。
- **多平台适配器**：
  - **Mock CLI**（`ggmate-mock`）：零外部依赖的本地交互调试终端
  - **OneBot v11**：支持反向 WebSocket 与 HTTP Webhook（适配 NapCat / LLOneBot / Lagrange）
  - **QQ 官方机器人 API**：支持 Ed25519 Webhook 验签与 WebSocket Gateway
  - **微信可爱猫（KeAiMao）**：支持 HTTP Webhook 回调与主动推送
  - **主动推送 REST API**：`POST /api/v1/send`（Bearer Token 鉴权）
- **内置米哈游游戏插件包**：
  - `hoyo_query`：原神（Enka.Network）与星穹铁道（Mihomo）UID 及角色面板查询
  - `dps_calc`：纯 Python 确定性原神 / 星铁伤害期望计算器（暴击期望、元素反应、防御/抗性乘区）
  - `hoyo_checkin`：仅限私聊的 `/bind`（Cookie 使用 Fernet 静态加密存储），支持手动签到与每日自动签到
- **记忆、RAG 与多模态**：
  - 短期滑动窗口记忆（内存或 Redis）+ SQLAlchemy 长期用户画像
  - 本地 ChromaDB 或 PostgreSQL `pgvector` 知识库检索（`kb_search` 工具 + `/kb` 指令）
  - OpenAI 兼容的视觉理解（Vision）、Whisper 语音识别（ASR）与语音合成（TTS）
- **无人值守定时调度器**：
  - 每日米哈游自动签到 Cron 任务，支持 `notify_failure_only` 仅失败通知模式
  - 持久化定时提醒，支持 `/remind 30m ...` 指令与 AI 自主调用 `set_reminder` 工具
  - RSS / Atom / JSON 资讯源定时轮询，内置去重与可选 LLM 摘要推送
- **开箱即用的存储方案**：默认使用 SQLite WAL（`aiosqlite`），可无缝切换至 PostgreSQL（`asyncpg` + `pgvector`）与 Redis。

---

## 系统架构

```
  OneBot v11 / QQ 官方 / 微信可爱猫 / Mock CLI / Push API
                          │
                          ▼
               ┌─────────────────────┐
               │      EventBus       │
               │   (黑白名单 / 限流)  │
               └──────────┬──────────┘
                          ▼
               ┌─────────────────────┐
               │    HybridRouter     │
               ├──────────┬──────────┤
               │  指令快路径│  自然语言  │
               │ @command │  AI 路由  │
               └────┬─────┴────┬─────┘
                    │          ▼
                    │   ┌─────────────┐
                    │   │  LangGraph  │◄── 记忆 / RAG / 多模态
                    │   │  AI Agent   │
                    │   └──────┬──────┘
                    ▼          ▼
               ┌─────────────────────┐
               │   PluginRegistry    │◄── ToolContext（调用者身份隔离）
               │ (@command & @tool)  │
               └──────────┬──────────┘
                          ▼
               ┌─────────────────────┐
               │   存储层与定时调度   │
               │ SQLite/PG + APSched │
               └─────────────────────┘
```

---

## 快速开始

### 1. 本地安装（Python 3.12+）

```bash
git clone https://github.com/sunamamx/GGMate.git
cd GGMate

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
# 可选扩展：hoyo（原神/星铁）、rag（chromadb/pypdf）、pg（asyncpg/pgvector）、all（全部）
# pip install -e ".[all]"
```

### 2. 配置 YAML 与环境变量

```bash
cp config.example.yaml config.yaml
cp .env.example .env
```

编辑 `.env`，填入 `GGMATE_SECRET_KEY`、`LLM_API_KEY`、`PUSH_API_TOKEN` 以及所需平台的凭证。

### 3. 启动服务或本地终端调试

```bash
# 启动 FastAPI 服务、已启用的适配器与定时调度器（默认监听 http://0.0.0.0:8000）
ggmate

# 或直接启动本地交互终端，无需外部服务即可体验：
ggmate-mock
```

---

## Docker 部署

### 默认模式（SQLite WAL）

```bash
cp config.example.yaml config.yaml
cp .env.example .env
docker compose up -d --build
```

### 启用 PostgreSQL（`pgvector`）与 Redis

```bash
# 仅启用 PostgreSQL + pgvector
docker compose --profile postgres up -d

# 同时启用 PostgreSQL 与 Redis
docker compose --profile postgres --profile redis up -d
```

使用 PostgreSQL 时，请在 `.env` 中配置 `DATABASE_URL`：

```env
DATABASE_URL=postgresql+asyncpg://ggmate:ggmate@postgres:5432/ggmate
```

---

## 配置项总览

程序默认读取 `config.yaml`（可通过环境变量 `GGMATE_CONFIG` 指定路径），并使用 `.env` / 系统环境变量覆盖敏感配置：

| 配置段 | 主要配置项 |
| --- | --- |
| `app` | `name`、`host`、`port`、`log_level` |
| `storage` | `database_url`（SQLite WAL 或 PostgreSQL asyncpg）、`GGMATE_SECRET_KEY` |
| `guard` | `owner_ids`、`ignored_groups`、`ignored_users`、`rate_limit` |
| `router` | `command_prefixes`（`/`、`#`、`!`）、`group_ai_trigger`（`require_mention`、`wake_words`） |
| `adapters` | `mock_cli`、`onebot_v11`、`qq_official`、`wechat_keaimao` |
| `llm` | `api_key`、`base_url`、`model`、`temperature`、`max_tokens`、`max_steps` |
| `memory` | `short_term_window`、`redis_url` |
| `rag` | `enabled`、`backend`（`chroma` / `pgvector`）、`persist_dir`、`top_k` |
| `scheduler` | `enabled`、`timezone`、`auto_checkin_cron`、`notify_failure_only`、`news_feeds` |
| `push_api` | `enabled`、`PUSH_API_TOKEN` |
| `plugins` | `enabled` 列表及各插件专属参数 |

---

## 内置插件与指令

| 插件名 | 快路径指令 | 自主 AI 工具 |
| --- | --- | --- |
| `system` | `/help`、`/ping`、`/status`、`/plugins` | — |
| `session_reset` | `/new`（别名：`/reset`，清空当前对话上下文） | — |
| `hoyo_query` | `/uid <uid>`、`/hsr <uid>` | `query_genshin_uid`、`query_hsr_uid` |
| `dps_calc` | `/dps ...` | `calculate_genshin_dps`、`calculate_hsr_dps` |
| `hoyo_checkin` | `/bind`（仅私聊）、`/unbind`（仅私聊）、`/checkin` | `run_checkin` |
| `scheduler` | `/remind <30m\|2h\|1d> <内容>`（别名：`/timer`） | `set_reminder` |

更多文档：

- [插件开发指南](docs/PLUGIN_GUIDE.md)
- [平台适配器与主动推送接入指南](docs/ADAPTERS.md)
- [贡献指南](CONTRIBUTING.md)

---

## 开源协议

本项目采用 [Apache License 2.0](LICENSE) 协议开源。
