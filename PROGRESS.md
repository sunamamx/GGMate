# GGMate 项目进度记录

> **最后更新**：2027-01-01
> **工作区**：`e:\AI\project-g`
> **代码仓库**：https://github.com/sunamamx/GGMate.git
> **开源协议**：Apache-2.0
> **Python 运行时**：3.12.10（`.venv`）

---

## 1. 总体进度

主计划中的全部 6 个模块（**Part 1–6**）均已完成开发、接入 `src/ggmate/main.py`、通过客观质量审查并完成离线自动化验证。

| 模块 | 范围 | 状态 | 核心文件 | 对应测试 |
| :--- | :--- | :--- | :--- | :--- |
| **Part 1** | 项目脚手架、核心契约、安全防护、异步存储与本地 Mock 模拟器 | 已完成 | `pyproject.toml`、`src/ggmate/config.py`、`src/ggmate/core/{events,guard,storage,bus}.py`、`src/ggmate/adapters/{base,mock_cli}.py` | `tests/test_core_part1.py`（6 通过） |
| **Part 2** | 混合路由、插件 SDK 与内置原神 / 星铁插件包 | 已完成 | `src/ggmate/core/{plugin_sdk,router}.py`、`src/ggmate/plugins/{system,hoyo_query,dps_calc,hoyo_checkin}/plugin.py` | `tests/test_plugins_part2.py`（5 通过） |
| **Part 3** | LangGraph 自主 Agent 与多轮记忆 | 已完成 | `src/ggmate/agent/{llm,memory,graph}.py` | `tests/test_agent_part3.py`（6 通过） |
| **Part 4** | 三大平台适配器（OneBot v11 / QQ 官方 / 微信可爱猫）与主动推送 API | 已完成 | `src/ggmate/adapters/{onebot_v11,qq_official,wechat_keaimao}.py`、`src/ggmate/api/push.py`、`tests/fixtures/*` | `tests/test_adapters_part4.py`（10 通过） |
| **Part 5** | 游戏百科 RAG 与多模态（视觉 / 语音识别 / 语音合成） | 已完成 | `src/ggmate/agent/{rag,multimodal}.py` | `tests/test_rag_multimodal_part5.py`（6 通过） |
| **Part 6** | 无人值守定时调度器、Docker 容器化、CI 与开源文档 | 已完成 | `src/ggmate/scheduler/engine.py`、`Dockerfile`、`docker-compose.yml`、`.github/workflows/ci.yml`、`README*.md`、`docs/*` | `tests/test_scheduler_part6.py`（5 通过） |
| **整体集成** | `create_app()` 全量装配、`lifespan` 生命周期与跨模块联调 | 已完成 | `src/ggmate/main.py` | `tests/test_app_integration.py`（2 通过） |

---

## 2. 验收结果快照

- **本地单元测试与集成测试**：`.venv\Scripts\pytest.exe -q` → **43 passed, 0 failed**（含独立 Embedding 端点与 Milvus BM25 混合检索用例）。
- **代码检查**：`.venv\Scripts\ruff.exe check src tests` → **All checks passed**。
- **Docker Compose 校验**：`docker compose config -q` → **退出码 0**。
- **生产机实测验收（`zzh` / `192.168.31.174:8020`）**：
  - `ggmate.service` 已通过 systemd 常驻运行，接入 **MiniMax-M3.1-Flash**（官方推荐参数，128K 上下文）、**PostgreSQL**（`ggmate` 业务库）与 **Milvus v2.6.7**。
  - 通过局域网 `POST /api/v1/mock/message` 实测通过：`/ping`、`/status`、`/help`、多轮对话与记忆、`calculate_dps`、`set_reminder`（APScheduler）、`query_player_panel`（Enka.Network 实测 200 OK）。
  - RAG 升级并实测通过：支持独立 Embedding 端点（commit `18cb8a7`）对接本机 `llama-emb-igpu`（`bge-m3-Q8_0.gguf`，1024 维，免费用）；新增 Milvus 原生 BM25 中文分词 + 稠密向量 RRF 混合检索与 `Strong` 一致性（commit `08df414`），`/kb add`、`/kb list`、`/kb search`（游戏黑话/数值词 Top-1 命中）、Agent `kb_search` 与 `/kb delete` 全部实测通过。

---

## 3. 质量审查与近期迭代

### 3.1 收尾质量审查修复

在收尾客观审查中，共发现并修复了 4 处真实集成问题与 1 处测试盲区：

1. **本地 / Ollama 无密钥 LLM 激活（`src/ggmate/main.py`）**：原先仅在 `cfg.llm.api_key` 非空时才装配 `AutonomousAgent`，导致无需密钥的本地端点（如 Ollama）无法启用。已改为在配置了 `api_key` 或自定义 `base_url` 时均可激活。
2. **QQ 官方 WebSocket 网关启动（`src/ggmate/main.py`）**：当 `adapters.qq_official.mode == "ws"` 时，FastAPI `lifespan` 启动阶段未调用 `qq_adapter.start_ws_gateway(bus)`。已补齐启动逻辑（停机阶段 `qq_adapter.stop()` 已有任务取消逻辑）。
3. **资讯源 LLM 摘要回调与服务键对齐（`src/ggmate/main.py`）**：原先初始化 `SchedulerEngine` 时未传入 `summarizer` 回调，导致 `news_feeds[].summarize: true` 静默跳过摘要。现已在 `llm_client` 启用时接入 `_summarize_news`，并将 `registry.services["scheduler"]` 与 `SchedulerPlugin` 对齐。
4. **停机时清理 HTTP 客户端（`src/ggmate/agent/llm.py`、`src/ggmate/main.py`）**：为 `OpenAICompatibleLLMClient` 新增 `aclose()`，并在 FastAPI `lifespan` 关闭阶段统一清理 `multimodal.aclose()` 与 `llm_client.aclose()`。
5. **全量应用集成测试覆盖（`tests/test_app_integration.py`）**：新增 2 条端到端 `create_app()` 测试，覆盖所有适配器、RAG、定时调度器、本地 LLM 激活、主动推送 API 与 QQ WS 网关启动。

### 3.2 生产部署、RAG 增强与 QQ 接入

- **`18cb8a7`**（已合入 `origin/main`）：`RAGConfig` 支持独立 `embedding_base_url` / `embedding_api_key` / `embedding_dimension`，避免本机无鉴权 Embedding 服务误用 LLM Key。
- **`08df414`**（已合入 `origin/main`）：`MilvusVectorStore` 接入 Milvus 2.5+ 原生中文 BM25 稀疏向量 + 稠密向量 `RRFRanker(k=60)` 混合检索，补齐 `consistency_level="Strong"`。
- **待提交改动（已同步 `zzh` 实测通过）**：
  - `src/ggmate/adapters/qq_official.py` 补齐 WebSocket 网关指数退避断线重连、`READY` 日志与 `op=7/9` 处理；`src/ggmate/config.py` 同时兼容 `QQ_APP_ID` / `QQ_OFFICIAL_APP_ID` 与 `QQ_CLIENT_SECRET` / `QQ_OFFICIAL_CLIENT_SECRET`。
  - **CI/CD 建设**：新增 `.github/workflows/cd.yml`（`push main` CI 通过后自动触发 + 手动 `workflow_dispatch` 按钮，仅限 `main` 禁 PR 保障公开仓库安全）、`deploy/update_zzh.sh`（拉取代码 + 依赖检查 + 重启 + `/health` 验活 + 失败自动回滚）与 `deploy/deploy.ps1`（Windows 本地一键发布备用脚本）。

---

## 4. 平台接入进度与下一步

### 4.1 两条腿并行接入 QQ

| 方案 | 当前状态 | 进展 / 待办 |
| :--- | :--- | :--- |
| **路线 B：QQ 官方机器人（`q.qq.com` / 纳西妲）** | **已上线实测通过** | 已以 `mode: ws` 直连腾讯 WebSocket 网关（无需公网 Webhook / IP 白名单），实测 `/ping` 与 MiniMax-M3.1-Flash 真实对话均秒回 `200 OK`，并已将管理员 QQ OpenID 加入 `guard.owner_ids` |
| **路线 A：QQ 非官方（OneBot v11 + LLBot 8.3.2）** | **已上线实测通过** | LuckyLillia 审核通过并写入 `AUTH_TOKEN`，`ggmate-llbot` 扫码登录成功，反向 WebSocket（`ws://192.168.31.174:8020/ws/onebot`）实测 `/ping` → 引用回复 `pong` 通过，与官方机器人双通道并行在线 |

### 4.2 后续待办

1. **手动提交本地改动**：将本次 `PROGRESS.md`、`src/ggmate/config.py`、`src/ggmate/adapters/qq_official.py` 手动 `git commit` & `git push` 至 `origin/main`。
2. **补齐非官方 QQ 管理员**：如需在非官方小号侧用 `/kb` 管理知识库，把主 QQ 号加入 `zzh:/opt/ggmate/config.yaml` 的 `guard.owner_ids` 即可。
3. **可选增强**：往 Milvus `/kb` 批量导入真实原神/星铁攻略文档；接入本机 `dg-asr`（`:8090`）/ `dg-tts`（`:8091`）支持语音消息。
