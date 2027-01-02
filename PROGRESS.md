# GGMate 项目进度记录

> **最后更新**：2027-01-02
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
| **Part 4** | 三大平台适配器（OneBot v11 / QQ 官方 / 微信可爱猫）与主动推送 API | 已完成 | `src/ggmate/adapters/{onebot_v11,qq_official,wechat_keaimao}.py`、`src/ggmate/api/push.py`、`tests/fixtures/*` | `tests/test_adapters_part4.py`（13 通过） |
| **Part 5** | 游戏百科 RAG 与多模态（视觉 / 语音识别 / 语音合成） | 已完成 | `src/ggmate/agent/{rag,multimodal}.py` | `tests/test_rag_multimodal_part5.py`（6 通过） |
| **Part 6** | 无人值守定时调度器、Docker 容器化、CI 与开源文档 | 已完成 | `src/ggmate/scheduler/engine.py`、`Dockerfile`、`docker-compose.yml`、`.github/workflows/ci.yml`、`README*.md`、`docs/*` | `tests/test_scheduler_part6.py`（5 通过） |
| **整体集成** | `create_app()` 全量装配、`lifespan` 生命周期与跨模块联调 | 已完成 | `src/ggmate/main.py` | `tests/test_app_integration.py`（2 通过） |

---

## 2. 验收结果快照

- **本地单元测试与集成测试**：`.venv\Scripts\pytest.exe -q` → **131 passed, 0 failed**（含企业微信自建应用 `WeComAdapter` 加解密/验签/异步防超时回调/UTF-8 字节分段/Token 过期刷新重试/图文收发与固定出口代理、个人微信 WeChatPadPro iPad 协议适配器 WS/Webhook/私聊/群聊/`@` 与引用回复解析/去重/过期过滤/图片降级与群成员缓存、独立 Embedding 端点、Milvus BM25 混合检索、父子文档 Small-to-Big 切块与召回提升、RAG 分域分类过滤与叙事长切块、本地 Cross-Encoder Rerank 精排与阈值过滤、可插拔联网搜索 `web_search`、Agent 检索止损与最终步强制总结、气泡纯文本去 Markdown 清洗与 OneBot 引用回复控制、OneBot 群聊 `@` 提及保留与群友昵称缓存/API 还原、KQM TCL / KQM 主站攻略 / gcsim 机制与 BWIKI 剧情抓取清洗、Redis 12h 滑动 TTL 记忆/150k 异步滚动压缩/超长回复异步摘要/媒体索引化/群聊时间线去重持久化/OneBot 320 字合并转发防刷屏、Langfuse v3+ 全链路可观测性与 OTel 后台异步 Trace 隔离、PG `kb_documents` 双写、Markdown 标题感知切块与增量入库、攻略图库 `kb_images` 与带图回复、群聊旁听记忆/反推销与工具二分契约/CQ 码防泄漏与 3 态主动闲聊状态机、5 套高精渲染卡片、免 Cookie `#绑定<UID>`、原神全量武器/圣遗物离线基线+轻量同步+历史缓存自愈、Enka `gi/avatars.json` 新源同步与 Yatta 图标兜底，以及原神全角色 1.0–7.x 精准乘区/月曜/星曜伤害计算引擎及回归用例）。
- **代码检查**：`.venv\Scripts\ruff.exe check src tests scripts` → **All checks passed**。
- **Docker Compose 校验**：`docker compose config -q` → **退出码 0**。
- **生产机实测验收（`zzh` / `192.168.31.174:8020`）**：
  - `ggmate.service` 已通过 systemd 常驻运行，接入 **MiniMax-M3.1-Flash**（官方推荐参数，128K 上下文）、**PostgreSQL**（`ggmate` 业务库 + `kb_documents` 知识库真相源）与 **Milvus v2.6.7**。
  - 通过局域网 `POST /api/v1/mock/message` 实测通过：`/ping`、`/status`、`/help`、多轮对话与记忆、`calculate_dps`、`set_reminder`（APScheduler）、`query_player_panel`（Enka.Network 实测 200 OK）。
  - RAG 知识库全量上线并实测通过：
    - 独立 Embedding 端点（`18cb8a7`）对接本机 `llama-emb-igpu`（`bge-m3-Q8_0.gguf`，1024 维）；Milvus 原生中文 BM25 + 稠密向量 `RRFRanker(k=60)` 混合检索与 `Strong` 一致性（`08df414`）。
    - **PG + Milvus 生产双库架构（`1ad89fa`）**：PG `kb_documents` 存完整原文与结构化元数据/SHA256，Milvus 存 Markdown 标题感知分块、向量与 BM25 索引；支持增量跳过（`--dry-run` 1,031 篇 0.14s）与 `--reindex-from-pg` 重建索引。
    - **首批全量知识库已入库（0 失败）**：**1,031 篇文档 / 7,585 个分块**（覆盖原神 124 角色攻略 + 124 突破材料 + 256 武器 + 68 圣遗物，星铁 105 米游社攻略 + 20 BWIKI 攻略 + 101 晋阶材料 + 174 光锥 + 64 遗器，更新至原神 v7.3）。实测 Agent 自然语言问答（如 7.3「安娜丝塔夏 / 银昼」、星铁「飞霄 / 风举云飞的勇烈 / 我将，巡征追猎」）精准召回多份攻略与图鉴文档。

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

- **`18cb8a7` / `08df414`**：独立 Embedding 端点对接本机 `llama-emb-igpu`；`MilvusVectorStore` 接入 Milvus 2.5+ 原生中文 BM25 + 稠密向量 `RRFRanker(k=60)` 混合检索。
- **`3c70a9a` / `9603023`**：QQ 官方 WebSocket 指数退避断线重连；建立 `zzh` 自托管 GitHub Actions CI/CD（`.github/workflows/cd.yml`、`deploy/update_zzh.sh`、`deploy/deploy.ps1`）。
- **`1ad89fa`**：落地 PG `kb_documents` 真相源表 + Markdown 标题感知切块 + YAML frontmatter 元数据自动标注 + `scripts/fetch_{bwiki_guides,miyoushe_sr_guides,encyclopedia}.py` + `scripts/ingest_kb.py` 增量同步 CLI，并完成 1,031 篇 / 7,585 分块全量入库。
- **攻略图库（待提交部署）**：
  - 落地“磁盘存原图 + PG `kb_images` 存索引元数据”架构（预留 `summary` 字段供后续 VLM 扩展），新增 `KBImageStore`、AI 查图工具 `kb_find_image`、`AutonomousAgent` 带图回复（自动剥离 base64 不消耗 LLM token）、公开指令 `/img <角色或别称>`、管理员指令 `/kb addimg|imgs|delimg`、QQ 官方 `/files` 富媒体上传与纯文字自动降级，以及 `scripts/ingest_images.py`、`tests/test_kb_images.py`。
  - 新增米游社高质量一图流抓取脚本 `scripts/fetch_miyoushe_images.py`，已完成首批全量落盘（`data/kb_images/`，**106 张高清原图，0 失败**：原神西风驿站/猫冬 **48** 角色 + 星铁星穹中心 **58** 角色，含别称/版本 `.json` 元数据，已通过 `ingest_images.py --dry-run` 校验）。

- **命令主前缀统一与 LLBot 群聊主动闲聊（待提交部署）**：
  - 将默认主命令前缀调整为 `#`（仍向下兼容 `/` 与 `!`），统一更新所有内置插件的 `#help` 菜单与用法提示文案。
  - 新增 `src/ggmate/core/group_chat.py`（`GroupChatManager` + `GroupChatPlugin`），落地**群聊旁听记忆**（每群缓存最近 20 条记录）、**3 态主动闲聊状态机**（`IDLE` 默认 `0.3` 概率触发 → `ACTIVE` 5 分钟自由聊 → `COOLDOWN` 2 分钟冷却；`@` 优先并激活自由聊）、**两层防键政围栏**（敏感词硬拦截 + 旁听历史过滤 + Prompt 红线与 `[SKIP]` 静默跳过）、**引用计数并发防抢答锁**与管理员热开关 `#chat on|off|status`。
  - 修复 `OneBotV11Adapter` 反向 WebSocket 接收循环阻塞问题，改为非阻塞任务派发，避免机器人思考期间积压的群消息在回复后连环刷屏；新增 `tests/test_group_chat.py`（5 条用例）。
- **多数据源扩展与父子文档（Small-to-Big）RAG 重建（`598a1f8` / `353617a`，已上线 `zzh`）**：
  - 新增 `scripts/fetch_genshin_mechanics.py`（GitHub Tree/Contents API 零认证抓取 KQM TCL 319 篇 + gcsim 机制 5 篇 + KQM 主站攻略 209 篇）与 `fetch_genshin_lore.py` BWIKI 魔神/世界/传说任务支持（新增 40 篇世界观 + 306 篇魔神任务 + 95 篇世界任务），知识库扩展至 **3,095 篇文档**。
  - 落地**父子文档（Small-to-Big）RAG**：长文先按父块（1000 字叙事 / 750 字攻略）切分，再拆为 ~280 字精准子块入向量库检索，命中后按 `parent_id` 去重并提升返回完整父块；配合 RX 6950 XT 独显容器（`llama-emb-dgpu` on `:8081`，重建后停机保留不自启）全量重建 Milvus 索引至 **119,074 个父子分块**，并完成线上常驻集显 `:8083` 检索实测验证。
- **上下文窗口优化与 OneBot 超长回复合并转发（待提交部署）**：
  - **Redis 12h 滑动 TTL 短期上下文**：`ShortTermMemory` 与 `GroupChatManager` 统一支持 Redis 持久化与 12 小时滑动过期（`ttl_seconds: 43200`，服务重启不失忆，不可用时平滑降级内存并在停机时自动 `aclose()`）。
  - **150k 阈值异步滚动压缩与媒体索引**：适配 1M 上下文模型，估算上下文超过 `compress_threshold_tokens`（默认 `150000`）时后台异步压缩，保留最近 **10 条**原文并将更早历史合并入 `[Earlier Conversation Summary]`；单条助手回复超过 `600` 字后台异步压缩为 `[长回复摘要]`（私聊与群聊均生效）；图片/文件/语音入历史时自动转为 `[图片索引:...]` / `[文件索引:...]` 轻量占位。
  - **群聊双窗口去重**：群聊启用旁听时间线时不再重复写入/加载个人 `ShortTermMemory`；审查修复了重启后首条群消息在 `hydrate_ambient` 与 `record_user_message` 之间的时序重复问题，以及群聊超长回复未走异步摘要的问题。
  - **OneBot v11 合并转发防刷屏**：回复超过 `320` 字（`forward_threshold_chars: 320`）自动走 `send_group_forward_msg` / `send_private_forward_msg`（按段落拆节点，附带图片一并收入转发卡片，接口异常时自动降级普通消息）；新增 `tests/test_context_management.py`（6 条用例）。
- **RAG 分域检索与原神世界观/书籍/故事库（已上线 `zzh`）**：
  - 为 `BaseVectorStore` / `InMemoryVectorStore` / `ChromaVectorStore` / `PgVectorStore` / `MilvusVectorStore`（支持 `hybrid_search` 与 `search` 动态标量 `expr` 过滤）和 `KnowledgeBase.search` 新增 `scope`（`gameplay` / `lore` / `all`）与 `game` 过滤，隔离攻略数值与世界观/书籍考据，防止跨领域召回污染；`kb_search` 工具支持按意图自动路由，并对 `lore_analysis` 自动标注 `[社区考据/非官方实锤]`。
  - 为叙事类文档（`book` / `story` / `lore` / `lore_analysis`）启用自适应长切块（`chunk_size >= 850`、`overlap >= 100`）；更新 `scripts/ingest_kb.py` 目录映射。
  - 新增 `scripts/fetch_genshin_lore.py`，支持零认证批量抓取原神全量游戏内书籍（Yatta API，625 本）、角色故事（140 角色）、武器故事（282 把）、圣遗物 5 件套故事（65 套）及 BWIKI 北陆图书馆世界观/编年史词条；新增 `scripts/fetch_miyoushe_lore.py`，支持从米游社 `#考据` 话题、原学关键词与指定作者 UID 抓取社区考据帖（含热度/时效/字数/非考据标题四道过滤与 Quill Delta 转 Markdown），以 `category: lore_analysis` 独立入库；新增 `tests/test_rag_scope.py`（5 条用例）。

- **高可读性角色面板图与活动日历渲染体系（待提交部署）**：
  - 借鉴 `TRSS-Yunzai` / `Miao-Plugin`（MIT 协议）核心架构，新增纯 Python `Jinja2 + Playwright Chromium` 渲染引擎 `src/ggmate/render/engine.py`（懒加载单例浏览器、`device_scale_factor=2` Retina 高清截图、`asyncio.Semaphore` 并发保护、本地磁盘 + 内联 base64 `AssetCache` 避免 `about:blank` 跨域拦截与外网阻塞、离线 SVG 占位兜底），并接入 `src/ggmate/main.py` 生命周期关闭清理与 `pyproject.toml` `[render]` 可选依赖。
  - 新增 `src/ggmate/plugins/hoyo_query/metadata.py`（覆盖原神 1.0–7.x 全量 110+ 角色 ID/中文名/元素/别称/生日/天赋书星期表，并支持在线同步 Enka `characters.json` / `loc.json` 落盘，彻底消除“未识别”角色）、`scoring.py`（确定性圣遗物有效词条权重评分与 `C~MAX` 评级、有效高亮/无效压灰与强化档位箭头）与 `calendar.py`（米游社官方公告 API + 本地深渊/剧诗/生日/今日天赋书推算）。
  - 在 `src/ggmate/core/storage.py` 新增 `player_panel_cache` 表与 `PanelCacheStore`，按 `(game, uid)` 持久化合并历史查过的展柜角色并标记本次刷新角色；在 `EnkaGenshinClient` 补全白值/绿字、命座、天赋、武器、5 件圣遗物完整解析并支持国内镜像源（`enka_fallback_urls`）自动切换。
  - 落地 **5 套高精高信息密度卡片模板**（`panel_list.html` `#面板`/`#角色面板`/`#面板列表` 紧凑 3 列高信息卡片、`character_detail.html` `#面板 <角色名>` 大立绘+半透明毛玻璃属性卡+真命座/天赋图标+伤害表、`calendar.html` `#日历` 13 天甘特图+官方活动横幅+星级头像天赋书矩阵、`artifact_detail.html` `#圣遗物` 5 件套深度副词条拆解与替换建议、`realtime_note.html` `#体力`/`#note` 树脂进度条+每日/周本/洞天/参量质变仪/派遣状态），升级 `query_player_panel` 与 `query_realtime_note` 自动通过 `_outbound_images` 附带高清卡片图并禁止 LLM 输出炸版 Markdown 表格。
  - 新增**原神全角色（1.0–7.x）精准伤害计算引擎** `src/ggmate/plugins/hoyo_query/damage.py` 与声明式全角色模型库 `damage_specs.py`：完整实现传统直伤/增幅/激化/剧变、**6.x 挪德卡莱月曜反应**（月感电/月绽放/月结晶，`6*EM/(EM+2000)`、无视防御与常规元素伤杯、可暴击）、**7.x 至冬星曜反应**（星超导/星扩散，极星辉域动态层数系数、双暴与擢升区）、Lv.91–100 等级曲线、治疗/护盾/拐力数值（含班尼特白字加攻、申鹤冰翎、云堇旗阵）与 37 套圣遗物/主流专武自动加成，**100% 覆盖全部 118 个内置角色**。
  - 客观审查与回归修复：修复 3 命天赋 `+3` 归属（优先 Enka `SkillOrder`+`ProudMap`，离线按 `C3_TALENT_SLOT` 精确区分 A/E/Q）、补齐 37 套 1.0–7.x 离线圣遗物表与 6.x 四星角色星级、清理未验证的 `UI_Talent_C_*` 死链、补解析 Enka 治疗加成（`fightPropMap["26"]`）与角色别名归一化；`tests/test_panel_render.py` 共 9 条用例全通过，并通过 5 张真实 Chromium 2× Retina 渲染图肉眼视觉核验。
- **全链路 Langfuse v3+ 可观测性接入（待提交部署）**：
  - 新增 `src/ggmate/core/observability.py`（`ObservabilityManager` + `ObservationHandle` + `sanitize_payload`）与 `src/ggmate/config.py` 中 `ObservabilityConfig` / `LangfuseConfig`（`pyproject.toml` 新增可选依赖 `observability = ["langfuse>=3.0.0"]`），支持未安装 SDK / 关闭开关零开销 No-Op、全链路异常静默隔离与关闭时带超时的 `flush()`/`shutdown()`。
  - 在 `src/ggmate/agent/llm.py` 新增 `LLMUsage` 并扩展 `LLMResponse(model, usage)`，自动提取 OpenAI / MiniMax / DeepSeek 精确 `prompt_tokens`、`completion_tokens`、`cached_tokens`、`reasoning_tokens`。
  - 全链路埋点覆盖：
    - 主对话与快捷命令（`router.py` + `graph.py`）：按群聊 `group:{channel_id}` / 私聊 `private:{user_id}` 对齐 `session_id`，记录 `group_chat.evaluate`、`multimodal.preprocess`、`agent.load_memory`、`llm.chat`（多轮 Generation + 精确 Token）、`tool.*`（剥离 `_outbound_images` 字节流）、`agent.save_memory` 与 `#命令` 执行；群聊未触发回复的水群消息默认不建 Trace 防噪声。
    - Parent-Child RAG 检索（`rag.py`）：`rag.search`（`retriever` 类型）分段计时 `embed_ms`、`store_search_ms`，记录子块命中数与晋升父文档（`doc_id`/`title`/`category`/`score`/`matched_child[:120]`）。
    - 后台异步与定时任务（`memory.py` + `group_chat.py` + `main.py`）：私聊/群聊长回复摘要、150k 历史滚动压缩、定时新闻摘要通过 OTel 空上下文 + 独立 `trace_id` 启动 detached Trace，携带 `parent_trace_id` 与同一 `session_id` 回链主对话，不拉长主对话延迟。
  - 安全与防膨胀：递归脱敏 `cookie`/`ltoken`/`stoken`/`secret`/`api_key`/`authorization`，剥离 `data:image/...;base64,...` 为占位符，超长字段按 `max_field_chars` 截断。
  - 客观复审与测试：验证 `langfuse==5.4.0` `propagate_attributes` 顺序与 OTel detached Trace 隔离；`tests/test_observability.py` 共 8 条用例全通过（含真实 `langfuse` SDK + `InMemorySpanExporter` 烟雾测试），全量 `pytest` 87 passed、`ruff` 0 告警。
- **面板查询体验优化、角色 ID 修正与免 Cookie UID 绑定**：
  - 优化 `PluginRegistry` 命令正则（`src/ggmate/core/plugin_sdk.py`），支持中文命令无空格紧贴参数（如 `#面板104724563`、`#绑定104724563`）与 ASCII 命令后接数字边界（`#uid104724563`），按名称长度降序匹配避免前缀抢占。
  - `cmd_uid` 与 `query_player_panel` 改为纯图片回复（不再附带长文案导致 OneBot 折叠为合并转发）；修正 `metadata.py` 中 `10000149`（安娜丝塔夏 / `UI_AvatarIcon_Anastasya` / 冰 / C3=Q）、`10000137`（米提亚 / `UI_AvatarIcon_Mitya`）与 `10000133`（桑多涅）映射。
  - 在 `HoyoQueryPlugin` 新增免 Cookie 的 `#绑定 <UID> [genshin|hsr]`（别名 `#绑定uid` / `#binduid`，群聊与私聊均可用，不触发自动签到且重复绑定同 UID 时保留已有 Cookie 与签到状态），并更新 `#面板` / `#圣遗物` 未绑定引导文案；`tests/test_panel_render.py` 扩展至 10 条用例全通过。
- **本地 Rerank 精排、联网搜索 `web_search` 与 Agent 检索止损（已上线 `zzh`）**：
  - **本地 Cross-Encoder Rerank（`llama-rerank-igpu` on `:8084`）**：在 `zzh` 集显（AMD Phoenix3 `/dev/dri/renderD129`）常驻部署 `bge-reranker-v2-m3-Q8_0.gguf`（607 MB，独立于 RX 6950 XT 独显）。在 `src/ggmate/agent/rag.py` 新增 `BaseReranker` / `OpenAICompatibleReranker`（支持 sigmoid 归一化、单条文档 1200 字安全截断、本地回环自动禁用代理环境变量、超时/异常自动降级向量排序），在 `KnowledgeBase.search` 先取 `rerank_top_n=16` 候选精排并按 `rerank_min_score=0.35` 过滤噪声，`rag.search` Langfuse Span 补录 `rerank_ms` / `rerank_top_score` / `rerank_dropped` / `rerank_error`；未命中时返回 `matched: false` 与中文 miss 提示。
  - **可插拔联网搜索（`src/ggmate/agent/web_search.py`）**：新增 `WebSearchClient` 与 `WebSearchPlugin`（`web_search` 工具），支持 `minimax`（Coding Plan `/v1/coding_plan/search`，默认复用 `llm.api_key`）、`bocha`、`tavily` 三家 Provider，内置超时/异常优雅降级与 Langfuse `web_search.query` Span。
  - **Agent 检索止损与最终步强制总结（`src/ggmate/agent/graph.py`）**：系统提示明确 `kb_search` 最多 1–2 次、未命中立即切 `web_search`（社区黑话/热梗/实时资讯支持首轮并行）；第 2 次 `kb_search` 自动注入 `budget_notice`；达到 `max_steps` 时屏蔽工具（`tools=None`）并注入 `FINAL_STEP_SYNTHESIS_PROMPT` 强制基于已有上下文输出最终答复，兜底文案全面中文化；新增 `tests/test_rerank_and_web_search.py`（5 条用例），全量测试增至 93 passed。
- **聊天气泡去 Markdown 清洗与 OneBot 取消默认引用回复（`16ad1cc`，已上线 `zzh`）**：
  - **Prompt 约束 + 后处理纯文本清洗（`src/ggmate/agent/formatting.py`、`src/ggmate/agent/graph.py`）**：更新 `DEFAULT_SYSTEM_PROMPT` 全局要求使用适合 QQ/微信纯文本气泡的排版；新增 `markdown_to_plain_text()` 清洗器（标题转 `【标题】`、剥离 `**`/`*`/`__`/`~~`/代码块围栏、无序列表转 `• `、Markdown 表格自动展平为分条文本，同时保护带空格及紧贴数字的乘法公式如 `2*3 + 4*5`、`攻击*1.2 + 暴击*1.5` 与下划线标识符），在 `AutonomousAgent` 生成 `final_reply` 后统一清洗，确保气泡输出与写入多轮记忆/群聊时间线的均为干净纯文本。
  - **OneBot v11 引用回复模式控制（`src/ggmate/config.py`、`src/ggmate/adapters/onebot_v11.py`、`config.example.yaml`）**：新增 `OneBotAdapterConfig.reply_quote_mode`（`"never" | "group_only" | "always"`，默认 `"never"`），私聊与群聊默认均不再附加占空间的引用回复段；同时保留上游 `OutboundMessage.reply_to_id`，不影响 `qq_official` 的被动回复 `msg_id` 凭证。
  - 新增 `tests/test_formatting.py`（5 条用例）并扩展 `tests/test_adapters_part4.py` 覆盖三种引用模式，全量测试增至 **98 passed**，`ruff` 0 告警。
- **GitHub Actions CI/CD 依赖与自动部署修复（`2399087` / `9bfc398`，已上线 `zzh`）**：
  - 将 `jinja2>=3.1.4` 加入 `pyproject.toml` 的 `[project.optional-dependencies].dev`，修复云端 CI 仅安装 `.[dev]` 导致 `tests/test_panel_render.py` 报 `No module named 'jinja2'` 连续失败的问题。
  - 在 `deploy/update_zzh.sh` 中，触发 `pyproject.toml` 变更后的 `--no-build-isolation -e .` 更新前，增加 `hatchling` 检测与自动补装（`hatchling>=1.25.0`），修复 `zzh` 虚拟环境缺少构建后端导致的 CD 失败；最新提交已实现 CI 与 CD 双绿通过。
- **面板武器与圣遗物元数据根源修复及缓存自愈（已上线 `zzh`）**：
  - 新增随包内置全量离线基线 `src/ggmate/plugins/hoyo_query/data/genshin_equip_baseline.json`（~20 KB，覆盖原神 1.0–7.x 282 把武器与 65 套圣遗物）与一键更新脚本 `scripts/update_equip_baseline.py`，彻底消除未命中时泄露英文内部标识（如 `Catalyst_Fossil` / `Sword_*`）的问题。
  - 升级 `GameMetadataStore`（`src/ggmate/plugins/hoyo_query/metadata.py`）：新增轻量中文装备双源同步（Yatta + Hakush，~50 KB 级，原子落盘 `data/meta/genshin_equip_zh.json`，基于磁盘 `mtime` 24h TTL 与 `asyncio.Lock` 并发防重），Enka 15MB `loc.json` 退为次选兜底不再阻塞首屏；多级武器/圣遗物解析（`item_id` → `icon_stem` → `loc_zh` → 内置表 → 中文武器类型兜底）永不泄露英文前缀。
  - 在 `plugin.py` 持久化保存武器 `item_id` / `name_hash` 与圣遗物 `set_name_hash`，并落地全链路自愈函数 `heal_character_equipment()`（覆盖 `fetch_panel`、`render_panel_list_card`、`render_character_detail_card`、`render_artifact_detail_card`），自动修复旧 SQLite 缓存中异常武器名（如 `Catalyst_Fossil` → `祭礼残章`）及缺失的圣遗物套装标签/详情，并支持未命中时 10 分钟防抖后台异步刷新。
  - 移除 `cards.py` 中 `w_name[:5]` 硬截断，优化 `panel_list.html` 中 `.weapon-mini` / `.set-mini` 的 Flex 溢出布局；新增 2 条回归测试（`tests/test_panel_render.py`），全量测试增至 **100 passed**，`ruff` 0 告警。
- **面板渲染清晰度提升与全元素动态主题底色升级（已上线 `zzh`）**：
  - **高 DPI 与字体锐化（`src/ggmate/render/engine.py`、`src/ggmate/config.py`、`config.example.yaml`）**：将默认 `render.device_scale_factor` 由 `2.0` 提升至 `2.5`，移除 Chromium 启动参数 `--font-render-hinting=none` 避免 Linux 环境下 CJK 字体笔画偏细；`base.css` 启用 `text-rendering: geometricPrecision` 并提亮副文本/弱化文本对比度。
  - **全元素动态渐变主题底色（`src/ggmate/render/templates/base.css`、`character_detail.html`、`artifact_detail.html`）**：对标 Miao-Plugin 视觉风格，为原神与星铁全部 10+ 种元素（火/水/风/雷/草/冰/岩/量子/虚数/物理）配置独立的背景渐变、卡片半透明底色与高亮光晕 CSS 变量，统一应用至角色详情卡与圣遗物详情卡。
  - **紧凑高可读排版与信息补全（`character_detail.html`、`artifact_detail.html`、`src/ggmate/plugins/hoyo_query/cards.py`、`metadata.py`）**：将角色详情卡与圣遗物详情卡视口宽度由 `720px` 收缩至 `620px` 以提升移动端/QQ 压缩后的文字相对字号与清晰度；拉高弱化副词条透明度（`0.42 → 0.64`）；补全武器卡套装效果兜底说明、SVG 纹章天赋/命座兜底图标、圣遗物套装名·部位标题拼接与 `Catalyst_Brisingamen`（帷间夜曲）/ `15043` / `15044` 离线元数据；全量 `pytest` 100 passed、`ruff` 0 告警，并通过水/火双元素本地 Chromium 2.5× 渲染图肉眼验收。
- **Enka 新角色元数据迁移与图标 CDN 容错修复（已上线 `zzh`）**：
  - **Enka 角色与本地化数据源升级（`src/ggmate/plugins/hoyo_query/metadata.py`）**：将已停更的 `store/characters.json`（仅 68 KB，缺失 5.x/6.x 角色）与 15 MB `store/loc.json` 迁移至新版 `store/gi/avatars.json`（~369 KB）与 `store/gi/locs.json`（~267 KB）；新增 `_normalize_enka_icon()` 兼容新版 `/ui/<IconName>.png` 路径格式；新增 `is_enka_char_cache_stale()`（自动识别 `<120 KB` 旧版缓存触发无感升级）并解耦 `sync_enka_metadata()` 中 `need_loc` 与 `need_chars` 的刷新判断，同时补齐 `10000106`（玛薇卡）与 `10000125`（少女/哥伦比娅）离线命座与技能图标兜底。
  - **后台同步触发与图标双源 CDN（`src/ggmate/plugins/hoyo_query/plugin.py`、`cards.py`）**：`fetch_panel()` 新增角色缓存过期与缺失 `const_icons`/`skill_icons` 检测以触发防抖后台同步；将已失效的 `profile.microgg.cn/ui/` 备用图标源替换为可用度实测 200 OK 的 `gi.yatta.moe/assets/UI/`，并在 `_icon_urls()` 增加 `/ui/` 与 `.png` 剥离防护；新增回归测试 `test_enka_gi_avatars_icon_normalization_and_sync`（`tests/test_panel_render.py`），全量 `pytest` 增至 **101 passed**，`ruff` 0 告警。
- **面板查询纯图片回归修复与未检索面板点评幻觉止损（Langfuse 实测溯源）**：
  - **根因（Langfuse trace `2fbf8d8d0945ec6fb2ee0e03aaa7b777`）**：`# 火神面板`/`#火神面板` 未命中 `uid`（面板）指令快路径而落入 AI Agent；系统提示词仍写着「返回面板图时给出 2-4 句有见地的强度/提升优先度点评」，与工具返回的 `render_note`（要求 `[SKIP]` 只发图）直接冲突，导致模型输出长文 + 图片被 OneBot 合并为聊天记录。该回合仅调用 `query_player_panel`，未调用 `kb_search`/`web_search`，模型凭参数记忆幻觉出「玛薇卡火+雷双元素 / 雷主或欧洛伦做熔火增幅」（知识库 `data/kb/genshin/玛薇卡.md` 实际为纯火直伤 + 融化/超载队），错误点评又被 `agent.save_memory` 写入短期记忆，下一轮 `history_messages=6` 复读二次污染。
  - **修复**：`plugin_sdk.command()` 新增 `suffix` 后缀式中文命令（`#火神面板`/`#火神面板 104724563`/`#火神 面板` 直接走 `cmd_uid` 纯图片快路径，`router` 兼容命名分组参数）；重写系统提示词：面板图默认输出 `[SKIP]`，只有用户明确要分析/建议时才输出文字且必须先经 `kb_search`/`web_search` 检索地基；`query_player_panel` 工具结果新增机器可读 `image_only_default=True`，`AutonomousAgent` 新增硬护栏：本轮若挂载面板图且未调用任何检索工具，强制丢弃未检索文字（`[SKIP]`，含 `max_steps` 兜底分支），且不写入短期记忆；用户明确问配队/建议且已调用检索时才保留文字。
  - **复盘补修（客观审查）**：`metadata.py` 中别名「火神」同时挂在班尼特与玛薇卡上且班尼特先注册，`#火神面板` 会被 `_find_character_in_panel` 解析成班尼特（落回全员面板列表卡）；已移除班尼特的 meme 别名「火神」，`#火神面板` 稳定命中玛薇卡角色详情卡。
  - **验证**：新增 `test_panel_image_only_guard_drops_ungrounded_text`、`test_panel_image_with_grounded_kb_search_keeps_text`、`test_panel_image_only_guard_applies_at_max_steps`（`tests/test_agent_part3.py`）与 `#火神面板`/`#火神面板 104724563` 快路径、别名解析、旧前缀兼容断言（`tests/test_panel_render.py`），全量 `pytest` **104 passed**，`ruff` 0 告警。
- **活动日历祈愿时间与挪德卡莱/至冬天赋本修复（已上线 `zzh`）**：
  - **祈愿/活动真实起止时间**：`calendar.py` 新增 `getAnnContent` 公告正文抓取与解析（`_strip_html`、`_extract_period_from_content`、`_parse_version_open_times`），不再用 `getAnnList` 的公告展示期（如尼可/法尔伽/神铸赋形公告 12-31 发布即显示为已开始），改为读取正文的「祈愿时间」「整体活动时间/活动时间」；「X.Y版本更新后」按版本更新说明的维护开始时间 + 预计完成小时数解析，解析失败才回退接口时间。
  - **挪德卡莱 / 至冬天赋书**：`metadata.py` 补齐 `TALENT_BOOKS`（挪德卡莱：月光/乐园/浪迹；至冬：慈爱/坚忍/荣光）与 `TALENT_BOOK_ICONS`（104358–104373），修正纳塔「焚燃」→「焚燔」及 6.x/7.x 角色地区与天赋日归属（含 10000133 桑多涅图标、10000136 米提亚等），新增 `_EXTRA_TALENT_ROSTER` 收纳尚未纳入伤害模型名册的杜林/雅珂达/洛恩/布伦妮/瓦列里/沃雅妮莎/薇斯纳/达妮卡/阿罗夏/奥黛塔（仅参与天赋轮换，保持「元数据角色均有伤害模型」约束）；`cards.py` 补充两地区配色，`scripts/fetch_encyclopedia.py` 同步天赋开放日表。
  - **验证**：新增公告正文时间解析、挪德卡莱/至冬天赋分组回归用例（`tests/test_panel_render.py`），全量 `pytest` **105 passed**，`ruff` 0 告警，并用实网公告 + Chromium 真实渲染日历图肉眼确认祈愿条显示「3 天后开始」、天赋矩阵出现挪德卡莱·浪迹与至冬·荣光分组及图标。
  - **客观复审**：核对 `calendar.py` 解析逻辑（标签优先级、`版本更新后` 以维护开始 + 预计完成小时换算、解析失败回退接口时间）与 `metadata.py` 角色归属/四星/天赋日无冲突，复审当日实网复测祈愿「尼可/法尔伽/神铸赋形」仍为「3 天后开始」，未发现阻塞性缺陷；遗留：`_EXTRA_TALENT_ROSTER` 角色只进日历天赋轮换、不进角色主表（`#杜林面板` 仍按面板角色名直接匹配可命中，但离线别名解析与专属伤害模型缺失，命中后伤害走通用乘区估算）、武器突破材料副本是否上图待用户决定。
  - **复盘补修（日历条上限与噪声）**：移除 `bars[:18]` 截断改为展示全部窗口内条目；`fetch_official_announcements` 结构化跳过 `type_id=2` 的「游戏公告」分组（版本更新说明、周边/原声、米游社签到等非游戏内活动，正文仍保留用于解析维护时间），实网窗口内条目由 33 条收敛为 26 条（「风之歌与花之名」「七圣召唤热斗模式」等不再被挤掉），新增 `test_calendar_fetch_skips_game_notices_and_keeps_all_bars`，全量 `pytest` **106 passed**、`ruff` 0 告警。
  - **新上下文客观复审**：复核两处提交与实网抓取结果（6 条祈愿均解析出正文真实起止时间、活动起止合理、`type_id=2` 游戏公告仅作维护时间来源不进入日历），未发现阻塞性缺陷；补修两处细节：`_parse_version_open_times` 兼容维护时长不带「个」的写法（「预计5小时完成」），公告分类不再把标题含「活动：」+「祈愿」的新手福利活动（如「巡历雪境，凝铸锋锐」）误判成祈愿卡池；已在现有用例中补断言，全量 `pytest` **106 passed**、`ruff` 0 告警。
  - **10 名 6.x/7.x 角色专属伤害模型补齐并并入角色主表**：从 biligame 原神WIKI 角色页抓取 Lv.10 技能倍率（杜林/雅珂达/洛恩/布伦妮/瓦列里/沃雅妮莎/薇斯纳/达妮卡/阿罗夏/奥黛塔），生日/地区与 Yatta 角色接口交叉核对一致；在 `damage_specs.py` 为 10 人分别建立专属 `CharDamageSpec`（直伤/治疗/护盾/星超导/星扩散/基础增伤，均基于 WIKI 真实倍率），`metadata.py` 将 10 人迁入 `_RAW_GENSHIN_META` 并移除 `_EXTRA_TALENT_ROSTER` 过渡名册及其合并逻辑，角色主表与天赋日历统一走同一数据源。说明：星耀祝礼的「星反应基础伤害 +14%」与奥黛塔 A4「+30%」按引擎乘区近似并入 `stellar_bonus`，瓦列里攻斥指令按 WIKI Lv.10 数值列为 `_buff` 参考行，阿罗夏猎者之准按零命单层 21.2% 计，未编造倍率。更新 `test_panel_render.py` 中「瓦列里仅轮换名册」旧断言为角色主表命中断言，全量 `pytest` **106 passed**、`ruff` 0 告警（全量测试中「元数据角色均有专属伤害模型」不变量已自动覆盖 10 名新角色）。提交 `5d5551a`，已推送并通过 CI/CD 上线 `zzh`。
  - **数据与公式客观复核**：以 WIKI Lv.10 原始属性表逐项复算 10 人倍率（含多段求和/乘法项）全部一致，生日/地区与 Yatta 交叉核对一致，公式复用项目既有引擎（直伤/治疗/护盾/星超导/星扩散乘区未改）；修正一处建模错误：阿罗夏「猎者之准」加攻此前误按六命两层 42.4% 计，已改为零命单层 21.2%（提交 `8522739`，CI/CD 双绿已上线）。已披露的近似项：杜林「肇象」增伤按上限 75% 固定计入白焰/黑蚀之龙（2000 攻击力实际约 60%）；奥黛塔 `stellar_bonus=0.44`、薇斯纳/达妮卡 `stellar_bonus=0.14` 为星耀祝礼/A4 反应增伤在满攻击力条件下的近似；瓦列里攻斥指令仅列为 `_buff` 参考行；固定倍率被动行挂在对应技能 `talent_idx`，天赋 10 级数值精确、非 10 级会随技能等级微动。

- **群聊随机冷却、系统提示词清理中文化与派蒙身份（2027-01-02）**：
  - **群聊主动闲聊随机冷却**：`ProactiveChatConfig`（`src/ggmate/config.py`）将固定 `cooldown_duration_seconds=120` 替换为 `cooldown_min_seconds=50` / `cooldown_max_seconds=70`（两者同为 0 时仍禁用冷却），`GroupChatManager._advance_state` 进入冷却时用 `random.uniform(min, max)` 抽样冷却时长（`src/ggmate/core/group_chat.py`），`#chat on/status` 提示同步改为「冷却 50~70s」，`config.example.yaml` 与 `tests/test_group_chat.py` 同步更新；`@` 显式唤醒可打断冷却并重置自由聊窗口的行为保持不变（已有回归用例覆盖）。
  - **基础系统提示词清理、中文化与身份调整**：将 `DEFAULT_SYSTEM_PROMPT`（`src/ggmate/agent/graph.py`）重写为精简中文 4 条行为规则，身份调整为派蒙（PAIMON，旅行者单推人，被玩家称为「原初永恒统辖矩阵」「应急食品」）；移除与工具描述/工具返回重复的工具专属规则（`kb_search` 1~2 次止损、热梗/实时资讯直达 `web_search` 及并行、面板只发图 `[SKIP]` 已由工具返回 `render_note` 承载），并避免在提示词中硬编码工具名；把原先只在提示词里的「回答配装/配队可附现成信息图」迁入 `kb_find_image` 工具描述（`src/ggmate/agent/rag.py`），同步更新 `tests/test_agent_part3.py` 断言。全量 `pytest` **106 passed**、`ruff` 0 告警。
- **新增 `/new` 新开上下文指令（已上线 `zzh`，2027-01-02）**：
  - `SessionResetPlugin`（`src/ggmate/plugins/system/plugin.py`，名称 `session_reset`，在 `src/ggmate/main.py` 与 `MemoryManager`/`GroupChatManager` 一起装配）注册快路径指令 `/new`（别名 `/reset`），普通用户可用：私聊清空当前会话的短期历史与压缩摘要，群聊额外清空本群 `ambient` 旁听时间线（内存 + Redis `ggmate:ambient:*`）；长期画像/账号绑定保留不清，指令消息本身走快路径不会写入上下文。
  - `MemoryManager` 新增 `clear_context()`（`src/ggmate/agent/memory.py`）并在清除时递增会话 epoch，后台长回复摘要与 150k 滚动压缩写回前校验 epoch，避免 `/new` 之后旧后台任务把旧摘要/旧历史写回复活；`GroupChatManager` 新增 `clear_ambient()`（`src/ggmate/core/group_chat.py`）。
  - 验证：新增 3 条回归用例（私聊清空保留长期画像、后台压缩竞态不复活旧摘要、群聊清空 ambient 内存与 Redis）及 `create_app` 全量装配 `/new` 断言，全量 `pytest` **109 passed**、`ruff` 0 告警；同步更新 README 中英文指令表。
  - **部署验证**：提交 `dfc2696` 已推送，GitHub Actions CI 与 CD（部署到 `zzh`）双绿通过；`zzh` 已切到 `dfc2696`、`ggmate.service` active、`/health` 插件列表含 `session_reset`，并通过生产 `POST /api/v1/mock/message` 实测 `/new` 返回 200 与「已开启新对话，之前的聊天上下文已清空。」（使用临时测试用户，不影响真实会话）。
- **群聊闲聊反推销、工具二分契约、CQ 码防泄漏与旁听记忆净化（2027-01-02）**：
  - **问题溯源与文档归档**：基于 `zzh` Langfuse 真实群聊 Trace 定位四大根因并归档方案与后续演进规划（本地 RoBERTa 高置信度闲聊门控，暂不执行）至 `docs/issues/问题总结-闲聊人设僵化与功能推销-2027-01-02.md`。
  - **P0-1 CQ 码与非文本泄漏修复**：`src/ggmate/core/events.py`（`MessageEvent.model_post_init` 仅在调用方未显式传入 `clean_text` / `segments` 时才由 `raw_text` 补全）；`src/ggmate/adapters/onebot_v11.py` 新增 `json`（QQ 小程序/分享卡片）段解析为 `[分享卡片: ...]`；`group_chat.py`（`record_user_message`/`evaluate`）、`graph.py`（`_build_default_user_content`）与 `multimodal.py`（`preprocess_event`）统一移除 `event.raw_text` 回退，空 `@` 兜底为自然占位 `（群友 @ 了你，没附带文字）`。
  - **P0-2 群聊中文提示词与工具二分契约**：在 `src/ggmate/core/group_chat.py` 新增中文 `GROUP_CHAT_STYLE_PROMPT`（自然简短接话、严禁功能推销/报菜单、账号操作严控 + 检索查证“有问必查、无问不查”）并中文化 `GROUP_SAFETY_GUARDRAIL_PROMPT` 与 `PROACTIVE_CHAT_STYLE_PROMPT`；在 `src/ggmate/agent/graph.py` 对所有群聊模式（`explicit`/`proactive`/`active_chat`）统一注入 `GROUP_CHAT_STYLE_PROMPT`。
  - **P0-3 消除 `cookie_bound` 推销诱因**：`src/ggmate/agent/memory.py`（`format_memory_context`）中文化并移除 `cookie_bound=yes/no`，增加静默参考约束，防止闲聊时主动提 UID 或催绑定。
  - **P1-1 净化旁听记忆**：`src/ggmate/core/group_chat.py` 将机器人发言人由 `GGMate(我)` 统一为 `派蒙(我)`，`format_ambient_context` 改为中文防模仿头部、折叠多行换行并将机器人历史回复截断至 140 字。
  - **验证**：同步更新 `tests/test_group_chat.py`、`tests/test_context_management.py` 并新增 3 条回归测试（纯图片/小程序卡片/空 `@` 不泄漏 CQ 码、`explicit` 注入群聊准则且不暴露 `cookie_bound`、旁听记忆换行折叠与截断），全量 `pytest` **112 passed**、`ruff` 0 告警。
- **OneBot v11 群聊 `@` 提及保留与群友昵称还原（2027-01-02）**：
  - **问题根因**：`OneBotV11Adapter.parse_event` 拼接 `clean_text` 时仅保留 `seg.type == "text"`，所有 `at` 段均被丢弃，导致 LLM 看不到消息中 `@其他群友` 的对象（例如 `@bot 记住这个人是大粪池@张志源` 被裁剪为 `记住这个人是大粪池`，bot 误认发言者本人）。
  - **修复（`src/ggmate/adapters/onebot_v11.py`）**：解析 `at` 段保留可选 `name`；新增 `_build_clean_text` 过滤 `@bot` 自身但保留 `@其他群友`（`@群名片/昵称`）与 `@全体成员`；新增 2000 条上限的 `(group_id, user_id) -> 昵称` 内存缓存；新增 `resolve_event_mentions` / `_call_api`（同时支持 HTTP API 与 Reverse WS `echo` 回包），缓存未命中时并发调用 `get_group_member_info`（2s 超时、单条上限 5 人）补查昵称，失败自动兜底 `@QQ号`；客观审查补修 Reverse WS 重连竞态下 `finally` 误取消新连接 `_pending_echoes` 的问题与多提及并发补查。
  - **验证**：在 `tests/test_adapters_part4.py` 新增 3 条用例覆盖缓存/`name`/`@all`/兜底、HTTP API 补查缓存复用与 Reverse WS `echo` 补查，全量 `pytest` **115 passed**、`ruff` 0 告警。
- **群聊主动闲聊开关 `#chat on/off` 数据库持久化（2027-01-02）**：
  - **问题根因**：`GroupChatManager.set_group_enabled()` 仅将 `enabled_override` 存在内存会话中，服务重启后清空并回退到 `config.yaml` 默认值（`proactive_chat.enabled: false`），导致重启后 `#chat on` 自动失效、且 `@` 唤醒无法激活 5 分钟自由聊窗口。
  - **修复**：在 `src/ggmate/core/storage.py` 新增 `GroupChatSetting` 表（`group_chat_settings`，联合唯一键 `(platform, channel_id)`，随 `Base.metadata.create_all` 自动建表，兼容 SQLite/PostgreSQL）与 `GroupChatSettingStore`；`GroupChatManager`（`src/ggmate/core/group_chat.py`）新增可选 `setting_store`、`load_persisted_settings()` 与 `set_group_enabled_persisted()`，`GroupChatPlugin` 写库失败时明确提示仅本次运行生效；`src/ggmate/main.py` 在 `lifespan` 中 `await db.init_db()` 之后、`start_adapters()` 之前加载已持久化的群开关。
  - **验证与客观审查**：在 `tests/test_group_chat.py` 新增 2 条回归测试（`#chat on/off` 跨重启恢复并验证重启后 `@` 激活自由聊窗口、写库异常提示不崩溃），全量 `pytest` **117 passed**、`ruff` 0 告警；复核跨库建表、启动时序与异常降级，无阻塞性缺陷。
- **个人微信（WeChatPadPro iPad 协议）接入与隔离部署（2027-01-02）**：
  - **协议端隔离部署**：新增 `deploy/wechat-padpro/{docker-compose.yml,.env.example}`，在 `zzh:/opt/ggmate/deploy/wechat-padpro` 部署 `ggmate-wechatpadpro` + 独立内网 `ggmate-wechat-mysql` / `ggmate-wechat-redis`（零端口冲突，API/WS 仅监听 `127.0.0.1:1239`），并实测提取容器内真实 Swagger 契约（`MsgItem` 数组发文本/发图、`/ws/GetSyncMsg`、`/group/GetChatroomMemberDetail`、`/message/GetMsgBigImg`、`/user/GetProfile`）。
  - **适配器实现**：新增 `Platform.WECHAT_PADPRO`（`src/ggmate/core/events.py`）、`WeChatPadProAdapterConfig` 与环境变量覆盖（`src/ggmate/config.py`、`config.example.yaml`、`.env.example`）、`WeChatPadProAdapter`（`src/ggmate/adapters/wechat_padpro.py`）、`src/ggmate/main.py` 接线与 `scripts/wechat_padpro_login.py` 运维扫码助手。完整支持私聊 + 群聊、`@` 提及与 `msg_type=49` 引用回复解析、LRU 去重 + 过期积压消息过滤、群成员昵称 TTL 缓存、入站大图下载、出站 Base64/URL 图片发送（`SendImageNewMessage` 自动降级 `SendImageMessage`）、超长文本分段、随机间隔节流与 WS 指数退避重连。
  - **质量审查与修复**：修复 `zzh` 本机代理环境可能拦截 `127.0.0.1` 的问题（`httpx.AsyncClient(..., trust_env=False)`）、群成员缓存改为 30 分钟 TTL 且仅成功时写入避免新群友/瞬断永久漏查、补齐 `SendTextMessage` 业务非 200 状态告警日志。
  - **验证**：新增 `tests/test_wechat_padpro.py`（8 条用例覆盖全部核心路径），全量 `pytest` **125 passed**、`ruff` 0 告警。
- **企业微信自建应用适配器（WeCom）接入（2027-01-02）**：
  - **背景**：免费开源 `wechatpadpro/wechatpadpro:latest`（内置 2025-08 旧协议 `vios18.61-861`）实测扫码被微信官方拦截「应用版本过低」，已彻底清理 `zzh` 上对应容器与数据卷，保留代码备用，并转向官方合规、零封号风险的企业微信自建应用路线（开启微信插件即可在个人微信内直接对话）。
  - **适配器实现**：新增 `Platform.WECOM`（`src/ggmate/core/events.py`）、`WeComAdapterConfig` 与 `.env` 环境变量覆盖（`src/ggmate/config.py`、`config.example.yaml`、`.env.example`）、`WeComCrypto` + `WeComAdapter`（`src/ggmate/adapters/wecom.py`）及 `src/ggmate/main.py` 接线。基于 `cryptography` 零新增依赖实现 SHA1 验签与 AES-256-CBC（32 字节 PKCS#7）加解密、GET URL 验证、POST 解密后立即返回 `200 success` 并后台异步派发防 5 秒超时、LRU `MsgId` 去重与过期过滤、入站图片 `/cgi-bin/media/get` 下载、出站 UTF-8 字节安全切片（≤ 1900 字节）、图片 `/cgi-bin/media/upload` 上传发送、`access_token` 缓存与 `40001/40014/42001` 自动刷新重试，以及固定出口 HTTPS 代理（`X-Proxy-Token` + 自定义自签 CA 证书 + `trust_env=False`）。
  - **验证**：新增 `tests/test_wecom.py`（6 条用例覆盖加解密/验签/CorpID 校验、UTF-8 字节切片、GET 验证与 POST 异步派发去重、事件/过期过滤、Token 过期重试与代理头、入站图片拉取），全量 `pytest` **131 passed**、`ruff` 0 告警。

---

## 4. 平台接入进度与下一步

### 4.1 两条腿并行接入 QQ

| 方案 | 当前状态 | 进展 / 待办 |
| :--- | :--- | :--- |
| **路线 B：QQ 官方机器人（`q.qq.com` / 纳西妲）** | **已上线实测通过** | 已以 `mode: ws` 直连腾讯 WebSocket 网关（无需公网 Webhook / IP 白名单），实测 `/ping` 与 MiniMax-M3.1-Flash 真实对话均秒回 `200 OK`，并已将管理员 QQ OpenID 加入 `guard.owner_ids` |
| **路线 A：QQ 非官方（OneBot v11 + LLBot 8.3.2）** | **已上线实测通过** | LuckyLillia 审核通过并写入 `AUTH_TOKEN`，`ggmate-llbot` 扫码登录成功，反向 WebSocket（`ws://192.168.31.174:8020/ws/onebot`）实测 `/ping` → 引用回复 `pong` 通过，与官方机器人双通道并行在线 |
| **路线 C：个人微信（WeChatPadPro iPad 协议）** | **已搁置（旧免费镜像协议淘汰）** | 免费镜像 `vios18.61-861` 扫码被微信官方拦截「版本过低」，已清理 `zzh` 容器，代码保留备用 |
| **路线 D：企业微信自建应用（WeCom）** | **代码已完成，待配回调与凭证** | `WeComAdapter` 已完成并支持复用阿里云 `:18443` 固定出口代理与 `dkh.net.cn` 公网回调；在企微后台新建自建应用并填入凭证即可在个人微信内通过微信插件对话 |

### 4.2 后续待办

1. **推送代码并同步攻略图库到 `zzh`**：`git push` 触发自动部署后，将 `data/kb_images/` 传到 `zzh:/opt/ggmate/data/kb_images/` 并执行 `.venv/bin/python scripts/ingest_images.py` 完成 106 张攻略图入库。
2. **QQ 端实测图文问答与群聊主动闲聊**：在 QQ 实测 `#img 冰神`、`#img 飞霄`、自然语言问配队自动附带一图流、`#kb list` / `#kb imgs` / `#kb addimg`，并在 `zzh` 配置 `router.proactive_chat`（或群内发 `#chat on`）实测 LLBot 主动闲聊互动。
3. **可选定期更新**：后续游戏大版本更新时，运行 `fetch_*.py` + `ingest_kb.py` / `ingest_images.py` 即可增量同步新增/变更文档与攻略图；如需自动同步也可接入定时任务。
4. **可选语音能力**：接入本机 `dg-asr`（`:8090`）/ `dg-tts`（`:8091`）支持语音消息。
