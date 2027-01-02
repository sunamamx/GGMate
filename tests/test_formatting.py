"""Tests for Markdown-to-plain-text cleaning in agent replies and memory."""

from __future__ import annotations

import pytest

from ggmate.agent.formatting import markdown_to_plain_text
from ggmate.agent.graph import AutonomousAgent
from ggmate.agent.llm import BaseLLMClient, LLMResponse
from ggmate.agent.memory import MemoryManager
from ggmate.config import MemoryConfig
from ggmate.core.events import ChatType, MessageEvent, Platform, ToolContext
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.storage import AccountStore, Database


def test_markdown_headings_emphasis_and_lists() -> None:
    raw = (
        "### 雷神培养建议\n"
        "- **武器**：优先 *薙草之稻光* 或 `渔获`\n"
        "* __圣遗物__：绝缘四件套（~~旧方案~~）\n"
        "> 充能建议堆到 270% 左右\n"
        "参考 [攻略链接](https://example.com/guide)\n"
    )
    cleaned = markdown_to_plain_text(raw)
    assert cleaned == (
        "【雷神培养建议】\n"
        "• 武器：优先 薙草之稻光 或 渔获\n"
        "• 圣遗物：绝缘四件套（旧方案）\n"
        "充能建议堆到 270% 左右\n"
        "参考 攻略链接 (https://example.com/guide)"
    )


def test_markdown_tables_flattened_to_bullets() -> None:
    raw = (
        "## 面板对比\n"
        "| 属性 | 数值 |\n"
        "| --- | ---: |\n"
        "| **暴击率** | 72.5% |\n"
        "| 暴击伤害 | 150.2% |\n\n"
        "| 角色 | 推荐武器 | 毕业圣遗物 |\n"
        "| :--- | :---: | ---: |\n"
        "| 雷电将军 | 薙草之稻光 | 绝缘4 |\n"
        "| 班尼特 | 雾切之回光 | 宗室4 |\n"
    )
    cleaned = markdown_to_plain_text(raw)
    assert "|" not in cleaned
    assert "*" not in cleaned
    assert "【面板对比】" in cleaned
    assert "• 暴击率：72.5%" in cleaned
    assert "• 暴击伤害：150.2%" in cleaned
    assert "• 雷电将军：推荐武器 薙草之稻光，毕业圣遗物 绝缘4" in cleaned
    assert "• 班尼特：推荐武器 雾切之回光，毕业圣遗物 宗室4" in cleaned


def test_markdown_preserves_math_and_identifiers() -> None:
    raw = (
        "基础伤害 2 * 3 = 6，紧凑公式 2*3 + 4*5、100*20% + 50*10%、"
        "攻击*1.2 + 暴击*1.5，参数名 `foo__bar__baz` 和 foo__bar 保持不变。"
    )
    cleaned = markdown_to_plain_text(raw)
    assert "2 * 3 = 6" in cleaned
    assert "2*3 + 4*5" in cleaned
    assert "100*20% + 50*10%" in cleaned
    assert "攻击*1.2 + 暴击*1.5" in cleaned
    assert "foo__bar__baz" in cleaned
    assert "foo__bar" in cleaned
    assert "`" not in cleaned


def test_markdown_code_fence_and_hr() -> None:
    raw = "示例：\n```python\nx = 1 * 2\n```\n---\n结束"
    cleaned = markdown_to_plain_text(raw)
    assert "```" not in cleaned
    assert "---" not in cleaned
    assert "x = 1 * 2" in cleaned
    assert "结束" in cleaned


class _MarkdownLLM(BaseLLMClient):
    async def chat(self, messages, tools=None, *, temperature=None, max_tokens=None):
        return LLMResponse(
            content=(
                "### 简评\n"
                "| 指标 | 评价 |\n"
                "| --- | --- |\n"
                "| **暴击** | 达标 |\n"
            )
        )


@pytest.mark.asyncio
async def test_autonomous_agent_cleans_markdown_in_reply_and_memory(tmp_path) -> None:
    db = Database(f"sqlite+aiosqlite:///{tmp_path / 'fmt.db'}")
    await db.init_db()
    store = AccountStore(db, secret_key="test-secret")
    memory = MemoryManager.from_config(
        MemoryConfig(short_term_window=10, redis_url=""),
        db=db,
        account_store=store,
    )
    agent = AutonomousAgent(
        llm=_MarkdownLLM(),
        registry=PluginRegistry(),
        memory=memory,
    )
    event = MessageEvent(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="u100",
        user_id="u100",
        event_id="msg_1",
        raw_text="帮我看下暴击",
        clean_text="帮我看下暴击",
    )
    ctx = ToolContext(
        platform=Platform.ONEBOT_V11,
        chat_type=ChatType.PRIVATE,
        channel_id="u100",
        user_id="u100",
    )

    outbound = await agent.handle(event, ctx)
    assert outbound is not None
    assert "|" not in outbound.text
    assert "*" not in outbound.text
    assert "【简评】" in outbound.text
    assert "• 暴击：达标" in outbound.text

    history = await memory.short_term.get_history(("onebot_v11", "private", "u100", "u100"))
    assistant_msgs = [m["content"] for m in history if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert "|" not in assistant_msgs[0]
    assert "*" not in assistant_msgs[0]
    assert "【简评】" in assistant_msgs[0]

    await db.close()
