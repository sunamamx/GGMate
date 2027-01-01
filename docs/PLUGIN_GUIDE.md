# Plugin Development Guide

GGMate provides a lightweight, type-safe Plugin SDK (`ggmate.core.plugin_sdk`) that lets you expose both **fast-path `@command` handlers** (zero LLM cost) and **autonomous `@tool` handlers** (invoked by the LangGraph AI agent) from a single `BasePlugin` subclass.

---

## Core Concepts

| Concept | Purpose |
| --- | --- |
| `BasePlugin` | Base class for plugins; defines `name`, `version`, `description`, and lifecycle hook `on_load(registry)`. |
| `@command(...)` | Registers a prefix command (e.g. `/weather Tokyo`) matched directly by `HybridRouter`. |
| `@tool(...)` | Registers an OpenAI-compatible function tool validated by a Pydantic `BaseModel` schema. |
| `ToolContext` | Runtime-injected caller identity (`platform`, `chat_type`, `channel_id`, `user_id`, `bot_id`, `is_owner`). |
| `PluginRegistry` | Central registry holding plugins, commands, tools, and shared `services` (e.g., `account_store`, `scheduler`). |

---

## Security Rule: Always Use `ToolContext` for User Identity

Whenever a `@tool` reads or writes user-specific state (such as UID bindings, encrypted cookies, or reminders), **always** take `platform`, `chat_type`, `channel_id`, and `user_id` from `ctx: ToolContext`. Never trust an LLM-generated `user_id` argument.

For commands that handle sensitive secrets (such as `/bind`), set `private_only=True` so `HybridRouter` automatically rejects invocations in group chats.

---

## Example Plugin

```python
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

from ggmate.core.events import MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command, tool


class RollInput(BaseModel):
    sides: int = Field(default=20, ge=2, le=1000, description="Number of sides on the die")


class DicePlugin(BasePlugin):
    name = "dice"
    version = "1.0.0"
    description = "Roll tabletop dice via /roll or natural language"

    @command(
        "roll",
        aliases=("dice", "r"),
        help="Roll a die: /roll [sides]",
    )
    async def cmd_roll(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        sides = int(args.strip()) if args.strip().isdigit() else 20
        result = await self.tool_roll_dice(RollInput(sides=sides), ctx=ctx)
        return f"User {ctx.user_id} rolled a d{result['sides']}: {result['value']}"

    @tool(
        name="roll_dice",
        description="Roll a fair N-sided die for the calling user.",
        args_schema=RollInput,
    )
    async def tool_roll_dice(self, args: RollInput, ctx: ToolContext) -> dict[str, Any]:
        import random

        value = random.randint(1, args.sides)
        return {"user_id": ctx.user_id, "sides": args.sides, "value": value}
```

### Command Options

- `aliases=("...",)` — Alternative command names.
- `owner_only=True` — Restricts execution to users listed in `guard.owner_ids`.
- `private_only=True` — Restricts execution to `ChatType.PRIVATE`.
- `help="..."` — Displayed by `/help`.

### Accessing Shared Services

Services injected into `PluginRegistry.services` (such as `account_store` or `scheduler`) are accessible via `self.registry.services`:

```python
def on_load(self, registry: PluginRegistry) -> None:
    super().on_load(registry)
    self.store = registry.services.get("account_store")
```

### Registering Your Plugin

```python
registry.register(DicePlugin(registry=registry))
```

### Testing Your Plugin Offline

```python
import pytest
from ggmate.config import GuardConfig, RouterConfig
from ggmate.core.events import ChatType, MessageEvent, Platform, ToolContext
from ggmate.core.guard import Guard
from ggmate.core.plugin_sdk import PluginRegistry
from ggmate.core.router import HybridRouter


@pytest.mark.asyncio
async def test_dice_plugin() -> None:
    registry = PluginRegistry()
    registry.register(DicePlugin(registry=registry))
    router = HybridRouter(RouterConfig(), registry, Guard(GuardConfig()))

    event = MessageEvent(
        platform=Platform.MOCK_CLI,
        chat_type=ChatType.PRIVATE,
        channel_id="dm_1",
        user_id="tester",
        raw_text="/roll 6",
    )
    reply = await router.route(event)
    assert reply is not None
    assert "d6:" in reply.text
```
