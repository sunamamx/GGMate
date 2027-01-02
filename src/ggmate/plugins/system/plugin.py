"""Built-in system commands: #ping, #help, #status, #plugins."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ggmate import __version__
from ggmate.core.events import ChatType, MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command

if TYPE_CHECKING:
    from ggmate.agent.memory import MemoryManager
    from ggmate.core.group_chat import GroupChatManager


class SystemPlugin(BasePlugin):
    name = "system"
    version = "1.0.0"
    description = "Core system commands (#ping, #help, #status, #plugins)"

    @command("ping", help="Check if the bot is alive")
    async def cmd_ping(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        return "pong"

    @command("help", aliases=("menu", "h"), help="List available commands")
    async def cmd_help(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        if self.registry is None:
            return "No commands registered."
        lines = [f"GGMate v{__version__} Commands:"]
        for cmd in self.registry.commands:
            if cmd.owner_only and not ctx.is_owner:
                continue
            flags = []
            if cmd.private_only:
                flags.append("private")
            if cmd.owner_only:
                flags.append("owner")
            flag_str = f" [{', '.join(flags)}]" if flags else ""
            lines.append(f"  #{cmd.name}{flag_str} - {cmd.help or 'No description'}")
        return "\n".join(lines)

    @command("status", help="Show bot status summary")
    async def cmd_status(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        plugin_count = len(self.registry.plugins) if self.registry else 0
        tool_count = len(self.registry.tools) if self.registry else 0
        cmd_count = len(self.registry.commands) if self.registry else 0
        return (
            f"GGMate v{__version__} | "
            f"Plugins: {plugin_count} | Commands: {cmd_count} | AI Tools: {tool_count}"
        )

    @command("plugins", help="List loaded plugins")
    async def cmd_plugins(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        if not self.registry or not self.registry.plugins:
            return "No plugins loaded."
        lines = ["Loaded plugins:"]
        for p in self.registry.plugins.values():
            lines.append(f"  - {p.name} (v{p.version}): {p.description}")
        return "\n".join(lines)


class SessionResetPlugin(BasePlugin):
    """User-facing /new command that starts a fresh conversation context."""

    name = "session_reset"
    version = "1.0.0"
    description = "Start a fresh conversation context (/new)"

    def __init__(
        self,
        *,
        memory: MemoryManager,
        group_chat: GroupChatManager | None = None,
    ) -> None:
        self.memory = memory
        self.group_chat = group_chat

    @command(
        "new",
        aliases=("reset",),
        help="Start a fresh conversation context (clear chat history): /new",
    )
    async def cmd_new(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        del args, ctx
        await self.memory.clear_context(
            platform=event.platform.value,
            chat_type=event.chat_type.value,
            channel_id=event.channel_id,
            user_id=event.user_id,
        )
        if (
            self.group_chat is not None
            and event.chat_type in (ChatType.GROUP, ChatType.GUILD_CHANNEL)
            and self.group_chat.config.ambient_window_size > 0
        ):
            await self.group_chat.clear_ambient(event.platform.value, event.channel_id)
            return "已开启新对话，本群之前的聊天上下文已清空。"
        return "已开启新对话，之前的聊天上下文已清空。"
