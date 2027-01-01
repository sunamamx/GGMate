"""Built-in system commands: /ping, /help, /status, /plugins."""

from __future__ import annotations

from ggmate import __version__
from ggmate.core.events import MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command


class SystemPlugin(BasePlugin):
    name = "system"
    version = "1.0.0"
    description = "Core system commands (/ping, /help, /status, /plugins)"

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
            lines.append(f"  /{cmd.name}{flag_str} - {cmd.help or 'No description'}")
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
