"""Plugin SDK: BasePlugin, @command, @tool, ToolContext injection, and PluginRegistry."""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from ggmate.core.events import OutboundMessage, ToolContext

CommandHandler = Callable[..., Awaitable[str | OutboundMessage | None]]
ToolHandler = Callable[..., Awaitable[Any]]


@dataclass(slots=True)
class CommandSpec:
    name: str
    pattern: re.Pattern[str]
    aliases: tuple[str, ...] = ()
    owner_only: bool = False
    private_only: bool = False
    help: str = ""
    handler: CommandHandler | None = None
    plugin_name: str = ""


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: ToolHandler
    plugin_name: str = ""

    def json_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
            },
        }


def command(
    pattern: str,
    *,
    aliases: tuple[str, ...] | list[str] = (),
    suffix: tuple[str, ...] | list[str] = (),
    owner_only: bool = False,
    private_only: bool = False,
    help: str = "",
) -> Callable[[CommandHandler], CommandHandler]:
    """Register a fast-path command handler on a BasePlugin method.

    `suffix` enables natural CJK trailing forms such as '#火神面板' for the
    '面板' command, where the character name precedes the command word.
    """
    alias_tuple = tuple(aliases)
    # Sort longer names first so e.g. '面板列表' matches before '面板'
    all_names = sorted([pattern, *alias_tuple], key=len, reverse=True)
    # CJK-ending commands allow optional whitespace before args (e.g. '#面板104724563', '#面板钟离').
    # ASCII-ending commands require whitespace or a digit boundary (e.g. '#uid104724563', not '#helper').
    cjk_names = [re.escape(n) for n in all_names if n and ord(n[-1]) > 0x7F]
    ascii_names = [re.escape(n) for n in all_names if n and ord(n[-1]) <= 0x7F]
    branches: list[str] = []
    if cjk_names:
        branches.append(rf"(?:{'|'.join(cjk_names)})\s*")
    if ascii_names:
        branches.append(rf"(?:{'|'.join(ascii_names)})(?:\s+|(?=\d)|$)")
    alternatives: list[str] = []
    if branches:
        alternatives.append(rf"(?:{'|'.join(branches)})(.*)")
    suffix_tuple = tuple(dict.fromkeys(suffix))
    if suffix_tuple:
        suffix_alt = "|".join(
            re.escape(s) for s in sorted(suffix_tuple, key=len, reverse=True)
        )
        alternatives.append(
            rf"(?P<target>[^\s#]{{1,20}}?)\s*(?:{suffix_alt})(?:\s+(?P<rest>.*))?"
        )
    compiled = re.compile(rf"^(?:{'|'.join(alternatives)})$", re.IGNORECASE | re.DOTALL)

    def decorator(fn: CommandHandler) -> CommandHandler:
        fn._ggmate_command = CommandSpec(  # type: ignore[attr-defined]
            name=pattern,
            pattern=compiled,
            aliases=alias_tuple,
            owner_only=owner_only,
            private_only=private_only,
            help=help,
        )
        return fn

    return decorator


def tool(
    *,
    name: str,
    description: str,
    args_schema: type[BaseModel],
) -> Callable[[ToolHandler], ToolHandler]:
    """Register an autonomous LLM tool on a BasePlugin method."""

    def decorator(fn: ToolHandler) -> ToolHandler:
        fn._ggmate_tool = {  # type: ignore[attr-defined]
            "name": name,
            "description": description,
            "args_schema": args_schema,
        }
        return fn

    return decorator


class BasePlugin:
    """Base class for all GGMate plugins."""

    name: str = "unnamed"
    version: str = "1.0.0"
    description: str = ""
    enabled: bool = True

    def __init__(self, registry: PluginRegistry | None = None) -> None:
        self.registry = registry

    def on_load(self, registry: PluginRegistry) -> None:
        self.registry = registry

    def collect_commands(self) -> list[CommandSpec]:
        specs: list[CommandSpec] = []
        for attr_name in dir(self):
            if attr_name.startswith("__"):
                continue
            attr = getattr(self, attr_name)
            spec: CommandSpec | None = getattr(attr, "_ggmate_command", None)
            if spec is not None:
                specs.append(
                    CommandSpec(
                        name=spec.name,
                        pattern=spec.pattern,
                        aliases=spec.aliases,
                        owner_only=spec.owner_only,
                        private_only=spec.private_only,
                        help=spec.help,
                        handler=attr,
                        plugin_name=self.name,
                    )
                )
        return specs

    def collect_tools(self) -> list[ToolSpec]:
        specs: list[ToolSpec] = []
        for attr_name in dir(self):
            if attr_name.startswith("__"):
                continue
            attr = getattr(self, attr_name)
            meta: dict[str, Any] | None = getattr(attr, "_ggmate_tool", None)
            if meta is not None:
                specs.append(
                    ToolSpec(
                        name=meta["name"],
                        description=meta["description"],
                        args_schema=meta["args_schema"],
                        handler=attr,
                        plugin_name=self.name,
                    )
                )
        return specs


@dataclass
class PluginRegistry:
    """Central registry for plugins, fast-path commands, and autonomous @tool definitions."""

    services: dict[str, Any] = field(default_factory=dict)
    plugins: dict[str, BasePlugin] = field(default_factory=dict)
    commands: list[CommandSpec] = field(default_factory=list)
    tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, plugin: BasePlugin) -> None:
        if not plugin.enabled:
            return
        plugin.on_load(self)
        self.plugins[plugin.name] = plugin
        for cmd in plugin.collect_commands():
            self.commands.append(cmd)
        for t in plugin.collect_tools():
            self.tools[t.name] = t

    def register_tool(self, spec: ToolSpec) -> None:
        """Register a standalone ToolSpec (e.g., RAG kb_search or scheduler set_reminder)."""
        self.tools[spec.name] = spec

    def register_command(self, spec: CommandSpec) -> None:
        """Register a standalone CommandSpec."""
        self.commands.append(spec)

    def get_tools(self) -> list[ToolSpec]:
        return list(self.tools.values())

    def get_tool(self, name: str) -> ToolSpec | None:
        return self.tools.get(name)

    async def execute_tool(
        self, name: str, raw_args: dict[str, Any], ctx: ToolContext
    ) -> Any:
        spec = self.tools.get(name)
        if spec is None:
            raise KeyError(f"Unknown tool: {name}")
        validated = spec.args_schema.model_validate(raw_args)
        sig = inspect.signature(spec.handler)
        if "ctx" in sig.parameters:
            return await spec.handler(validated, ctx=ctx)
        return await spec.handler(validated)

    def load_builtin_plugins(self, enabled_names: list[str] | None = None) -> None:
        """Discover and load built-in plugins filtered by enabled_names."""
        from ggmate.plugins.dps_calc.plugin import DPSCalcPlugin
        from ggmate.plugins.hoyo_checkin.plugin import HoyoCheckinPlugin
        from ggmate.plugins.hoyo_query.plugin import HoyoQueryPlugin
        from ggmate.plugins.system.plugin import SystemPlugin

        builtin_classes: list[type[BasePlugin]] = [
            SystemPlugin,
            HoyoQueryPlugin,
            DPSCalcPlugin,
            HoyoCheckinPlugin,
        ]
        allowed = set(enabled_names) if enabled_names is not None else None
        for cls in builtin_classes:
            if allowed is not None and cls.name not in allowed:
                continue
            self.register(cls(registry=self))
