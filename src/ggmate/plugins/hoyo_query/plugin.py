"""HoYoverse Query Plugin (Genshin Impact & Honkai: Star Rail).

Strictly Apache-2.0 compatible:
- Genshin public showcase: direct httpx client for Enka.Network JSON API (no GPL enka.py)
- HSR public showcase: mihomo (MIT) or direct httpx Mihomo JSON API fallback
- Cookie-bound real-time notes: genshin.py (MIT) with automatic CN/OS region detection
"""

from __future__ import annotations

import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from ggmate.core.events import MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command, tool
from ggmate.core.storage import AccountStore, detect_region_from_uid

# Lightweight local ID -> name map for common Genshin characters (extensible via Enka characters.json)
DEFAULT_GENSHIN_CHARACTER_MAP: dict[str, str] = {
    "10000002": "Kamisato Ayaka / 神里绫华",
    "10000030": "Zhongli / 钟离",
    "10000046": "Hu Tao / 胡桃",
    "10000052": "Raiden Shogun / 雷电将军",
    "10000073": "Nahida / 纳西妲",
    "10000087": "Neuvillette / 那维莱特",
    "10000089": "Furina / 芙宁娜",
    "10000096": "Arlecchino / 阿蕾奇诺",
    "10000106": "Mavuika / 玛薇卡",
}


class PlayerPanelInput(BaseModel):
    uid: str = Field(description="Player UID (9-digit Genshin or HSR UID)")
    game: Literal["genshin", "hsr"] = Field(default="genshin", description="Target game")


class RealtimeNoteInput(BaseModel):
    game: Literal["genshin", "hsr"] = Field(default="genshin", description="Target game")


class EnkaGenshinClient:
    """Lightweight Apache-2.0 httpx client for Enka.Network Genshin UID showcase."""

    def __init__(
        self,
        base_url: str = "https://enka.network",
        cache_ttl: int = 180,
        character_map: dict[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_ttl = cache_ttl
        self.character_map = {**DEFAULT_GENSHIN_CHARACTER_MAP, **(character_map or {})}
        self._http = http_client
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    async def fetch_uid(self, uid: str) -> dict[str, Any]:
        now = time.monotonic()
        cached = self._cache.get(uid)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1]

        url = f"{self.base_url}/api/uid/{uid}"
        headers = {"User-Agent": "GGMate-v3/3.0 (Apache-2.0)"}
        if self._http is not None:
            resp = await self._http.get(url, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, headers=headers)

        resp.raise_for_status()
        data = resp.json()
        ttl = int(data.get("ttl", self.cache_ttl))
        self._cache[uid] = (now + max(0, ttl - self.cache_ttl), data)
        return data

    def parse_showcase(self, uid: str, data: dict[str, Any]) -> dict[str, Any]:
        player = data.get("playerInfo", {})
        avatars: list[dict[str, Any]] = []
        for av in data.get("avatarInfoList", []):
            avatar_id = str(av.get("avatarId", ""))
            name = self.character_map.get(avatar_id, f"Character#{avatar_id}")
            fight = av.get("fightPropMap", {})
            prop_map = av.get("propMap", {})
            level = int(prop_map.get("4001", {}).get("val", 0) or 0)
            avatars.append(
                {
                    "id": avatar_id,
                    "name": name,
                    "level": level,
                    "hp": round(float(fight.get("2000", 0.0)), 1),
                    "atk": round(float(fight.get("2001", 0.0)), 1),
                    "def": round(float(fight.get("2002", 0.0)), 1),
                    "crit_rate": round(float(fight.get("20", 0.0)) * 100, 1),
                    "crit_dmg": round(float(fight.get("22", 0.0)) * 100, 1),
                    "em": round(float(fight.get("28", 0.0)), 1),
                    "er": round(float(fight.get("23", 1.0)) * 100, 1),
                }
            )
        return {
            "game": "genshin",
            "uid": uid,
            "nickname": player.get("nickname", "Unknown"),
            "level": player.get("level", 0),
            "world_level": player.get("worldLevel", 0),
            "signature": player.get("signature", ""),
            "abyss": f"{player.get('towerFloorIndex', '-')}-{player.get('towerLevelIndex', '-')}",
            "characters": avatars,
        }


class MihomoHSRClient:
    """HSR public UID showcase client using mihomo API (MIT compatible)."""

    def __init__(
        self,
        base_url: str = "https://api.mihomo.me",
        cache_ttl: int = 180,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cache_ttl = cache_ttl
        self._http = http_client
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    async def fetch_uid(self, uid: str, lang: str = "cn") -> dict[str, Any]:
        now = time.monotonic()
        cached = self._cache.get(uid)
        if cached and (now - cached[0]) < self.cache_ttl:
            return cached[1]

        url = f"{self.base_url}/sr_info_parsed/{uid}"
        headers = {"User-Agent": "GGMate-v3/3.0 (Apache-2.0)"}
        if self._http is not None:
            resp = await self._http.get(url, params={"lang": lang}, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(url, params={"lang": lang}, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        self._cache[uid] = (now, data)
        return data

    def parse_showcase(self, uid: str, data: dict[str, Any]) -> dict[str, Any]:
        player = data.get("player", {})
        chars: list[dict[str, Any]] = []
        for ch in data.get("characters", []):
            attrs = {a.get("field"): a.get("value", 0) for a in ch.get("attributes", [])}
            chars.append(
                {
                    "id": str(ch.get("id", "")),
                    "name": ch.get("name", "Unknown"),
                    "level": ch.get("level", 0),
                    "hp": round(float(attrs.get("hp", 0)), 1),
                    "atk": round(float(attrs.get("atk", 0)), 1),
                    "def": round(float(attrs.get("def", 0)), 1),
                    "spd": round(float(attrs.get("spd", 0)), 1),
                    "crit_rate": round(float(attrs.get("crit_rate", 0)) * 100, 1),
                    "crit_dmg": round(float(attrs.get("crit_dmg", 0)) * 100, 1),
                }
            )
        return {
            "game": "hsr",
            "uid": uid,
            "nickname": player.get("nickname", "Unknown"),
            "level": player.get("level", 0),
            "signature": player.get("signature", ""),
            "characters": chars,
        }


async def default_genshin_note_fetcher(
    uid: str, cookie: str, game: str, region: str
) -> dict[str, Any]:
    """Fetch real-time Resin / Trailblaze Power via genshin.py (MIT)."""
    try:
        import genshin
    except ImportError as exc:
        raise RuntimeError(
            "genshin.py is not installed. Run: pip install 'ggmate[hoyo]'"
        ) from exc

    gs_region = genshin.Region.OVERSEAS if region == "os" else genshin.Region.CHINESE
    client = genshin.Client(cookies=cookie, region=gs_region)
    if game == "hsr":
        note = await client.get_starrail_notes(int(uid))
        return {
            "game": "hsr",
            "uid": uid,
            "stamina": note.current_stamina,
            "max_stamina": note.max_stamina,
            "stamina_recovery_seconds": note.stamina_recover_time.total_seconds(),
            "daily_training": f"{note.current_train_score}/{note.max_train_score}",
        }
    note = await client.get_genshin_notes(int(uid))
    return {
        "game": "genshin",
        "uid": uid,
        "resin": note.current_resin,
        "max_resin": note.max_resin,
        "resin_recovery_seconds": note.remaining_resin_recovery_time.total_seconds(),
        "completed_commissions": f"{note.completed_commissions}/{note.max_commissions}",
    }


def _format_panel_summary(panel: dict[str, Any]) -> str:
    game_label = "Genshin Impact" if panel["game"] == "genshin" else "Honkai: Star Rail"
    lines = [
        f"[{game_label}] {panel['nickname']} (UID: {panel['uid']}, Lv.{panel['level']})"
    ]
    if panel.get("abyss"):
        lines.append(f"Spiral Abyss: {panel['abyss']}")
    chars = panel.get("characters", [])
    if not chars:
        lines.append("Showcase characters: none visible (enable public showcase in-game).")
    else:
        lines.append("Showcase characters:")
        for ch in chars[:6]:
            lines.append(
                f"  - {ch['name']} Lv.{ch['level']} | ATK {ch['atk']} | "
                f"CR {ch['crit_rate']}% / CD {ch['crit_dmg']}%"
            )
    return "\n".join(lines)


class HoyoQueryPlugin(BasePlugin):
    name = "hoyo_query"
    version = "1.0.0"
    description = "Genshin Impact & Honkai: Star Rail UID showcase and real-time notes lookup"

    def __init__(
        self,
        registry: Any = None,
        *,
        enka_client: EnkaGenshinClient | None = None,
        mihomo_client: MihomoHSRClient | None = None,
        note_fetcher: Any = None,
    ) -> None:
        super().__init__(registry)
        self._enka = enka_client
        self._mihomo = mihomo_client
        self._note_fetcher = note_fetcher or default_genshin_note_fetcher

    def _get_enka(self) -> EnkaGenshinClient:
        if self._enka is None:
            cfg = {}
            if self.registry and "settings" in self.registry.services:
                cfg = self.registry.services["settings"].plugins.hoyo_query
            self._enka = EnkaGenshinClient(
                base_url=cfg.get("enka_base_url", "https://enka.network"),
                cache_ttl=int(cfg.get("cache_ttl_seconds", 180)),
            )
        return self._enka

    def _get_mihomo(self) -> MihomoHSRClient:
        if self._mihomo is None:
            self._mihomo = MihomoHSRClient()
        return self._mihomo

    def _get_account_store(self) -> AccountStore | None:
        if self.registry:
            return self.registry.services.get("account_store")
        return None

    async def fetch_panel(self, uid: str, game: str = "genshin") -> dict[str, Any]:
        if game == "hsr":
            client = self._get_mihomo()
            raw = await client.fetch_uid(uid)
            return client.parse_showcase(uid, raw)
        client = self._get_enka()
        raw = await client.fetch_uid(uid)
        return client.parse_showcase(uid, raw)

    @command("uid", aliases=("panel",), help="Query Genshin/HSR UID panel: /uid <uid> [genshin|hsr]")
    async def cmd_uid(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        parts = args.split()
        if not parts:
            return "Usage: /uid <UID> [genshin|hsr]"
        uid = parts[0].strip()
        game = parts[1].lower() if len(parts) > 1 and parts[1].lower() in {"genshin", "hsr"} else "genshin"
        if not uid.isdigit():
            return f"Invalid UID '{uid}': must contain digits only."
        try:
            panel = await self.fetch_panel(uid, game)
        except Exception as exc:
            return f"Failed to query {game} UID {uid}: {exc}"
        return _format_panel_summary(panel)

    @command("note", aliases=("resin", "stamina"), help="Query real-time resin/stamina (requires /bind): /note [genshin|hsr]")
    async def cmd_note(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        game = args.strip().lower() if args.strip().lower() in {"genshin", "hsr"} else "genshin"
        result = await self.tool_query_realtime_note(RealtimeNoteInput(game=game), ctx=ctx)
        if "error" in result:
            return result["error"]
        if game == "hsr":
            return (
                f"[HSR Note] UID {result['uid']} | "
                f"Trailblaze Power: {result['stamina']}/{result['max_stamina']} | "
                f"Daily Training: {result.get('daily_training', '-')}"
            )
        return (
            f"[Genshin Note] UID {result['uid']} | "
            f"Resin: {result['resin']}/{result['max_resin']} | "
            f"Commissions: {result.get('completed_commissions', '-')}"
        )

    @tool(
        name="query_player_panel",
        description="Query public Genshin Impact or Honkai: Star Rail player profile and character stats by UID.",
        args_schema=PlayerPanelInput,
    )
    async def tool_query_player_panel(
        self, args: PlayerPanelInput, ctx: ToolContext
    ) -> dict[str, Any]:
        return await self.fetch_panel(args.uid, args.game)

    @tool(
        name="query_realtime_note",
        description="Query the calling user's real-time Genshin Resin or HSR Trailblaze Power using their bound account.",
        args_schema=RealtimeNoteInput,
    )
    async def tool_query_realtime_note(
        self, args: RealtimeNoteInput, ctx: ToolContext
    ) -> dict[str, Any]:
        store = self._get_account_store()
        if store is None:
            return {"error": "AccountStore is not configured."}
        record = await store.get_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=args.game,
        )
        if record is None or not record.cookie:
            return {
                "error": f"No bound {args.game} cookie found. Send '/bind {args.game} <uid> <cookie>' in private chat first."
            }
        region = record.region or detect_region_from_uid(record.uid)
        return await self._note_fetcher(record.uid, record.cookie, args.game, region)
