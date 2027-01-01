"""HoYoverse Daily Check-in Plugin (Genshin Impact & Honkai: Star Rail).

Security & compliance:
- /bind is strictly private_only=True so user cookies are never exposed in group chats.
- Cookies are encrypted at rest via AccountStore (Fernet).
- Handles AlreadyClaimed, InvalidCookies, and GeetestError cleanly without any CAPTCHA bypass.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from ggmate.core.events import MessageEvent, ToolContext
from ggmate.core.plugin_sdk import BasePlugin, command, tool
from ggmate.core.storage import AccountRecord, AccountStore


class CheckinInput(BaseModel):
    game: Literal["genshin", "hsr", "all"] = Field(
        default="all", description="Game to check in: 'genshin', 'hsr', or 'all'"
    )


@dataclass(slots=True)
class CheckinResult:
    game: str
    uid: str
    status: Literal["claimed", "already_claimed", "invalid_cookies", "geetest_required", "error"]
    message: str
    reward: str = ""
    streak: int = 0


async def default_genshin_checkin_executor(record: AccountRecord) -> CheckinResult:
    """Execute HoYoverse daily check-in via genshin.py (MIT)."""
    if not record.cookie:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="invalid_cookies",
            message="No cookie bound for this account.",
        )

    try:
        import genshin
    except ImportError:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="error",
            message="genshin.py is not installed. Run: pip install 'ggmate[hoyo]'",
        )

    gs_region = genshin.Region.OVERSEAS if record.region == "os" else genshin.Region.CHINESE
    gs_game = genshin.Game.STARRAIL if record.game == "hsr" else genshin.Game.GENSHIN
    client = genshin.Client(cookies=record.cookie, region=gs_region)
    try:
        reward = await client.claim_daily_reward(game=gs_game)
        reward_str = f"{reward.name} x{reward.amount}" if reward else "Daily reward"
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="claimed",
            message=f"Check-in succeeded! Reward: {reward_str}",
            reward=reward_str,
        )
    except genshin.AlreadyClaimed:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="already_claimed",
            message="Already checked in today.",
        )
    except genshin.InvalidCookies:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="invalid_cookies",
            message="Cookie expired or invalid. Please re-bind in private chat.",
        )
    except genshin.GeetestError:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="geetest_required",
            message="HoYoverse requested manual verification (Geetest). Please check in manually today.",
        )
    except Exception as exc:
        return CheckinResult(
            game=record.game,
            uid=record.uid,
            status="error",
            message=f"Check-in failed: {exc}",
        )


def _compute_next_streak(record: AccountRecord, today_str: str) -> int:
    if record.last_checkin_date == today_str:
        return max(1, record.checkin_streak)
    try:
        yesterday = (datetime.strptime(today_str, "%Y-%m-%d") - timedelta(days=1)).strftime(
            "%Y-%m-%d"
        )
    except ValueError:
        yesterday = ""
    if record.last_checkin_date == yesterday:
        return record.checkin_streak + 1
    return 1


class HoyoCheckinPlugin(BasePlugin):
    name = "hoyo_checkin"
    version = "1.0.0"
    description = "Genshin Impact & Honkai: Star Rail account binding and manual/auto daily check-in"

    def __init__(self, registry: Any = None, *, executor: Any = None) -> None:
        super().__init__(registry)
        self._executor = executor or default_genshin_checkin_executor

    def _get_account_store(self) -> AccountStore:
        if not self.registry or "account_store" not in self.registry.services:
            raise RuntimeError("AccountStore is not available in PluginRegistry.services")
        return self.registry.services["account_store"]

    async def execute_for_record(
        self, record: AccountRecord, *, today: str | None = None
    ) -> CheckinResult:
        today_str = today or datetime.now(UTC).strftime("%Y-%m-%d")
        res: CheckinResult = await self._executor(record)
        if res.status in {"claimed", "already_claimed"}:
            next_streak = _compute_next_streak(record, today_str)
            res.streak = next_streak
            store = self._get_account_store()
            await store.update_checkin_status(
                platform=record.platform,
                user_id=record.user_id,
                game=record.game,
                checkin_date=today_str,
                streak=next_streak,
            )
        return res

    async def run_batch_checkin(
        self, *, today: str | None = None
    ) -> list[tuple[AccountRecord, CheckinResult]]:
        """Batch runner invoked by Part 6's daily APScheduler cron job."""
        store = self._get_account_store()
        accounts = await store.list_auto_checkin_accounts()
        results: list[tuple[AccountRecord, CheckinResult]] = []
        for rec in accounts:
            res = await self.execute_for_record(rec, today=today)
            results.append((rec, res))
        return results

    @command(
        "bind",
        private_only=True,
        help="Bind Genshin/HSR UID and cookie (private chat only): #bind <genshin|hsr> <uid> <cookie>",
    )
    async def cmd_bind(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        parts = args.split(maxsplit=2)
        if len(parts) < 3:
            return "Usage (private chat only): #bind <genshin|hsr> <uid> <cookie>"
        game = parts[0].lower()
        uid = parts[1].strip()
        cookie = parts[2].strip()
        if game not in {"genshin", "hsr"}:
            return "Game must be 'genshin' or 'hsr'."
        if not uid.isdigit():
            return "UID must contain digits only."

        store = self._get_account_store()
        rec = await store.bind_account(
            platform=ctx.platform.value,
            user_id=ctx.user_id,
            game=game,
            uid=uid,
            cookie=cookie,
            channel_id=ctx.channel_id,
            chat_type=ctx.chat_type.value,
            auto_checkin=True,
        )
        return (
            f"Bound {rec.game.upper()} UID {rec.uid} (region: {rec.region}). "
            "Cookie encrypted and saved; daily auto check-in is enabled."
        )

    @command(
        "unbind",
        private_only=True,
        help="Unbind Genshin/HSR account (private chat only): #unbind <genshin|hsr>",
    )
    async def cmd_unbind(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        game = args.strip().lower()
        if game not in {"genshin", "hsr"}:
            return "Usage: #unbind <genshin|hsr>"
        store = self._get_account_store()
        removed = await store.unbind_account(
            platform=ctx.platform.value, user_id=ctx.user_id, game=game
        )
        return f"Unbound {game.upper()} account." if removed else f"No bound {game.upper()} account found."

    @command(
        "checkin",
        aliases=("sign",),
        help="Run Genshin/HSR daily check-in: #checkin [genshin|hsr|all]",
    )
    async def cmd_checkin(self, event: MessageEvent, args: str, ctx: ToolContext) -> str:
        raw_game = args.strip().lower() or "all"
        if raw_game not in {"genshin", "hsr", "all"}:
            return "Usage: #checkin [genshin|hsr|all]"
        outcome = await self.tool_run_checkin(CheckinInput(game=raw_game), ctx=ctx)  # type: ignore[arg-type]
        if "error" in outcome:
            return outcome["error"]
        lines = []
        for item in outcome["results"]:
            streak_part = f" (Streak: {item['streak']}d)" if item["streak"] else ""
            lines.append(
                f"[{item['game'].upper()} {item['uid']}] {item['status']}: {item['message']}{streak_part}"
            )
        return "\n".join(lines)

    @tool(
        name="run_checkin",
        description="Run HoYoverse daily check-in for the calling user's bound Genshin Impact and/or HSR accounts.",
        args_schema=CheckinInput,
    )
    async def tool_run_checkin(
        self, args: CheckinInput, ctx: ToolContext
    ) -> dict[str, Any]:
        store = self._get_account_store()
        if args.game == "all":
            records = await store.get_user_accounts(
                platform=ctx.platform.value, user_id=ctx.user_id
            )
        else:
            rec = await store.get_account(
                platform=ctx.platform.value, user_id=ctx.user_id, game=args.game
            )
            records = [rec] if rec else []

        if not records:
            return {
                "error": "No bound accounts found. Please send '#bind <genshin|hsr> <uid> <cookie>' in private chat first."
            }

        results = []
        for rec in records:
            res = await self.execute_for_record(rec)
            results.append(
                {
                    "game": res.game,
                    "uid": res.uid,
                    "status": res.status,
                    "message": res.message,
                    "reward": res.reward,
                    "streak": res.streak,
                }
            )
        return {"results": results}
