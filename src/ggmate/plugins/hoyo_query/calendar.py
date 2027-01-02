"""Genshin Impact activity calendar data builder (official announcements + local rules)."""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from ggmate.plugins.hoyo_query.metadata import GameMetadataStore, get_metadata_store

logger = logging.getLogger(__name__)

CN_TZ = timezone(timedelta(hours=8))
ANN_LIST_URL = (
    "https://hk4e-api.mihoyo.com/common/hk4e_cn/announcement/api/getAnnList"
    "?game=hk4e&game_biz=hk4e_cn&lang=zh-cn&bundle_id=hk4e_cn&platform=pc&region=cn_gf01&level=55&uid=100000000"
)
ANN_CONTENT_URL = (
    "https://hk4e-api.mihoyo.com/common/hk4e_cn/announcement/api/getAnnContent"
    "?game=hk4e&game_biz=hk4e_cn&lang=zh-cn&bundle_id=hk4e_cn&platform=pc&region=cn_gf01&level=55&uid=100000000"
)
WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
# Labels in announcement bodies that precede the real event/wish period (not the post display window).
_PERIOD_LABELS: dict[str, tuple[str, ...]] = {
    "gacha": ("祈愿时间",),
    "event": ("整体活动时间", "活动时间", "获取奖励时限"),
}
_PERIOD_TOKEN_RE = re.compile(
    r"(?:(?P<ver>\d+(?:\.\d+)?)\s*版本更新后|版本更新后|(?P<dt>\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2}))"
)


def _format_remaining(now: datetime, start: datetime, end: datetime) -> str:
    if now < start:
        delta = start - now
        if delta.days >= 1:
            return f"{delta.days} 天后开始"
        hours = max(1, int(delta.total_seconds() // 3600))
        return f"{hours} 小时后开始"
    delta = end - now
    if delta.total_seconds() <= 0:
        return "已结束"
    if delta.days >= 30:
        return f"{delta.days // 30} 个月后结束"
    if delta.days >= 1:
        return f"{delta.days} 天后结束"
    hours = max(1, int(delta.total_seconds() // 3600))
    return f"{hours} 小时后结束"


def _parse_cn_dt(text: str) -> datetime | None:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(text.strip(), fmt).replace(tzinfo=CN_TZ)
        except ValueError:
            continue
    return None


def _strip_html(text: str) -> str:
    plain = html.unescape(text or "")
    plain = re.sub(r"<[^>]+>", " ", plain)
    return re.sub(r"\s+", " ", plain).strip()


def _parse_slash_dt(text: str) -> datetime | None:
    norm = re.sub(r"\s+", " ", text.strip())
    try:
        return datetime.strptime(norm, "%Y/%m/%d %H:%M").replace(tzinfo=CN_TZ)
    except ValueError:
        return None


def _parse_version_open_times(entries: list[tuple[str, str]]) -> dict[str, datetime]:
    """Resolve 'X.Y版本更新后' to maintenance start + estimated completion duration."""
    opens: dict[str, datetime] = {}
    for title, plain in entries:
        m = re.search(r"(\d+\.\d+)\s*版本更新说明", title)
        if not m:
            continue
        t = re.search(r"更新时间\D{0,6}(\d{4}/\d{1,2}/\d{1,2}\s+\d{1,2}:\d{2})", plain)
        if not t:
            continue
        dt = _parse_slash_dt(t.group(1))
        if dt is None:
            continue
        dur = re.search(r"预计\s*(\d+)\s*(?:个)?\s*小时完成", plain)
        if dur:
            dt += timedelta(hours=int(dur.group(1)))
        opens[m.group(1)] = dt
    return opens


def _extract_period_from_content(
    content_html: str,
    category: str,
    *,
    api_start: datetime,
    api_end: datetime,
    version_open_times: dict[str, datetime] | None = None,
) -> tuple[datetime, datetime]:
    """Use the real period written in the announcement body instead of the post's display window."""
    plain = _strip_html(content_html)
    if not plain:
        return api_start, api_end
    opens = version_open_times or {}
    for label in _PERIOD_LABELS.get(category, ()):
        idx = plain.find(label)
        if idx < 0:
            continue
        window = plain[idx : idx + 260]
        tokens: list[datetime] = []
        for m in _PERIOD_TOKEN_RE.finditer(window):
            if m.group("dt"):
                dt = _parse_slash_dt(m.group("dt"))
            else:
                ver = m.group("ver")
                dt = opens.get(ver) if ver else (max(opens.values()) if opens else None)
            if dt is not None:
                tokens.append(dt)
            if len(tokens) == 2:
                break
        if len(tokens) == 2 and tokens[0] < tokens[1]:
            return tokens[0], tokens[1]
    return api_start, api_end


def _build_local_recurring_events(now: datetime) -> list[dict[str, Any]]:
    """Compute Imaginarium Theater (monthly 1st) & Spiral Abyss (monthly 16th) deterministically."""
    events: list[dict[str, Any]] = []
    # Imaginarium Theater: 1st 04:00 to next month 1st 03:59
    month_start = now.replace(day=1, hour=4, minute=0, second=0, microsecond=0)
    next_month = (month_start + timedelta(days=32)).replace(day=1)
    prev_month = (month_start - timedelta(days=1)).replace(day=1, hour=4, minute=0, second=0, microsecond=0)

    events.append(
        {
            "title": f"「幻想真境剧诗」· {prev_month.month}月",
            "category": "abyss",
            "start": prev_month,
            "end": month_start - timedelta(minutes=1),
            "banner": "",
        }
    )
    events.append(
        {
            "title": f"「幻想真境剧诗」· {month_start.month}月",
            "category": "abyss",
            "start": month_start,
            "end": next_month - timedelta(minutes=1),
            "banner": "",
        }
    )

    # Spiral Abyss: 16th 04:00 to next month 16th 03:59
    if now.day >= 16:
        abyss_start = now.replace(day=16, hour=4, minute=0, second=0, microsecond=0)
        abyss_end = (abyss_start + timedelta(days=32)).replace(day=16, hour=3, minute=59)
    else:
        abyss_start = prev_month.replace(day=16, hour=4, minute=0)
        abyss_end = now.replace(day=16, hour=3, minute=59, second=0, microsecond=0)

    events.append(
        {
            "title": f"「深境螺旋」· {abyss_start.month}月期",
            "category": "abyss",
            "start": abyss_start,
            "end": abyss_end,
            "banner": "",
        }
    )
    return events


async def fetch_official_announcements(
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 6.0,
) -> list[dict[str, Any]]:
    """Fetch active Genshin announcements (wishes + events) from miHoYo public API."""
    owned = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout)
    items: list[dict[str, Any]] = []
    try:
        resp = await client.get(ANN_LIST_URL)
        resp.raise_for_status()
        payload = resp.json()
        content_by_id: dict[str, str] = {}
        content_entries: list[tuple[str, str]] = []
        try:
            content_resp = await client.get(ANN_CONTENT_URL)
            if content_resp.status_code == 200:
                for entry in (content_resp.json().get("data") or {}).get("list") or []:
                    aid = str(entry.get("ann_id") or "")
                    c_title = str(entry.get("title") or "").strip()
                    c_html = str(entry.get("content") or "")
                    if aid:
                        content_by_id[aid] = c_html
                    if c_title:
                        content_entries.append((c_title, _strip_html(c_html)))
        except Exception as exc:
            logger.debug("Failed to fetch miHoYo announcement contents: %s", exc)
        version_open_times = _parse_version_open_times(content_entries)
        for group in payload.get("data", {}).get("list", []):
            # 「游戏公告」分组（type_id=2）是版本更新说明、周边/原声、社区签到等非游戏内活动，
            # 只用于上面解析维护时间，不进入活动日历；游戏内活动与祈愿都在「活动公告」等分组。
            if group.get("type_id") == 2:
                continue
            for ann in group.get("list", []):
                title = str(ann.get("title") or "").strip()
                if not title:
                    continue
                # Skip noisy system notices & permanent community links
                if any(
                    k in title
                    for k in (
                        "公平运营",
                        "防沉迷",
                        "未成年",
                        "更新维护",
                        "修复说明",
                        "玩家社区",
                        "FAQ",
                        "游戏调研",
                        "问卷",
                        "声明",
                        "内容展示页",
                    )
                ):
                    continue
                start_dt = _parse_cn_dt(str(ann.get("start_time") or ""))
                end_dt = _parse_cn_dt(str(ann.get("end_time") or ""))
                if start_dt is None or end_dt is None:
                    continue
                # 「活动：...常驻祈愿...」这类新手/福利活动不是祈愿卡池，避免被标题里的「祈愿」误判为 gacha
                is_gacha = (
                    any(k in title for k in ("神铸赋形", "集录祈愿"))
                    or ("祈愿" in title and "活动：" not in title and "活动:" not in title)
                )
                cat = "gacha" if is_gacha else "event"
                content_html = content_by_id.get(str(ann.get("ann_id") or ""), "")
                if content_html:
                    start_dt, end_dt = _extract_period_from_content(
                        content_html,
                        cat,
                        api_start=start_dt,
                        api_end=end_dt,
                        version_open_times=version_open_times,
                    )
                items.append(
                    {
                        "title": re.sub(r"\s+", " ", title),
                        "category": cat,
                        "start": start_dt,
                        "end": end_dt,
                        "banner": str(ann.get("banner") or ""),
                    }
                )
    except Exception as exc:
        logger.warning("Failed to fetch miHoYo announcement list: %s", exc)
    finally:
        if owned:
            await client.aclose()
    return items


async def build_calendar_viewmodel(
    *,
    now: datetime | None = None,
    meta_store: GameMetadataStore | None = None,
    announcements: list[dict[str, Any]] | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Build the Jinja2 ViewModel for the Miao-Plugin style activity calendar card."""
    now_dt = (now or datetime.now(CN_TZ)).astimezone(CN_TZ)
    store = meta_store or get_metadata_store()

    # 13-day window: 6 days before today, today, 6 days after today
    win_start = (now_dt - timedelta(days=6)).replace(hour=0, minute=0, second=0, microsecond=0)
    total_days = 13
    win_end = win_start + timedelta(days=total_days)
    total_seconds = (win_end - win_start).total_seconds()

    days: list[dict[str, Any]] = []
    mm_dd_keys: list[str] = []
    for i in range(total_days):
        d = win_start + timedelta(days=i)
        mm_dd = d.strftime("%m-%d")
        mm_dd_keys.append(mm_dd)
        days.append(
            {
                "date": d,
                "month": f"{d.month}月",
                "day_label": f"{d.day}日",
                "weekday": WEEKDAY_CN[d.weekday()],
                "mm_dd": mm_dd,
                "is_today": d.date() == now_dt.date(),
                "is_weekend": d.weekday() >= 5,
            }
        )

    # Group consecutive month spans for top header
    month_spans: list[dict[str, Any]] = []
    for d in days:
        if month_spans and month_spans[-1]["label"] == d["month"]:
            month_spans[-1]["span"] += 1
        else:
            month_spans.append({"label": d["month"], "span": 1})

    birthdays_map = store.get_birthdays_in_dates(mm_dd_keys)
    for d in days:
        d["birthdays"] = [
            {"id": c.id, "name": c.name, "icon": c.icon, "element": c.element}
            for c in birthdays_map.get(d["mm_dd"], [])
        ]

    raw_events = _build_local_recurring_events(now_dt)
    fetched = announcements if announcements is not None else await fetch_official_announcements(http_client)
    raw_events.extend(fetched)

    # Keep events overlapping the 13-day window, sorted by category priority
    cat_order = {"abyss": 0, "gacha": 1, "event": 2}
    bars: list[dict[str, Any]] = []
    for ev in raw_events:
        start_dt: datetime = ev["start"]
        end_dt: datetime = ev["end"]
        if end_dt <= win_start or start_dt >= win_end:
            continue
        clamped_start = max(start_dt, win_start)
        clamped_end = min(end_dt, win_end)
        left_pct = round(((clamped_start - win_start).total_seconds() / total_seconds) * 100.0, 2)
        width_pct = round(
            max(8.0, ((clamped_end - clamped_start).total_seconds() / total_seconds) * 100.0), 2
        )
        if left_pct + width_pct > 100.0:
            width_pct = round(100.0 - left_pct, 2)

        bars.append(
            {
                "title": ev["title"],
                "category": ev["category"],
                "left_pct": left_pct,
                "width_pct": width_pct,
                "time_range": f"{start_dt.strftime('%m-%d %H:%M')} ~ {end_dt.strftime('%m-%d %H:%M')}",
                "status": _format_remaining(now_dt, start_dt, end_dt),
                "banner": ev.get("banner", ""),
                "_sort": (cat_order.get(ev["category"], 9), start_dt.timestamp()),
            }
        )
    bars.sort(key=lambda x: x["_sort"])

    # Current time marker position (%)
    now_pct = round(((now_dt - win_start).total_seconds() / total_seconds) * 100.0, 2)

    talent_groups = store.get_characters_for_talent_weekday(now_dt.weekday())

    return {
        "now_str": now_dt.strftime("%Y-%m-%d %H:%M"),
        "weekday_str": WEEKDAY_CN[now_dt.weekday()],
        "is_sunday": now_dt.weekday() == 6,
        "month_spans": month_spans,
        "days": days,
        "now_pct": now_pct,
        "bars": bars,
        "talent_groups": talent_groups,
    }
