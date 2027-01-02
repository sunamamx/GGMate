"""Fetch and generate the bundled Genshin Impact weapon & artifact baseline JSON.

Sources (zero-auth, lightweight Chinese JSON APIs):
1. Project Amber / Yatta (`https://gi.yatta.moe/api/v2/chs/weapon` & `reliquary`)
2. Hakush.in (`https://api.hakush.in/gi/data/weapon.json` & `artifact.json`)

Usage:
    .venv/Scripts/python.exe scripts/update_equip_baseline.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

YATTA_WEAPON_URL = "https://gi.yatta.moe/api/v2/chs/weapon"
YATTA_RELIQUARY_URL = "https://gi.yatta.moe/api/v2/chs/reliquary"
HAKUSH_WEAPON_URL = "https://api.hakush.in/gi/data/weapon.json"
HAKUSH_ARTIFACT_URL = "https://api.hakush.in/gi/data/artifact.json"

OUT_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "ggmate"
    / "plugins"
    / "hoyo_query"
    / "data"
    / "genshin_equip_baseline.json"
)

HEADERS = {"User-Agent": "GGMate-Meta-Fetcher/1.0 (+https://github.com/sunamamx/GGMate)"}


def _parse_yatta_weapons(payload: dict[str, Any]) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    by_id: dict[str, list[Any]] = {}
    by_icon: dict[str, list[Any]] = {}
    items = (payload.get("data") or {}).get("items") or {}
    if not isinstance(items, dict):
        return by_id, by_icon
    for wid, entry in items.items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        rank = int(entry.get("rank") or 4)
        icon = str(entry.get("icon") or "").replace("UI_EquipIcon_", "").strip()
        by_id[str(wid)] = [name, rank]
        if icon:
            by_icon[icon] = [name, rank]
    return by_id, by_icon


def _parse_hakush_weapons(payload: dict[str, Any]) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    by_id: dict[str, list[Any]] = {}
    by_icon: dict[str, list[Any]] = {}
    if not isinstance(payload, dict):
        return by_id, by_icon
    for wid, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("CHS") or entry.get("name") or "").strip()
        if not name:
            continue
        rank = int(entry.get("rank") or 4)
        icon = str(entry.get("icon") or "").replace("UI_EquipIcon_", "").strip()
        by_id[str(wid)] = [name, rank]
        if icon:
            by_icon[icon] = [name, rank]
    return by_id, by_icon


def _parse_yatta_artifacts(payload: dict[str, Any]) -> dict[str, str]:
    by_id: dict[str, str] = {}
    items = (payload.get("data") or {}).get("items") or {}
    if not isinstance(items, dict):
        return by_id
    for aid, entry in items.items():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if name:
            by_id[str(aid)] = name
    return by_id


def _parse_hakush_artifacts(payload: dict[str, Any]) -> dict[str, str]:
    by_id: dict[str, str] = {}
    if not isinstance(payload, dict):
        return by_id
    for aid, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        set_info = entry.get("set") or {}
        name = ""
        if isinstance(set_info, dict):
            name = str(set_info.get("CHS") or "").strip()
        if not name:
            name = str(entry.get("CHS") or entry.get("name") or "").strip()
        if name:
            by_id[str(aid)] = name
    return by_id


async def main() -> None:
    weapons_by_id: dict[str, list[Any]] = {}
    weapons_by_icon: dict[str, list[Any]] = {}
    artifacts_by_id: dict[str, str] = {}

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=True, headers=HEADERS) as client:
        # 1. Yatta (primary stable live data)
        try:
            r = await client.get(YATTA_WEAPON_URL)
            if r.status_code == 200:
                w_id, w_icon = _parse_yatta_weapons(r.json())
                weapons_by_id.update(w_id)
                weapons_by_icon.update(w_icon)
                print(f"[yatta] weapons: {len(w_id)} by_id, {len(w_icon)} by_icon")
        except Exception as exc:
            print(f"[yatta] weapon fetch failed: {exc}")

        try:
            r = await client.get(YATTA_RELIQUARY_URL)
            if r.status_code == 200:
                a_id = _parse_yatta_artifacts(r.json())
                artifacts_by_id.update(a_id)
                print(f"[yatta] artifacts: {len(a_id)}")
        except Exception as exc:
            print(f"[yatta] reliquary fetch failed: {exc}")

        # 2. Hakush.in (fills newest/latest patch items not yet on Yatta)
        try:
            r = await client.get(HAKUSH_WEAPON_URL)
            if r.status_code == 200:
                w_id, w_icon = _parse_hakush_weapons(r.json())
                added_id = 0
                for k, v in w_id.items():
                    if k not in weapons_by_id:
                        weapons_by_id[k] = v
                        added_id += 1
                added_icon = 0
                for k, v in w_icon.items():
                    if k not in weapons_by_icon:
                        weapons_by_icon[k] = v
                        added_icon += 1
                print(f"[hakush] weapons: total={len(w_id)}, added_id={added_id}, added_icon={added_icon}")
        except Exception as exc:
            print(f"[hakush] weapon fetch failed: {exc}")

        try:
            r = await client.get(HAKUSH_ARTIFACT_URL)
            if r.status_code == 200:
                a_id = _parse_hakush_artifacts(r.json())
                added_a = 0
                for k, v in a_id.items():
                    if k not in artifacts_by_id:
                        artifacts_by_id[k] = v
                        added_a += 1
                print(f"[hakush] artifacts: total={len(a_id)}, added={added_a}")
        except Exception as exc:
            print(f"[hakush] artifact fetch failed: {exc}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "weapons_by_id": dict(sorted(weapons_by_id.items())),
        "weapons_by_icon": dict(sorted(weapons_by_icon.items())),
        "artifacts_by_id": dict(sorted(artifacts_by_id.items())),
    }
    OUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    print(
        f"[done] wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes): "
        f"{len(weapons_by_id)} weapon_ids, {len(weapons_by_icon)} weapon_icons, "
        f"{len(artifacts_by_id)} artifact_sets"
    )
    # Spot check
    print("  Catalyst_Fossil ->", weapons_by_icon.get("Catalyst_Fossil"))
    print("  15042 ->", artifacts_by_id.get("15042"))
    print("  15043 ->", artifacts_by_id.get("15043"))
    print("  15044 ->", artifacts_by_id.get("15044"))


if __name__ == "__main__":
    asyncio.run(main())
